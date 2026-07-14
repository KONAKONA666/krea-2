"""Rank-zero-only Weights & Biases logging for GAN training."""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Mapping, Sequence
from numbers import Number
from pathlib import Path
from typing import Any

import torch

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WANDB_MODES = {"online", "offline", "disabled"}


def _dotenv_value(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
        return raw[1:-1]
    comment = re.search(r"\s+#", raw)
    return raw[: comment.start()].rstrip() if comment else raw


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        name = name.strip()
        if _ENV_NAME.fullmatch(name):
            values[name] = _dotenv_value(raw_value)
    return values


def load_wandb_api_key(env_file: str | Path = ".env") -> bool:
    """Map ``WANDB_KEY`` to W&B's standard variable without returning it."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    key = os.environ.get("WANDB_KEY")
    if not key:
        values = _read_dotenv(Path(env_file).expanduser())
        key = values.get("WANDB_API_KEY") or values.get("WANDB_KEY")
    if key:
        os.environ["WANDB_API_KEY"] = key
        return True
    return False


def split_wandb_project(project: str) -> tuple[str | None, str]:
    """Split ``entity/project`` while also allowing a bare project name."""
    pieces = [piece.strip() for piece in project.split("/")]
    if len(pieces) == 1 and pieces[0]:
        return None, pieces[0]
    if len(pieces) == 2 and all(pieces):
        return pieces[0], pieces[1]
    raise ValueError("W&B project must be 'project' or 'entity/project'")


def _as_scalar(name: str, value: Any) -> Number:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"W&B metric {name!r} is not scalar")
        value = value.detach().cpu().item()
    if not isinstance(value, Number):
        raise TypeError(f"W&B metric {name!r} is not numeric")
    return value


class WandbLogger:
    """A tiny W&B facade that never imports W&B outside the main rank."""

    def __init__(
        self,
        *,
        rank: int = 0,
        mode: str = "online",
        project: str = "konakona/diffusiongan",
        config: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        env_file: str | Path = ".env",
        name: str | None = None,
        output_dir: str | Path | None = None,
        tags: Sequence[str] | None = None,
    ) -> None:
        if mode not in _WANDB_MODES:
            raise ValueError(f"invalid W&B mode: {mode}")
        self.rank = int(rank)
        self.mode = mode
        self._wandb = None
        self._run = None
        self._run_id = None if run_id is None else str(run_id)
        if self.rank != 0 or mode == "disabled":
            return

        entity, project_name = split_wandb_project(project)
        load_wandb_api_key(env_file)
        wandb = importlib.import_module("wandb")
        init_kwargs: dict[str, Any] = {
            "project": project_name,
            "entity": entity,
            "mode": mode,
            "config": {} if config is None else dict(config),
        }
        if name is not None:
            init_kwargs["name"] = name
        if output_dir is not None:
            init_kwargs["dir"] = str(Path(output_dir).expanduser())
        if tags is not None:
            init_kwargs["tags"] = list(tags)
        if self._run_id is not None:
            init_kwargs["id"] = self._run_id
            init_kwargs["resume"] = "must"
        self._wandb = wandb
        self._run = wandb.init(**init_kwargs)
        actual_id = getattr(self._run, "id", None)
        if actual_id:
            self._run_id = str(actual_id)

    @property
    def enabled(self) -> bool:
        return self._run is not None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def log_scalars(
        self, metrics: Mapping[str, Any], *, step: int, commit: bool = True
    ) -> None:
        """Log numeric scalar metrics at an explicit global step."""
        if self._run is None:
            return
        values = {
            str(name): _as_scalar(str(name), value)
            for name, value in metrics.items()
            if value is not None
        }
        if values:
            self._run.log(values, step=int(step), commit=bool(commit))

    def log_validation(
        self,
        images: Sequence[Any],
        *,
        prompts: Sequence[str],
        seeds: Sequence[int],
        ranks: Sequence[int] | None = None,
        step: int,
        key: str = "validation/images",
    ) -> None:
        """Log a non-empty fixed distributed validation set as a table."""
        if self._run is None:
            return
        count = len(images)
        if count == 0 or len(prompts) != count or len(seeds) != count:
            raise ValueError(
                "validation images, prompts, and seeds must have the same "
                "non-zero length"
            )
        if ranks is None:
            ranks = tuple(range(count))
        if len(ranks) != count:
            raise ValueError("validation ranks must match the image count")
        rows = []
        validation_rows = zip(images, prompts, seeds, ranks, strict=True)
        for image, prompt, seed, rank in validation_rows:
            caption = f"rank={int(rank)} seed={int(seed)} | {prompt}"
            rows.append(
                [
                    int(step),
                    int(rank),
                    int(seed),
                    str(prompt),
                    self._wandb.Image(image, caption=caption),
                ]
            )
        table = self._wandb.Table(
            columns=["step", "rank", "seed", "prompt", "image"], data=rows
        )
        self._run.log({str(key): table}, step=int(step), commit=True)

    def finish(self, exit_code: int = 0) -> None:
        if self._run is not None:
            self._run.finish(exit_code=int(exit_code))
            self._run = None

    def __enter__(self) -> WandbLogger:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_value, traceback
        self.finish(exit_code=0 if exc_type is None else 1)
