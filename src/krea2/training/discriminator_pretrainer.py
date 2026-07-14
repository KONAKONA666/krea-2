"""Standalone DINOv3 patch-and-CLS pretraining on cached image pairs.

The cache contains matched ``decode(encode(real))`` and generated PNGs.  This
trainer learns the discriminator before expensive online diffusion sampling:
the spectral-normalized patch and CLS heads are warmed up first, then the final
DINOv3 blocks and norm are fine-tuned with FP32 masters and BF16 computation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import click
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision.transforms import functional as TF

from krea2.training.distributed import (
    destroy_distributed,
    initialize_distributed,
    reduce_mean,
)
from krea2.training.gan_discriminator import (
    discriminator_hinge_loss,
    load_dinov3_patch_discriminator,
)
from krea2.training.gan_logging import WandbLogger
from krea2.training.gan_state import trainable_state_tensors

PAIR_CACHE_FORMAT = "krea2-dino-pair-cache"
PAIR_CACHE_VERSION = 1
DISCRIMINATOR_CHECKPOINT_FORMAT = "krea2.dinov3_patch_discriminator"
DISCRIMINATOR_CHECKPOINT_VERSION = 2


@dataclass(frozen=True)
class PairRecord:
    pair_id: int
    split: str
    real_path: Path
    fake_path: Path
    width: int
    height: int
    prompt: str = ""
    dataset_index: int | None = None


@dataclass(frozen=True)
class DiscriminatorPretrainConfig:
    manifest: str
    output_dir: str
    dino_repo: str
    dino_weights: str
    epochs: int = 10
    head_only_epochs: int = 1
    batch_size: int = 1
    num_workers: int = 2
    seed: int = 42
    unfrozen_dino_blocks: int = 1
    discriminator_backbone_lr: float = 5e-6
    discriminator_head_lr: float = 2e-4
    global_loss_weight: float = 1.0
    max_grad_norm: float = 1.0
    validation_every: int = 25
    save_every: int = 75
    keep_checkpoints: int = 3
    target_balanced_accuracy: float = 0.75
    target_min_branch_balanced_accuracy: float = 0.70
    target_min_class_accuracy: float = 0.50
    target_max_class_accuracy_gap: float = 0.05
    target_consecutive_validations: int = 2


def _manifest_source(path: str | Path) -> Path:
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        json_path = source / "manifest.json"
        jsonl_path = source / "manifest.jsonl"
        if json_path.is_file():
            return json_path
        if jsonl_path.is_file():
            return jsonl_path
        raise FileNotFoundError(
            f"pair cache contains neither manifest.json nor manifest.jsonl: {source}"
        )
    if not source.is_file():
        raise FileNotFoundError(f"pair-cache manifest not found: {source}")
    return source


def _read_manifest_entries(source: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if source.suffix == ".jsonl":
        entries = []
        for line_number, raw_line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"manifest JSONL line {line_number} is not an object")
            entries.append(value)
        return entries, {}

    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("pair-cache manifest must be a JSON object")
    if value.get("format") != PAIR_CACHE_FORMAT:
        raise ValueError(f"unsupported pair-cache format: {value.get('format')!r}")
    if value.get("version") != PAIR_CACHE_VERSION:
        raise ValueError(f"unsupported pair-cache version: {value.get('version')!r}")
    entries = value.get("entries")
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) for entry in entries
    ):
        raise ValueError("pair-cache manifest entries must be a list of objects")
    if "count" in value and value["count"] != len(entries):
        raise ValueError("pair-cache manifest count does not match its entries")
    return entries, value


def _safe_cached_path(root: Path, raw_path: Any, field: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"pair-cache entry has invalid {field}")
    path = (root / raw_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"pair-cache {field} escapes cache root: {raw_path}")
    if not path.is_file():
        raise FileNotFoundError(f"pair-cache image not found: {path}")
    return path


def load_pair_manifest(path: str | Path) -> tuple[Path, list[PairRecord]]:
    """Strictly load the JSON or JSONL real/fake pair-cache manifest."""

    source = _manifest_source(path)
    root = source.parent.resolve()
    entries, header = _read_manifest_entries(source)
    records: list[PairRecord] = []
    seen_ids: set[int] = set()
    for index, entry in enumerate(entries):
        pair_id = entry.get("pair_id")
        if not isinstance(pair_id, int) or isinstance(pair_id, bool) or pair_id < 0:
            raise ValueError(f"pair-cache entry {index} has invalid pair_id")
        if pair_id in seen_ids:
            raise ValueError(f"duplicate pair_id in pair cache: {pair_id}")
        seen_ids.add(pair_id)
        split = entry.get("split")
        if split not in {"train", "validation"}:
            raise ValueError(f"pair-cache entry {pair_id} has invalid split: {split!r}")
        width, height = entry.get("width"), entry.get("height")
        if not isinstance(width, int) or not isinstance(height, int):
            raise ValueError(f"pair-cache entry {pair_id} has invalid dimensions")
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError(
                f"pair-cache entry {pair_id} dimensions must be positive multiples "
                f"of 16, got {(width, height)}"
            )
        dataset_index = entry.get("dataset_index")
        if dataset_index is not None and (
            not isinstance(dataset_index, int) or isinstance(dataset_index, bool)
        ):
            raise ValueError(f"pair-cache entry {pair_id} has invalid dataset_index")
        prompt = entry.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError(f"pair-cache entry {pair_id} has invalid prompt")
        records.append(
            PairRecord(
                pair_id=pair_id,
                split=split,
                real_path=_safe_cached_path(root, entry.get("real_path"), "real_path"),
                fake_path=_safe_cached_path(root, entry.get("fake_path"), "fake_path"),
                width=width,
                height=height,
                prompt=prompt,
                dataset_index=dataset_index,
            )
        )

    train_count = sum(record.split == "train" for record in records)
    validation_count = len(records) - train_count
    if not train_count or not validation_count:
        raise ValueError(
            "pair cache must contain non-empty train and validation splits"
        )
    expected_counts = {
        "train_count": train_count,
        "validation_count": validation_count,
    }
    for name, actual in expected_counts.items():
        if name in header and header[name] != actual:
            raise ValueError(f"pair-cache manifest {name} does not match entries")
    return source, records


class PairedImageDataset(Dataset):
    """Load matched RGB PNGs as KREA decoder-range tensors in ``[-1, 1]``."""

    def __init__(self, records: list[PairRecord]) -> None:
        if not records:
            raise ValueError("paired image dataset must not be empty")
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _read(path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            return TF.pil_to_tensor(rgb).float().div_(127.5).sub_(1.0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        real = self._read(record.real_path)
        fake = self._read(record.fake_path)
        expected = (record.height, record.width)
        if tuple(real.shape[-2:]) != expected:
            raise ValueError(
                f"real image size for pair {record.pair_id} is "
                f"{tuple(real.shape[-2:])}, expected {expected}"
            )
        if tuple(fake.shape[-2:]) != expected:
            raise ValueError(
                f"fake image size for pair {record.pair_id} is "
                f"{tuple(fake.shape[-2:])}, expected {expected}"
            )
        return {
            "real": real,
            "fake": fake,
            "pair_id": record.pair_id,
            "width": record.width,
            "height": record.height,
        }


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _reduce_metrics(metrics: dict[str, Any], distributed) -> dict[str, float]:
    result = {}
    for name, value in metrics.items():
        tensor = torch.as_tensor(value, device=distributed.device, dtype=torch.float32)
        result[name] = float(reduce_mean(tensor, distributed).item())
    return result


def _synchronize_head_buffers(discriminator: nn.Module, distributed) -> None:
    """Synchronize spectral-norm power vectors once after DDP parameter sync."""

    if not distributed.enabled:
        return
    for head in (discriminator.head, discriminator.global_head):
        for buffer in head.buffers():
            dist.broadcast(buffer, src=0)


def _require_finite(distributed, name: str, *values: Any) -> None:
    finite = torch.ones((), device=distributed.device, dtype=torch.int32)
    for value in values:
        tensor = torch.as_tensor(value, device=distributed.device)
        finite.bitwise_and_(torch.isfinite(tensor).all().to(torch.int32))
    if distributed.enabled:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not bool(finite.item()):
        raise FloatingPointError(f"non-finite discriminator-pretraining value: {name}")


def _grad_norm(parameters: list[nn.Parameter], max_norm: float) -> torch.Tensor:
    if max_norm > 0:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    norms = [
        parameter.grad.detach().float().norm(2)
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return torch.zeros((), device=parameters[0].device)
    return torch.stack(norms).norm(2)


def _checkpoint_metadata(
    *,
    step: int,
    epoch: int,
    manifest_sha256: str,
    dino_weights: Path,
    unfrozen_dino_blocks: int,
    global_loss_weight: float,
    validation_metrics: dict[str, float] | None,
) -> dict[str, str]:
    metadata = {
        "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
        "format_version": str(DISCRIMINATOR_CHECKPOINT_VERSION),
        "step": str(step),
        "epoch": str(epoch),
        "manifest_sha256": manifest_sha256,
        "dino_weights": str(dino_weights),
        "unfrozen_dino_blocks": str(unfrozen_dino_blocks),
        "global_loss_weight": str(global_loss_weight),
    }
    if validation_metrics is not None:
        for name in (
            "d_loss",
            "d_balanced_accuracy",
            "d_real_accuracy",
            "d_fake_accuracy",
            "d_logit_gap",
            "d_global_balanced_accuracy",
            "d_global_real_accuracy",
            "d_global_fake_accuracy",
            "d_global_logit_gap",
            "d_combined_balanced_accuracy",
            "d_combined_real_accuracy",
            "d_combined_fake_accuracy",
            "d_combined_logit_gap",
        ):
            if name in validation_metrics:
                metadata[f"validation_{name.removeprefix('d_')}"] = (
                    f"{validation_metrics[name]:.9g}"
                )
        metadata["validation_combined_class_accuracy_gap"] = f"{abs(
            validation_metrics['d_combined_real_accuracy']
            - validation_metrics['d_combined_fake_accuracy']
        ):.9g}"
    return metadata


def save_discriminator_checkpoint(
    path: str | Path,
    discriminator: nn.Module,
    *,
    metadata: dict[str, str],
) -> Path:
    """Atomically save the strict GAN-compatible trainable DINO subset."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    tensors = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in trainable_state_tensors(discriminator).items()
    }
    try:
        save_file(tensors, str(temporary), metadata=metadata)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


_NUMBERED_CHECKPOINT = re.compile(r"^discriminator_pretrain_step_(\d+)\.safetensors$")


def rotate_numbered_checkpoints(output_dir: Path, keep: int) -> list[int]:
    numbered = []
    for path in output_dir.glob("discriminator_pretrain_step_*.safetensors"):
        match = _NUMBERED_CHECKPOINT.fullmatch(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    numbered.sort()
    removed = []
    for step, path in numbered[: max(0, len(numbered) - keep)]:
        path.unlink(missing_ok=True)
        removed.append(step)
    return removed


def _local_validation_indices(length: int, rank: int, world_size: int) -> range:
    return range(rank, length, world_size)


@torch.inference_mode()
def validate_discriminator(
    *,
    discriminator: nn.Module,
    dataset: PairedImageDataset,
    distributed,
    num_workers: int,
    global_loss_weight: float = 1.0,
) -> dict[str, float]:
    """Evaluate every held-out pair exactly once across all ranks."""

    device = distributed.device
    was_training = discriminator.training
    discriminator.eval()
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=list(
            _local_validation_indices(
                len(dataset), distributed.rank, distributed.world_size
            )
        ),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    metric_names = tuple(
        discriminator_hinge_loss(
            torch.zeros(1, 1, 1, device=device),
            torch.zeros(1, 1, 1, device=device),
            real_global_logits=torch.zeros(1, 1, device=device),
            fake_global_logits=torch.zeros(1, 1, device=device),
            global_weight=global_loss_weight,
        )[1]
    )
    sums = torch.zeros(len(metric_names), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.float64)
    locally_finite = torch.ones((), device=device, dtype=torch.int32)
    for batch in loader:
        real = batch["real"].to(device=device, non_blocking=True)
        fake = batch["fake"].to(device=device, non_blocking=True)
        real_patch_logits, real_global_logits = discriminator(
            real, augment=False, return_global=True
        )
        fake_patch_logits, fake_global_logits = discriminator(
            fake, augment=False, return_global=True
        )
        loss, metrics = discriminator_hinge_loss(
            real_patch_logits,
            fake_patch_logits,
            real_global_logits=real_global_logits,
            fake_global_logits=fake_global_logits,
            global_weight=global_loss_weight,
        )
        for value in (loss, *metrics.values()):
            locally_finite.bitwise_and_(
                torch.isfinite(value).all().to(dtype=torch.int32)
            )
        sums += torch.stack([metrics[name].double() for name in metric_names])
        count += 1
    if distributed.enabled:
        # Validation shards are intentionally uneven (50 pairs / 6 ranks), so
        # perform exactly one collective after all local forwards.
        dist.all_reduce(locally_finite, op=dist.ReduceOp.MIN)
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    if not bool(locally_finite.item()):
        raise FloatingPointError("non-finite discriminator validation value")
    if int(count.item()) != len(dataset):
        raise RuntimeError(
            f"validated {int(count.item())} pairs, expected {len(dataset)}"
        )
    result = {
        name: float(value)
        for name, value in zip(metric_names, (sums / count).tolist(), strict=True)
    }
    if was_training:
        discriminator.train()
    return result


def _validate_args(
    *,
    epochs: int,
    head_only_epochs: int,
    batch_size: int,
    unfrozen_dino_blocks: int,
    backbone_lr: float,
    head_lr: float,
    global_loss_weight: float,
    max_grad_norm: float,
    validation_every: int,
    save_every: int,
    keep_checkpoints: int,
    target_balanced_accuracy: float,
    target_min_branch_balanced_accuracy: float,
    target_min_class_accuracy: float,
    target_max_class_accuracy_gap: float,
    target_consecutive_validations: int,
) -> None:
    if epochs <= 0:
        raise click.ClickException("--epochs must be positive")
    if not 0 <= head_only_epochs <= epochs:
        raise click.ClickException("--head-only-epochs must be in [0, epochs]")
    if batch_size != 1:
        raise click.ClickException("DINOv3 H+ pretraining currently requires b=1/GPU")
    if unfrozen_dino_blocks < 0:
        raise click.ClickException("--unfrozen-dino-blocks must be non-negative")
    if (
        not math.isfinite(backbone_lr)
        or not math.isfinite(head_lr)
        or backbone_lr < 0
        or head_lr <= 0
    ):
        raise click.ClickException("discriminator learning rates must be non-negative")
    if not math.isfinite(global_loss_weight) or global_loss_weight < 0:
        raise click.ClickException("--global-loss-weight must be non-negative")
    if max_grad_norm < 0:
        raise click.ClickException("--max-grad-norm must be non-negative")
    if validation_every <= 0 or save_every <= 0:
        raise click.ClickException("validation/save intervals must be positive")
    if keep_checkpoints <= 0:
        raise click.ClickException("--keep-checkpoints must be positive")
    if not 0.5 <= target_balanced_accuracy <= 1.0:
        raise click.ClickException(
            "--target-balanced-accuracy must be in [0.5, 1.0]"
        )
    if not 0.5 <= target_min_branch_balanced_accuracy <= target_balanced_accuracy:
        raise click.ClickException(
            "--target-min-branch-balanced-accuracy must be in "
            "[0.5, target-balanced-accuracy]"
        )
    if not 0.5 <= target_min_class_accuracy <= target_balanced_accuracy:
        raise click.ClickException(
            "--target-min-class-accuracy must be in "
            "[0.5, target-balanced-accuracy]"
        )
    if not 0.0 <= target_max_class_accuracy_gap <= 1.0:
        raise click.ClickException(
            "--target-max-class-accuracy-gap must be in [0, 1]"
        )
    if target_consecutive_validations <= 0:
        raise click.ClickException(
            "--target-consecutive-validations must be positive"
        )


def validation_target_reached(
    metrics: dict[str, float],
    *,
    target_balanced_accuracy: float,
    target_min_class_accuracy: float,
    target_max_class_accuracy_gap: float = 1.0,
    target_min_branch_balanced_accuracy: float = 0.5,
) -> bool:
    """Require balanced, non-collapsed class accuracy before early stopping."""

    prefix = "d_combined_" if "d_combined_balanced_accuracy" in metrics else "d_"
    real_accuracy = metrics[f"{prefix}real_accuracy"]
    fake_accuracy = metrics[f"{prefix}fake_accuracy"]
    combined_healthy = (
        metrics[f"{prefix}balanced_accuracy"] >= target_balanced_accuracy
        and real_accuracy > target_min_class_accuracy
        and fake_accuracy > target_min_class_accuracy
        and metrics[f"{prefix}logit_gap"] > 0.0
        and abs(real_accuracy - fake_accuracy) <= target_max_class_accuracy_gap
    )
    if "d_global_logit_gap" not in metrics:
        return combined_healthy
    return (
        combined_healthy
        and metrics["d_balanced_accuracy"]
        >= target_min_branch_balanced_accuracy
        and metrics["d_global_balanced_accuracy"]
        >= target_min_branch_balanced_accuracy
        and metrics["d_real_accuracy"] > target_min_class_accuracy
        and metrics["d_fake_accuracy"] > target_min_class_accuracy
        and metrics["d_global_real_accuracy"] > target_min_class_accuracy
        and metrics["d_global_fake_accuracy"] > target_min_class_accuracy
        and abs(metrics["d_real_accuracy"] - metrics["d_fake_accuracy"])
        <= target_max_class_accuracy_gap
        and abs(
            metrics["d_global_real_accuracy"]
            - metrics["d_global_fake_accuracy"]
        )
        <= target_max_class_accuracy_gap
        and metrics["d_logit_gap"] > 0.0
        and metrics["d_global_logit_gap"] > 0.0
    )


@click.command()
@click.option(
    "--manifest",
    type=click.Path(exists=True, path_type=Path),
    default=str(Path.home() / "cc12m/dinov3_gan_pairs_500"),
    show_default=True,
    help="Pair-cache directory, manifest.json, or manifest.jsonl.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default="runs/diffusiongan-d-pretrain",
    show_default=True,
)
@click.option(
    "--dino-repo",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=str(Path.home() / "dinov3"),
    show_default=True,
)
@click.option(
    "--dino-weights",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(Path.home() / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"),
    show_default=True,
)
@click.option("--epochs", type=int, default=10, show_default=True)
@click.option("--head-only-epochs", type=int, default=1, show_default=True)
@click.option("--batch-size", type=int, default=1, show_default=True)
@click.option("--num-workers", type=int, default=2, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--unfrozen-dino-blocks", type=int, default=1, show_default=True)
@click.option(
    "--discriminator-backbone-lr", type=float, default=5e-6, show_default=True
)
@click.option("--discriminator-head-lr", type=float, default=2e-4, show_default=True)
@click.option("--global-loss-weight", type=float, default=1.0, show_default=True)
@click.option("--max-grad-norm", type=float, default=1.0, show_default=True)
@click.option("--validation-every", type=int, default=25, show_default=True)
@click.option("--save-every", type=int, default=75, show_default=True)
@click.option("--keep-checkpoints", type=int, default=3, show_default=True)
@click.option(
    "--target-balanced-accuracy", type=float, default=0.75, show_default=True
)
@click.option(
    "--target-min-branch-balanced-accuracy",
    type=float,
    default=0.70,
    show_default=True,
)
@click.option(
    "--target-min-class-accuracy", type=float, default=0.50, show_default=True
)
@click.option(
    "--target-max-class-accuracy-gap", type=float, default=0.05, show_default=True
)
@click.option(
    "--target-consecutive-validations", type=int, default=2, show_default=True
)
@click.option("--log-every", type=int, default=1, show_default=True)
@click.option(
    "--wandb-mode",
    type=click.Choice(["online", "offline", "disabled"]),
    default="online",
    show_default=True,
)
@click.option("--wandb-project", default="konakona/diffusiongan", show_default=True)
@click.option(
    "--env-file", type=click.Path(dir_okay=False, path_type=Path), default=".env"
)
def main(
    manifest,
    output_dir,
    dino_repo,
    dino_weights,
    epochs,
    head_only_epochs,
    batch_size,
    num_workers,
    seed,
    unfrozen_dino_blocks,
    discriminator_backbone_lr,
    discriminator_head_lr,
    global_loss_weight,
    max_grad_norm,
    validation_every,
    save_every,
    keep_checkpoints,
    target_balanced_accuracy,
    target_min_branch_balanced_accuracy,
    target_min_class_accuracy,
    target_max_class_accuracy_gap,
    target_consecutive_validations,
    log_every,
    wandb_mode,
    wandb_project,
    env_file,
) -> None:
    """Pretrain the DINOv3 patch discriminator on 500 cached image pairs."""

    _validate_args(
        epochs=epochs,
        head_only_epochs=head_only_epochs,
        batch_size=batch_size,
        unfrozen_dino_blocks=unfrozen_dino_blocks,
        backbone_lr=discriminator_backbone_lr,
        head_lr=discriminator_head_lr,
        global_loss_weight=global_loss_weight,
        max_grad_norm=max_grad_norm,
        validation_every=validation_every,
        save_every=save_every,
        keep_checkpoints=keep_checkpoints,
        target_balanced_accuracy=target_balanced_accuracy,
        target_min_branch_balanced_accuracy=(
            target_min_branch_balanced_accuracy
        ),
        target_min_class_accuracy=target_min_class_accuracy,
        target_max_class_accuracy_gap=target_max_class_accuracy_gap,
        target_consecutive_validations=target_consecutive_validations,
    )
    output_dir = Path(output_dir).expanduser().resolve()
    dino_repo = Path(dino_repo).expanduser().resolve()
    dino_weights = Path(dino_weights).expanduser().resolve()
    env_file = Path(env_file).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    distributed = initialize_distributed()
    echo = click.echo if distributed.is_main else lambda *args, **kwargs: None
    try:
        _run_training(
            distributed=distributed,
            echo=echo,
            manifest=manifest,
            output_dir=output_dir,
            dino_repo=dino_repo,
            dino_weights=dino_weights,
            epochs=epochs,
            head_only_epochs=head_only_epochs,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            unfrozen_dino_blocks=unfrozen_dino_blocks,
            discriminator_backbone_lr=discriminator_backbone_lr,
            discriminator_head_lr=discriminator_head_lr,
            global_loss_weight=global_loss_weight,
            max_grad_norm=max_grad_norm,
            validation_every=validation_every,
            save_every=save_every,
            keep_checkpoints=keep_checkpoints,
            target_balanced_accuracy=target_balanced_accuracy,
            target_min_branch_balanced_accuracy=(
                target_min_branch_balanced_accuracy
            ),
            target_min_class_accuracy=target_min_class_accuracy,
            target_max_class_accuracy_gap=target_max_class_accuracy_gap,
            target_consecutive_validations=target_consecutive_validations,
            log_every=log_every,
            wandb_mode=wandb_mode,
            wandb_project=wandb_project,
            env_file=env_file,
        )
    finally:
        destroy_distributed()


def _run_training(
    *,
    distributed,
    echo,
    manifest: str | Path,
    output_dir: Path,
    dino_repo: Path,
    dino_weights: Path,
    epochs: int,
    head_only_epochs: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    unfrozen_dino_blocks: int,
    discriminator_backbone_lr: float,
    discriminator_head_lr: float,
    global_loss_weight: float,
    max_grad_norm: float,
    validation_every: int,
    save_every: int,
    keep_checkpoints: int,
    target_balanced_accuracy: float,
    target_min_branch_balanced_accuracy: float,
    target_min_class_accuracy: float,
    target_max_class_accuracy_gap: float,
    target_consecutive_validations: int,
    log_every: int,
    wandb_mode: str,
    wandb_project: str,
    env_file: Path,
) -> None:
    device = distributed.device
    if device.type != "cuda":
        raise click.ClickException("DINOv3 H+ pretraining requires CUDA")
    if distributed.world_size != 6:
        raise click.ClickException(
            "DINOv3 H+ pretraining requires exactly six torchrun processes"
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed + distributed.rank)
    torch.cuda.manual_seed(seed + distributed.rank)

    manifest_path, records = load_pair_manifest(manifest)
    train_records = [record for record in records if record.split == "train"]
    validation_records = [
        record for record in records if record.split == "validation"
    ]
    train_dataset = PairedImageDataset(train_records)
    validation_dataset = PairedImageDataset(validation_records)
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=distributed.world_size,
        rank=distributed.rank,
        shuffle=True,
        seed=seed,
        drop_last=False,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    updates_per_epoch = len(loader)
    total_steps = epochs * updates_per_epoch
    head_only_steps = head_only_epochs * updates_per_epoch
    echo(
        f"pair cache train={len(train_dataset)} validation={len(validation_dataset)} "
        f"updates_per_epoch={updates_per_epoch} total_steps={total_steps}"
    )

    echo("loading DINOv3 H+/16 patch discriminator")
    discriminator = load_dinov3_patch_discriminator(
        dino_repo,
        dino_weights,
        device=device,
        unfrozen_blocks=unfrozen_dino_blocks,
        use_bf16_autocast=True,
    )
    groups = discriminator.optimizer_param_groups(
        backbone_lr=0.0 if head_only_steps else discriminator_backbone_lr,
        head_lr=discriminator_head_lr,
        backbone_weight_decay=0.0,
        head_weight_decay=0.01,
    )
    tail_parameters = list(groups[0]["params"])
    head_parameters = list(groups[1]["params"])
    parameters = tail_parameters + head_parameters
    optimizer = torch.optim.AdamW(groups, betas=(0.0, 0.99))
    discriminator_ddp = DistributedDataParallel(
        discriminator,
        device_ids=[distributed.local_rank],
        output_device=distributed.local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
    )
    _synchronize_head_buffers(discriminator, distributed)

    manifest_digest = _sha256(manifest_path)
    config = DiscriminatorPretrainConfig(
        manifest=str(manifest_path),
        output_dir=str(output_dir),
        dino_repo=str(dino_repo),
        dino_weights=str(dino_weights),
        epochs=epochs,
        head_only_epochs=head_only_epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        unfrozen_dino_blocks=unfrozen_dino_blocks,
        discriminator_backbone_lr=discriminator_backbone_lr,
        discriminator_head_lr=discriminator_head_lr,
        global_loss_weight=global_loss_weight,
        max_grad_norm=max_grad_norm,
        validation_every=validation_every,
        save_every=save_every,
        keep_checkpoints=keep_checkpoints,
        target_balanced_accuracy=target_balanced_accuracy,
        target_min_branch_balanced_accuracy=(
            target_min_branch_balanced_accuracy
        ),
        target_min_class_accuracy=target_min_class_accuracy,
        target_max_class_accuracy_gap=target_max_class_accuracy_gap,
        target_consecutive_validations=target_consecutive_validations,
    )
    logger = WandbLogger(
        rank=distributed.rank,
        mode=wandb_mode,
        project=wandb_project,
        config={
            **asdict(config),
            "manifest_sha256": manifest_digest,
            "train_pairs": len(train_dataset),
            "validation_pairs": len(validation_dataset),
            "updates_per_epoch": updates_per_epoch,
            "total_steps": total_steps,
            "global_pair_batch_size": batch_size * distributed.world_size,
            "trainable_discriminator_parameters": sum(
                parameter.numel() for parameter in parameters
            ),
            "augmentation": {
                "policy": "color,translation,cutout",
                "brightness": discriminator.augmentation.brightness,
                "saturation": discriminator.augmentation.saturation,
                "contrast": discriminator.augmentation.contrast,
                "translation_ratio": discriminator.augmentation.translation_ratio,
                "cutout_ratio": discriminator.augmentation.cutout_ratio,
            },
        },
        env_file=env_file,
        name=output_dir.name,
        output_dir=output_dir,
        tags=["krea2", "dinov3", "patchgan", "cls", "discriminator-pretrain"],
    )

    best_score = -math.inf
    best_accuracy = -math.inf
    last_validation: dict[str, float] | None = None

    def validate_and_log(step: int, epoch: int) -> dict[str, float]:
        metrics = validate_discriminator(
            discriminator=discriminator,
            dataset=validation_dataset,
            distributed=distributed,
            num_workers=num_workers,
            global_loss_weight=global_loss_weight,
        )
        if distributed.is_main:
            minimum_class_accuracy = min(
                metrics["d_combined_real_accuracy"],
                metrics["d_combined_fake_accuracy"],
            )
            class_accuracy_gap = abs(
                metrics["d_combined_real_accuracy"]
                - metrics["d_combined_fake_accuracy"]
            )
            healthy_target = validation_target_reached(
                metrics,
                target_balanced_accuracy=target_balanced_accuracy,
                target_min_class_accuracy=target_min_class_accuracy,
                target_max_class_accuracy_gap=target_max_class_accuracy_gap,
                target_min_branch_balanced_accuracy=(
                    target_min_branch_balanced_accuracy
                ),
            )
            logger.log_scalars(
                {
                    **{
                        f"pretrain/validation/{name}": value
                        for name, value in metrics.items()
                    },
                    "pretrain/validation/epoch": epoch,
                    "pretrain/validation/min_class_accuracy": (
                        minimum_class_accuracy
                    ),
                    "pretrain/validation/class_accuracy_gap": class_accuracy_gap,
                    "pretrain/validation/healthy_target": float(healthy_target),
                },
                step=step,
            )
            echo(
                f"validation step={step} loss={metrics['d_loss']:.4f} "
                f"combined_acc={metrics['d_combined_balanced_accuracy']:.3f} "
                f"real/fake={metrics['d_combined_real_accuracy']:.3f}/"
                f"{metrics['d_combined_fake_accuracy']:.3f} "
                f"class_gap={class_accuracy_gap:.3f} "
                f"patch/global={metrics['d_balanced_accuracy']:.3f}/"
                f"{metrics['d_global_balanced_accuracy']:.3f}"
            )
        distributed.barrier()
        return metrics

    def checkpoint(path: Path, step: int, epoch: int) -> None:
        if distributed.is_main:
            save_discriminator_checkpoint(
                path,
                discriminator,
                metadata=_checkpoint_metadata(
                    step=step,
                    epoch=epoch,
                    manifest_sha256=manifest_digest,
                    dino_weights=dino_weights,
                    unfrozen_dino_blocks=unfrozen_dino_blocks,
                    global_loss_weight=global_loss_weight,
                    validation_metrics=last_validation,
                ),
            )
        distributed.barrier()

    exit_code = 1
    try:
        last_validation = validate_and_log(0, 0)
        torch.cuda.reset_peak_memory_stats(device)
        step = 0
        target_reached = False
        target_streak = 0
        tail_enabled = head_only_steps == 0
        for epoch_index in range(epochs):
            epoch = epoch_index + 1
            train_sampler.set_epoch(epoch_index)
            for batch in loader:
                step += 1
                if not tail_enabled and step > head_only_steps:
                    optimizer.param_groups[0]["lr"] = discriminator_backbone_lr
                    tail_enabled = True
                    if distributed.is_main:
                        echo(
                            f"step={step}: enabling DINO tail fine-tuning at "
                            f"lr={discriminator_backbone_lr:g}"
                        )

                torch.cuda.synchronize(device)
                started = time.perf_counter()
                real = batch["real"].to(device=device, non_blocking=True)
                fake = batch["fake"].to(device=device, non_blocking=True)
                augment_generator = torch.Generator(device=device).manual_seed(
                    seed
                    + 500_000_000
                    + step * distributed.world_size
                    + distributed.rank
                )
                discriminator.train()
                optimizer.zero_grad(set_to_none=True)
                sync_context = discriminator_ddp.no_sync()
                with sync_context:
                    real_patch_logits, real_global_logits = discriminator_ddp(
                        real,
                        augment=True,
                        generator=augment_generator,
                        return_global=True,
                    )
                    real_patch_hinge = (
                        F.relu(1.0 - real_patch_logits.float())
                        .flatten(1)
                        .mean(1)
                        .mean()
                    )
                    real_global_hinge = F.relu(
                        1.0 - real_global_logits.float()
                    ).mean()
                    real_hinge = (
                        real_patch_hinge
                        + global_loss_weight * real_global_hinge
                    ) / (1.0 + global_loss_weight)
                    _require_finite(
                        distributed,
                        "real forward",
                        real_patch_logits,
                        real_global_logits,
                        real_hinge,
                    )
                    real_hinge.backward()
                detached_real_patch = real_patch_logits.detach()
                detached_real_global = real_global_logits.detach()
                del real_patch_logits, real_global_logits
                del real_patch_hinge, real_global_hinge, real_hinge
                fake_patch_logits, fake_global_logits = discriminator_ddp(
                    fake,
                    augment=True,
                    generator=augment_generator,
                    return_global=True,
                )
                fake_patch_hinge = (
                    F.relu(1.0 + fake_patch_logits.float())
                    .flatten(1)
                    .mean(1)
                    .mean()
                )
                fake_global_hinge = F.relu(
                    1.0 + fake_global_logits.float()
                ).mean()
                fake_hinge = (
                    fake_patch_hinge
                    + global_loss_weight * fake_global_hinge
                ) / (1.0 + global_loss_weight)
                _require_finite(
                    distributed,
                    "fake forward",
                    fake_patch_logits,
                    fake_global_logits,
                    fake_hinge,
                )
                fake_hinge.backward()
                detached_fake_patch = fake_patch_logits.detach()
                detached_fake_global = fake_global_logits.detach()
                del fake_patch_logits, fake_global_logits
                del fake_patch_hinge, fake_global_hinge, fake_hinge

                if not tail_enabled:
                    for parameter in tail_parameters:
                        parameter.grad = None
                    clipped_parameters = head_parameters
                else:
                    clipped_parameters = parameters
                grad_norm = _grad_norm(clipped_parameters, max_grad_norm)
                _require_finite(distributed, "gradients", grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _, train_metrics = discriminator_hinge_loss(
                    detached_real_patch,
                    detached_fake_patch,
                    real_global_logits=detached_real_global,
                    fake_global_logits=detached_fake_global,
                    global_weight=global_loss_weight,
                )
                del detached_real_patch, detached_fake_patch
                del detached_real_global, detached_fake_global
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - started

                height, width = map(int, real.shape[-2:])
                reduced = _reduce_metrics(
                    {
                        **{
                            f"pretrain/train/{name}": value
                            for name, value in train_metrics.items()
                        },
                        "pretrain/grad_norm": grad_norm,
                        "pretrain/optimizer/backbone_lr": optimizer.param_groups[0][
                            "lr"
                        ],
                        "pretrain/optimizer/head_lr": optimizer.param_groups[1]["lr"],
                        "pretrain/stage_tail_enabled": float(tail_enabled),
                        "pretrain/data/epoch": epoch,
                        "pretrain/data/height": height,
                        "pretrain/data/width": width,
                        "pretrain/data/dino_patch_count": (height // 16)
                        * (width // 16),
                        "pretrain/performance/step_seconds": seconds,
                        "pretrain/performance/global_pairs_per_second": (
                            distributed.world_size / max(seconds, 1e-12)
                        ),
                        "pretrain/memory/allocated_gib": torch.cuda.memory_allocated(
                            device
                        )
                        / 2**30,
                        "pretrain/memory/max_allocated_gib": (
                            torch.cuda.max_memory_allocated(device) / 2**30
                        ),
                    },
                    distributed,
                )
                if distributed.is_main and (
                    step == 1 or (log_every > 0 and step % log_every == 0)
                ):
                    validation_due = step % validation_every == 0
                    logger.log_scalars(reduced, step=step, commit=not validation_due)
                    if step == 1 or step % max(1, log_every * 10) == 0:
                        echo(
                            f"step={step}/{total_steps} epoch={epoch}/{epochs} "
                            f"loss={reduced['pretrain/train/d_loss']:.4f} "
                            f"combined_acc="
                            f"{reduced['pretrain/train/'
                            'd_combined_balanced_accuracy']:.3f} "
                            f"patch/global="
                            f"{reduced['pretrain/train/d_balanced_accuracy']:.3f}/"
                            f"{reduced['pretrain/train/'
                            'd_global_balanced_accuracy']:.3f} "
                            f"grad={reduced['pretrain/grad_norm']:.3f} "
                            f"seconds={seconds:.2f}"
                        )

                if step % validation_every == 0:
                    last_validation = validate_and_log(step, epoch)
                    accuracy = last_validation["d_combined_balanced_accuracy"]
                    selection_score = min(
                        last_validation["d_combined_real_accuracy"],
                        last_validation["d_combined_fake_accuracy"],
                    )
                    selection_score -= abs(
                        last_validation["d_combined_real_accuracy"]
                        - last_validation["d_combined_fake_accuracy"]
                    )
                    if (
                        last_validation["d_logit_gap"] <= 0
                        or last_validation["d_global_logit_gap"] <= 0
                    ):
                        selection_score -= 1.0
                    if selection_score > best_score:
                        best_score = selection_score
                        best_accuracy = accuracy
                        checkpoint(
                            output_dir / "discriminator_pretrained_best.safetensors",
                            step,
                            epoch,
                        )
                    healthy_validation = validation_target_reached(
                        last_validation,
                        target_balanced_accuracy=target_balanced_accuracy,
                        target_min_class_accuracy=target_min_class_accuracy,
                        target_max_class_accuracy_gap=(
                            target_max_class_accuracy_gap
                        ),
                        target_min_branch_balanced_accuracy=(
                            target_min_branch_balanced_accuracy
                        ),
                    )
                    if healthy_validation and tail_enabled:
                        target_streak += 1
                    else:
                        target_streak = 0
                    if distributed.is_main:
                        logger.log_scalars(
                            {
                                "pretrain/validation/target_streak": target_streak,
                                "pretrain/validation/target_streak_required": (
                                    target_consecutive_validations
                                ),
                            },
                            step=step,
                        )
                    if target_streak >= target_consecutive_validations:
                        checkpoint(
                            output_dir / "discriminator_pretrained_target.safetensors",
                            step,
                            epoch,
                        )
                        target_reached = True
                        if distributed.is_main:
                            echo(
                                f"healthy validation target reached at step={step}; "
                                f"held for {target_streak} validations; stopping "
                                "before small-data overfit"
                            )
                if step % save_every == 0:
                    numbered = output_dir / (
                        f"discriminator_pretrain_step_{step:06d}.safetensors"
                    )
                    checkpoint(numbered, step, epoch)
                    if distributed.is_main:
                        removed = rotate_numbered_checkpoints(
                            output_dir, keep_checkpoints
                        )
                        suffix = f"; removed oldest steps={removed}" if removed else ""
                        echo(f"saved {numbered}{suffix}")
                    distributed.barrier()

                if target_reached:
                    break
            if target_reached:
                break

        completed_step = step
        completed_epoch = epoch
        if not target_reached and completed_step % validation_every:
            last_validation = validate_and_log(completed_step, completed_epoch)
            accuracy = last_validation["d_combined_balanced_accuracy"]
            selection_score = min(
                last_validation["d_combined_real_accuracy"],
                last_validation["d_combined_fake_accuracy"],
            )
            selection_score -= abs(
                last_validation["d_combined_real_accuracy"]
                - last_validation["d_combined_fake_accuracy"]
            )
            if (
                last_validation["d_logit_gap"] <= 0
                or last_validation["d_global_logit_gap"] <= 0
            ):
                selection_score -= 1.0
            if selection_score > best_score:
                best_score = selection_score
                best_accuracy = accuracy
                checkpoint(
                    output_dir / "discriminator_pretrained_best.safetensors",
                    completed_step,
                    completed_epoch,
                )
        checkpoint(
            output_dir / "discriminator_pretrained.safetensors",
            completed_step,
            completed_epoch,
        )
        echo(
            "pretraining complete: "
            f"{output_dir / 'discriminator_pretrained.safetensors'} "
            f"completed_step={completed_step}/{total_steps} "
            f"best_validation_balanced_accuracy={best_accuracy:.3f}"
        )
        exit_code = 0
    finally:
        logger.finish(exit_code=exit_code)


if __name__ == "__main__":
    main()
