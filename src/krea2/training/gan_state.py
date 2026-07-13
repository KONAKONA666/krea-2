"""Atomic, exact training-state persistence for GAN fine-tuning.

The discriminator checkpoint deliberately contains only state associated with
trainable parameters.  In particular, a frozen DINO backbone is not copied
into every training-state file.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from krea2.quantization.int8 import load_lora_state_tensors, lora_state_tensors

GAN_TRAINING_STATE_VERSION = 1
GAN_TRAINING_STATE_FORMAT = "krea2.gan_training_state"


def _cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Remove DDP-like ``.module`` wrappers without importing DDP."""
    seen: set[int] = set()
    while isinstance(getattr(module, "module", None), nn.Module):
        if id(module) in seen:
            raise RuntimeError("cyclic module wrapper")
        seen.add(id(module))
        module = module.module
    return module


def trainable_state_tensors(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return trainable parameters and their owning modules' buffers on CPU.

    Including buffers beneath the direct owner of a trainable parameter keeps
    spectral-normalization power-iteration vectors resumable while excluding
    the frozen part of a large backbone.
    """
    module = _unwrap_module(module)
    trainable = {
        name for name, parameter in module.named_parameters() if parameter.requires_grad
    }
    owners = {
        name
        for name, child in module.named_modules()
        if any(parameter.requires_grad for parameter in child.parameters(recurse=False))
    }
    selected: dict[str, torch.Tensor] = {}
    for name, tensor in module.state_dict().items():
        owner_match = any(
            (
                (not owner and "." not in name)
                or (bool(owner) and (name == owner or name.startswith(owner + ".")))
            )
            for owner in owners
        )
        if name in trainable or owner_match:
            selected[name] = tensor.detach().cpu()
    if trainable - selected.keys():
        missing = sorted(trainable - selected.keys())
        raise RuntimeError(f"trainable discriminator state is missing: {missing}")
    return selected


def load_trainable_state_tensors(
    module: nn.Module, tensors: Mapping[str, torch.Tensor]
) -> None:
    """Strictly restore the trainable subset produced above."""
    module = _unwrap_module(module)
    expected = set(trainable_state_tensors(module))
    found = set(tensors)
    if expected != found:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise RuntimeError(
            "trainable discriminator state mismatch: "
            f"missing={missing}, extra={extra}"
        )
    incompatible = module.load_state_dict(dict(tensors), strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "unexpected trainable discriminator state: "
            f"{sorted(incompatible.unexpected_keys)}"
        )


def capture_rng_state(device: torch.device | str | int | None = None) -> dict:
    """Capture CPU, local-CUDA, Python, and (when available) NumPy RNGs."""
    cuda_state = None
    cuda_device = (
        device is None
        or isinstance(device, int)
        or torch.device(device).type == "cuda"
    )
    if torch.cuda.is_available() and cuda_device:
        cuda_state = torch.cuda.get_rng_state(device)
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
        "python": random.getstate(),
    }
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        bit_generator, keys, position, has_gauss, cached_gaussian = (
            np.random.get_state()
        )
        state["numpy"] = {
            "bit_generator": bit_generator,
            "keys": torch.from_numpy(keys.copy()),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        }
    return _cpu_tree(state)


def restore_rng_state(
    state: Mapping[str, Any], device: torch.device | str | int | None = None
) -> None:
    """Restore one rank's RNG snapshot."""
    required = {"torch", "cuda", "python"}
    missing = required - state.keys()
    if missing:
        raise ValueError(f"rank RNG state is missing: {sorted(missing)}")
    torch.set_rng_state(state["torch"].cpu())
    random.setstate(state["python"])
    cuda_state = state["cuda"]
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise ValueError("saved CUDA RNG state cannot be restored without CUDA")
        torch.cuda.set_rng_state(cuda_state.cpu(), device=device)
    numpy_state = state.get("numpy")
    if numpy_state is not None:
        try:
            import numpy as np
        except ImportError as exc:
            raise ValueError("saved NumPy RNG state requires NumPy") from exc
        np.random.set_state(
            (
                numpy_state["bit_generator"],
                numpy_state["keys"].cpu().numpy(),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )


def _scheduler_state(scheduler: object | None) -> dict | None:
    return None if scheduler is None else _cpu_tree(scheduler.state_dict())


def write_gan_training_state(
    path: str | Path,
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    sampler: object,
    global_step: int,
    generator_step: int,
    discriminator_step: int,
    compatibility: Mapping[str, Any],
    initial_lora_digest: str,
    rank_rng_states: Sequence[Mapping[str, Any]] | None = None,
    generator_scheduler: object | None = None,
    discriminator_scheduler: object | None = None,
    wandb_run_id: str | None = None,
) -> Path:
    """Atomically write a complete, rank-independent GAN resume checkpoint."""
    counters = (int(global_step), int(generator_step), int(discriminator_step))
    if any(counter < 0 for counter in counters):
        raise ValueError("GAN training counters must be non-negative")
    if not initial_lora_digest:
        raise ValueError("initial LoRA digest must be non-empty")
    if rank_rng_states is None:
        rank_rng_states = [capture_rng_state()]
    if not rank_rng_states:
        raise ValueError("at least one rank RNG state is required")
    if not hasattr(sampler, "state_dict"):
        raise TypeError("sampler must implement state_dict()")

    state = {
        "format": GAN_TRAINING_STATE_FORMAT,
        "format_version": GAN_TRAINING_STATE_VERSION,
        "global_step": counters[0],
        "generator_step": counters[1],
        "discriminator_step": counters[2],
        "compatibility": _cpu_tree(dict(compatibility)),
        "initial_lora_digest": str(initial_lora_digest),
        "generator_lora": lora_state_tensors(_unwrap_module(generator)),
        "discriminator": trainable_state_tensors(discriminator),
        "generator_optimizer": _cpu_tree(generator_optimizer.state_dict()),
        "discriminator_optimizer": _cpu_tree(discriminator_optimizer.state_dict()),
        "generator_scheduler": _scheduler_state(generator_scheduler),
        "discriminator_scheduler": _scheduler_state(discriminator_scheduler),
        "sampler": _cpu_tree(sampler.state_dict()),
        "rank_rng_states": _cpu_tree(list(rank_rng_states)),
        "wandb_run_id": None if wandb_run_id is None else str(wandb_run_id),
    }

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


_REQUIRED_KEYS = {
    "format",
    "format_version",
    "global_step",
    "generator_step",
    "discriminator_step",
    "compatibility",
    "initial_lora_digest",
    "generator_lora",
    "discriminator",
    "generator_optimizer",
    "discriminator_optimizer",
    "generator_scheduler",
    "discriminator_scheduler",
    "sampler",
    "rank_rng_states",
    "wandb_run_id",
}


def _validate_loaded_shape(state: Any, source: str | Path) -> None:
    if not isinstance(state, dict):
        raise ValueError(f"invalid GAN training state: {source}")
    if state.get("format") != GAN_TRAINING_STATE_FORMAT or state.get(
        "format_version"
    ) != GAN_TRAINING_STATE_VERSION:
        raise ValueError(f"unsupported GAN training state: {source}")
    missing = _REQUIRED_KEYS - state.keys()
    if missing:
        raise ValueError(f"GAN training state is missing: {sorted(missing)}")
    for name in ("global_step", "generator_step", "discriminator_step"):
        value = state[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"invalid GAN training counter: {name}")
    if not isinstance(state["compatibility"], dict):
        raise ValueError("GAN compatibility config must be a mapping")
    if not isinstance(state["initial_lora_digest"], str) or not state[
        "initial_lora_digest"
    ]:
        raise ValueError("GAN initial LoRA digest is invalid")
    if not isinstance(state["rank_rng_states"], list) or not state[
        "rank_rng_states"
    ]:
        raise ValueError("GAN rank RNG states are invalid")
    mappings = {
        "generator_lora",
        "discriminator",
        "generator_optimizer",
        "discriminator_optimizer",
        "sampler",
    }
    invalid = sorted(name for name in mappings if not isinstance(state[name], dict))
    if invalid:
        raise ValueError(f"GAN training-state mappings are invalid: {invalid}")
    if any(not isinstance(item, dict) for item in state["rank_rng_states"]):
        raise ValueError("GAN rank RNG states are invalid")
    for name in ("generator_scheduler", "discriminator_scheduler"):
        if state[name] is not None and not isinstance(state[name], dict):
            raise ValueError(f"GAN {name.replace('_', ' ')} state is invalid")
    if state["wandb_run_id"] is not None and not isinstance(
        state["wandb_run_id"], str
    ):
        raise ValueError("GAN W&B run ID is invalid")


def load_gan_training_state(path: str | Path) -> dict:
    """Load and structurally validate a GAN training-state file on CPU."""
    source = Path(path)
    state = torch.load(source, map_location="cpu", weights_only=True)
    _validate_loaded_shape(state, source)
    return state


def validate_gan_training_state(
    state: Mapping[str, Any],
    expected_compatibility: Mapping[str, Any],
    *,
    initial_lora_digest: str | None = None,
    world_size: int | None = None,
) -> None:
    """Reject a checkpoint that cannot exactly continue the requested run."""
    _validate_loaded_shape(state, "in-memory state")
    actual = state["compatibility"]
    missing = object()
    mismatches = {
        key: (actual.get(key), requested)
        for key, requested in expected_compatibility.items()
        if actual.get(key, missing) != requested
    }
    if mismatches:
        details = ", ".join(
            f"{key}: saved={saved!r}, requested={requested!r}"
            for key, (saved, requested) in sorted(mismatches.items())
        )
        raise ValueError(f"incompatible GAN training state ({details})")
    if (
        initial_lora_digest is not None
        and state["initial_lora_digest"] != initial_lora_digest
    ):
        raise ValueError(
            "incompatible GAN training state (initial LoRA digest changed)"
        )
    if world_size is not None and len(state["rank_rng_states"]) != int(world_size):
        raise ValueError(
            "incompatible GAN training state "
            f"(saved world size={len(state['rank_rng_states'])}, "
            f"requested={int(world_size)})"
        )


def _restore_scheduler(
    name: str, scheduler: object | None, saved_state: Mapping | None
) -> None:
    if (scheduler is None) != (saved_state is None):
        raise ValueError(f"{name} scheduler configuration changed on resume")
    if scheduler is not None:
        scheduler.load_state_dict(dict(saved_state))


def _restore_sampler(sampler: object, state: Mapping[str, Any]) -> None:
    load_state_dict = getattr(sampler, "load_state_dict", None)
    if callable(load_state_dict):
        load_state_dict(dict(state))
        return
    set_epoch = getattr(sampler, "set_epoch", None)
    if not callable(set_epoch) or "epoch" not in state:
        raise TypeError("sampler must implement load_state_dict() or set_epoch()")
    cursor = int(state.get("start_index", state.get("cursor", 0)))
    try:
        set_epoch(int(state["epoch"]), start_index=cursor)
    except TypeError:
        set_epoch(int(state["epoch"]))
        if hasattr(sampler, "cursor"):
            sampler.cursor = cursor
        elif hasattr(sampler, "start_index"):
            sampler.start_index = cursor
        elif cursor:
            raise TypeError("sampler cannot restore its saved cursor")


def restore_gan_training_state(
    state_or_path: Mapping[str, Any] | str | Path,
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    sampler: object,
    generator_scheduler: object | None = None,
    discriminator_scheduler: object | None = None,
    expected_compatibility: Mapping[str, Any] | None = None,
    expected_initial_lora_digest: str | None = None,
    world_size: int | None = None,
    rank: int = 0,
    device: torch.device | str | int | None = None,
    restore_rng: bool = True,
) -> dict[str, int | str | None]:
    """Validate and restore all mutable GAN state, returning resume metadata."""
    if isinstance(state_or_path, (str, Path)):
        state = load_gan_training_state(state_or_path)
    else:
        state = dict(state_or_path)
        _validate_loaded_shape(state, "in-memory state")
    validate_gan_training_state(
        state,
        expected_compatibility or {},
        initial_lora_digest=expected_initial_lora_digest,
        world_size=world_size,
    )
    if not 0 <= int(rank) < len(state["rank_rng_states"]):
        raise ValueError("distributed rank is missing from GAN training state")

    load_lora_state_tensors(
        _unwrap_module(generator), state["generator_lora"], strict=True
    )
    load_trainable_state_tensors(discriminator, state["discriminator"])
    generator_optimizer.load_state_dict(state["generator_optimizer"])
    discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
    _restore_scheduler(
        "generator", generator_scheduler, state["generator_scheduler"]
    )
    _restore_scheduler(
        "discriminator", discriminator_scheduler, state["discriminator_scheduler"]
    )
    _restore_sampler(sampler, state["sampler"])
    if restore_rng:
        restore_rng_state(state["rank_rng_states"][int(rank)], device=device)

    return {
        "global_step": state["global_step"],
        "generator_step": state["generator_step"],
        "discriminator_step": state["discriminator_step"],
        "wandb_run_id": state["wandb_run_id"],
    }
