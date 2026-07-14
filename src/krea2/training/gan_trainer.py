"""Distributed DINOv3 patch-and-global GAN training for KREA 2 LoRA.

The generator starts from the realistic CC12M SFT adapter and is optimized
only through the final differentiable DRaFT-K integration steps.  The
discriminator classifies every DINOv3 patch token and its global CLS token;
only its final blocks, normalization, and spectral-normalized heads are
trainable.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import click
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from krea2.inference.int8 import (
    build_int8_autoencoder,
    build_int8_text_encoder,
    build_int8_transformer,
)
from krea2.inference.sampling import timesteps as inference_timesteps
from krea2.quantization.int8 import (
    lora_parameters,
    save_lora_adapters,
    set_lora_trainable,
)
from krea2.training.cache import offload_vae_encoder_to_cpu
from krea2.training.data import CC12M_ASPECT_BUCKETS, ImagePromptDataset
from krea2.training.disk_cache import (
    DiskCachedSFTDataset,
    DistributedShardSampler,
    collate_disk_cached_sft,
)
from krea2.training.distributed import (
    destroy_distributed,
    gather_objects,
    initialize_distributed,
    reduce_mean,
)
from krea2.training.gan_discriminator import (
    discriminator_hinge_loss,
    generator_hinge_loss,
    load_dinov3_patch_discriminator,
)
from krea2.training.gan_logging import WandbLogger
from krea2.training.gan_sampling import gan_sample_images
from krea2.training.gan_state import (
    capture_rng_state,
    load_gan_training_state,
    load_trainable_state_tensors,
    restore_gan_training_state,
    restore_rng_state,
    trainable_state_tensors,
    validate_gan_training_state,
    write_gan_training_state,
)
from krea2.training.trainer import apply_block_checkpointing


@dataclass(frozen=True)
class GANConfig:
    raw_checkpoint: str
    base_lora: str
    cache_dir: str
    csv_path: str
    output_dir: str
    dino_repo: str
    dino_weights: str
    discriminator_init: str | None = None
    batch_size: int = 1
    num_workers: int = 0
    seed: int = 42
    steps: int = 20
    draft_k: int = 3
    cfg: float = 4.5
    y1: float = 0.5
    y2: float = 1.15
    mu: float | None = None
    generator_every: int = 5
    generator_lr: float = 5e-5
    discriminator_backbone_lr: float = 5e-6
    discriminator_head_lr: float = 2e-4
    global_loss_weight: float = 1.0
    l2sp_weight: float = 0.1
    max_generator_grad_norm: float = 1.0
    max_discriminator_grad_norm: float = 1.0
    unfrozen_dino_blocks: int = 1
    validation_every: int = 100
    validation_size: int = 6
    validation_steps: int = 20
    validation_seed: int = 202_406
    save_every: int = 200
    keep_checkpoints: int = 10
    quantization_type: str = "rowwise"


class LoraL2SP:
    """Normalized L2-SP against the immutable starting SFT adapter."""

    def __init__(self, parameters: list[nn.Parameter]):
        self.parameters = parameters
        self.references = [
            parameter.detach().float().cpu().clone() for parameter in parameters
        ]
        self.denominators = [
            float(reference.square().mean().clamp_min(1e-8))
            for reference in self.references
        ]

    def __call__(self) -> torch.Tensor:
        if not self.parameters:
            raise RuntimeError("L2-SP requires at least one LoRA parameter")
        terms = [
            _L2SPTerm.apply(parameter, reference, denominator)
            for parameter, reference, denominator in zip(
                self.parameters,
                self.references,
                self.denominators,
                strict=True,
            )
        ]
        return torch.stack(terms).mean()


class _L2SPTerm(torch.autograd.Function):
    """Exact FP32 CPU anchor without retaining a GPU-sized subtraction graph."""

    @staticmethod
    def forward(ctx, parameter, reference, denominator):
        ctx.save_for_backward(parameter, reference)
        ctx.denominator = float(denominator)
        anchor = reference.to(device=parameter.device, non_blocking=True)
        return (parameter.detach() - anchor).square().mean() / ctx.denominator

    @staticmethod
    def backward(ctx, grad_output):
        parameter, reference = ctx.saved_tensors
        anchor = reference.to(device=parameter.device, non_blocking=True)
        scale = 2.0 / (parameter.numel() * ctx.denominator)
        grad_parameter = (parameter.detach() - anchor) * scale * grad_output
        return grad_parameter, None, None


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def require_distributed_finite(distributed, name: str, *values) -> None:
    """Fail every rank together before a non-finite value reaches an optimizer."""
    finite = torch.ones((), device=distributed.device, dtype=torch.int32)
    for value in values:
        tensor = torch.as_tensor(value, device=distributed.device)
        finite.bitwise_and_(torch.isfinite(tensor).all().to(torch.int32))
    if distributed.enabled:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not bool(finite.item()):
        raise FloatingPointError(f"non-finite GAN value detected: {name}")


_TENSOR_WIRE_KEY = "__krea2_tensor__"


def _rng_to_wire(value):
    """Convert RNG tensors to plain Python containers for distributed pickle."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {
            _TENSOR_WIRE_KEY: True,
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "values": tensor.reshape(-1).tolist(),
        }
    if isinstance(value, dict):
        return {key: _rng_to_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rng_to_wire(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_rng_to_wire(item) for item in value)
    return value


def _rng_from_wire(value):
    if isinstance(value, dict) and value.get(_TENSOR_WIRE_KEY) is True:
        dtype = getattr(torch, value["dtype"])
        return torch.tensor(value["values"], dtype=dtype).reshape(value["shape"])
    if isinstance(value, dict):
        return {key: _rng_from_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rng_from_wire(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_rng_from_wire(item) for item in value)
    return value


def gather_rng_states(distributed) -> list[dict]:
    local = _rng_to_wire(capture_rng_state(distributed.device))
    gathered = gather_objects(local, distributed)
    return [_rng_from_wire(item) for item in gathered]


def _as_float(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean().item())
    return float(value)


def _reduce_metrics(metrics: dict[str, object], distributed) -> dict[str, float]:
    reduced = {}
    for name, value in metrics.items():
        tensor = torch.as_tensor(value, device=distributed.device, dtype=torch.float32)
        reduced[name] = float(reduce_mean(tensor, distributed).item())
    return reduced


def _synchronize_discriminator_head_buffers(discriminator, distributed) -> None:
    """Keep spectral-normalization power vectors identical on every rank."""
    if not distributed.enabled:
        return
    for head in (discriminator.head, discriminator.global_head):
        for buffer in head.buffers():
            dist.broadcast(buffer, src=0)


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


_ADAM_MOMENT_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def move_adam_moments(
    optimizer: torch.optim.Optimizer, device: torch.device | str
) -> None:
    """Move Adam's large moments without moving its scalar step counters."""
    device = torch.device(device)
    for state in optimizer.state.values():
        for key in _ADAM_MOMENT_KEYS:
            value = state.get(key)
            if isinstance(value, torch.Tensor) and value.device != device:
                state[key] = value.to(device=device, non_blocking=False)


DISCRIMINATOR_CHECKPOINT_FORMAT = "krea2.dinov3_patch_discriminator"
DISCRIMINATOR_CHECKPOINT_VERSION = "2"
LEGACY_DISCRIMINATOR_CHECKPOINT_VERSION = "1"


def _upgrade_patch_only_discriminator_state(
    discriminator: nn.Module,
    tensors: dict[str, torch.Tensor],
) -> bool:
    """Initialize a missing CLS head from a legacy patch-head checkpoint."""

    expected = set(trainable_state_tensors(discriminator))
    found = set(tensors)
    global_names = {name for name in expected if name.startswith("global_head.")}
    if not global_names or expected - found != global_names or found - expected:
        return False
    additions: dict[str, torch.Tensor] = {}
    for global_name in global_names:
        patch_name = f"head.{global_name.removeprefix('global_head.')}"
        if patch_name not in tensors:
            return False
        additions[global_name] = tensors[patch_name].clone()
    tensors.update(additions)
    return True


def load_discriminator_initialization(
    discriminator: nn.Module,
    path: str | Path,
    *,
    unfrozen_dino_blocks: int,
) -> dict[str, str]:
    """Strictly load a standalone trainable DINO discriminator checkpoint.

    Legacy GAN discriminator checkpoints did not carry safetensors metadata,
    so metadata is optional.  When present, its format, version, and DINO tail
    depth must agree with the discriminator being initialized.
    """
    source = Path(path).expanduser()
    try:
        with safe_open(source, framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
        tensors = load_file(source, device="cpu")
    except Exception as exc:
        raise RuntimeError(
            f"failed to read discriminator initialization {source}: {exc}"
        ) from exc

    checkpoint_format = metadata.get("format")
    if checkpoint_format is not None:
        if checkpoint_format != DISCRIMINATOR_CHECKPOINT_FORMAT:
            raise RuntimeError(
                "unsupported discriminator initialization format: "
                f"{checkpoint_format!r}"
            )
        format_version = metadata.get("format_version")
        if format_version not in {
            LEGACY_DISCRIMINATOR_CHECKPOINT_VERSION,
            DISCRIMINATOR_CHECKPOINT_VERSION,
        }:
            raise RuntimeError(
                "unsupported discriminator initialization format version: "
                f"{format_version!r}"
            )
    checkpoint_blocks = metadata.get("unfrozen_dino_blocks")
    if checkpoint_blocks is not None:
        try:
            checkpoint_blocks_value = int(checkpoint_blocks)
        except ValueError as exc:
            raise RuntimeError(
                "invalid discriminator initialization unfrozen_dino_blocks: "
                f"{checkpoint_blocks!r}"
            ) from exc
        if checkpoint_blocks_value != int(unfrozen_dino_blocks):
            raise RuntimeError(
                "discriminator initialization DINO tail mismatch: "
                f"checkpoint={checkpoint_blocks_value}, "
                f"requested={int(unfrozen_dino_blocks)}"
            )
    nonfinite = sorted(
        name
        for name, tensor in tensors.items()
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
    )
    if nonfinite:
        raise RuntimeError(
            f"discriminator initialization contains non-finite tensors: {nonfinite}"
        )
    migrated_global_head = _upgrade_patch_only_discriminator_state(
        discriminator, tensors
    )
    if (
        migrated_global_head
        and metadata.get("format_version") == DISCRIMINATOR_CHECKPOINT_VERSION
    ):
        raise RuntimeError(
            "version 2 discriminator initialization is missing its global CLS head"
        )
    try:
        load_trainable_state_tensors(discriminator, tensors)
    except RuntimeError as exc:
        raise RuntimeError(
            f"invalid discriminator initialization {source}: {exc}"
        ) from exc
    if migrated_global_head:
        metadata["global_head_initialization"] = "copied_from_patch_head"
    return metadata


def _save_safetensors_atomic(
    tensors: dict[str, torch.Tensor],
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    save_file(
        {name: value.detach().cpu().contiguous() for name, value in tensors.items()},
        str(temporary),
        metadata=metadata,
    )
    temporary.replace(path)


def ensure_empty_conditioning(
    path: Path,
    *,
    distributed,
    quantization_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the CFG empty prompt once on rank zero and share it via disk."""
    if distributed.is_main and not path.is_file():
        encoder = build_int8_text_encoder(
            device=distributed.device,
            dtype=torch.bfloat16,
            quantization_type=quantization_type,
        )
        with torch.inference_mode():
            text, mask = encoder([""])
        valid = mask[0].bool()
        if not valid.any():
            raise RuntimeError("the empty prompt produced no valid text tokens")
        _save_safetensors_atomic(
            {
                "text_embeddings": text[:, valid].to(torch.bfloat16),
                "text_masks": torch.ones(
                    1, int(valid.sum()), dtype=torch.bool, device=text.device
                ),
            },
            path,
        )
        del encoder, text, mask
        torch.cuda.empty_cache()
    distributed.barrier()
    tensors = load_file(str(path), device="cpu")
    return tensors["text_embeddings"], tensors["text_masks"].bool()


def decode_cached_real(ae, latents: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Decode the cached posterior mode, i.e. decode(encode(real image))."""
    with torch.no_grad():
        return ae.decode(
            latents.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        ).clamp(-1, 1)


def checkpoint_files(output_dir: Path, step: int) -> tuple[Path, Path, Path]:
    return (
        output_dir / f"lora_step_{step:06d}.safetensors",
        output_dir / f"discriminator_step_{step:06d}.safetensors",
        output_dir / f"training_state_step_{step:06d}.pt",
    )


def rotate_checkpoints(output_dir: Path, keep: int) -> list[int]:
    """Keep the newest numbered checkpoint bundles, deleting oldest bundles."""
    if keep <= 0:
        return []
    states = sorted(
        output_dir.glob("training_state_step_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    removed = []
    for state_path in states[:-keep]:
        step = int(state_path.stem.rsplit("_", 1)[-1])
        for path in checkpoint_files(output_dir, step):
            path.unlink(missing_ok=True)
        removed.append(step)
    return removed


def _update_latest_link(target: Path, link: Path) -> None:
    temporary = link.with_name(f".{link.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target.name)
    temporary.replace(link)


def _save_lora_atomic(
    generator: nn.Module,
    path: Path,
    metadata: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
    try:
        save_lora_adapters(generator, temporary, metadata=metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_numbered_checkpoint(
    *,
    output_dir: Path,
    step: int,
    generator: nn.Module,
    discriminator: nn.Module,
    generator_optimizer,
    discriminator_optimizer,
    sampler,
    generator_step: int,
    discriminator_step: int,
    compatibility: dict,
    initial_lora_digest: str,
    rank_rng_states: list[dict],
    wandb_run_id: str | None,
    metadata: dict[str, str],
    keep_checkpoints: int,
) -> tuple[Path, list[int]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_path, discriminator_path, state_path = checkpoint_files(output_dir, step)
    _save_lora_atomic(generator, lora_path, metadata={**metadata, "step": str(step)})
    discriminator_state = trainable_state_tensors(discriminator)
    _save_safetensors_atomic(
        discriminator_state,
        discriminator_path,
        metadata={
            **metadata,
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": DISCRIMINATOR_CHECKPOINT_VERSION,
            "step": str(step),
        },
    )
    write_gan_training_state(
        state_path,
        generator=generator,
        discriminator=discriminator,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        sampler=sampler,
        global_step=step,
        generator_step=generator_step,
        discriminator_step=discriminator_step,
        compatibility=compatibility,
        initial_lora_digest=initial_lora_digest,
        rank_rng_states=rank_rng_states,
        wandb_run_id=wandb_run_id,
    )
    _update_latest_link(lora_path, output_dir / "lora_latest.safetensors")
    _update_latest_link(
        discriminator_path, output_dir / "discriminator_latest.safetensors"
    )
    _update_latest_link(state_path, output_dir / "training_state_latest.pt")
    return state_path, rotate_checkpoints(output_dir, keep_checkpoints)


def fixed_validation_indices(dataset_size: int, size: int, seed: int) -> list[int]:
    if size <= 0 or size > dataset_size:
        raise ValueError("validation size must be in [1, dataset size]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(dataset_size, generator=generator)[:size].tolist()


def _standard_schedule(
    *,
    latent_height: int,
    latent_width: int,
    compression: int,
    patch: int,
    steps: int,
    y1: float,
    y2: float,
    mu: float | None,
    device: torch.device,
) -> torch.Tensor:
    seq_len = (latent_height // patch) * (latent_width // patch)
    x1 = (256 // (compression * patch)) ** 2
    x2 = (1280 // (compression * patch)) ** 2
    values = inference_timesteps(seq_len, steps, x1, x2, y1=y1, y2=y2, mu=mu)
    return torch.tensor(values, device=device, dtype=torch.float32).unsqueeze(0)


def _save_validation_image(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = ((image.detach().float().cpu().clamp(-1, 1) + 1.0) * 0.5).clamp(0, 1)
    TF.to_pil_image(pixels).save(path)


@torch.no_grad()
def run_validation(
    *,
    generator: nn.Module,
    ae: nn.Module,
    dataset: DiskCachedSFTDataset,
    source_dataset: ImagePromptDataset,
    indices: list[int],
    empty_text: torch.Tensor,
    empty_mask: torch.Tensor,
    output_dir: Path,
    step: int,
    steps: int,
    guidance: float,
    seed: int,
    y1: float,
    y2: float,
    mu: float | None,
    distributed,
) -> list[dict]:
    """Generate deterministic deployment-schedule validation images per rank."""
    root_generator = getattr(generator, "module", generator)
    records = []
    patch = int(root_generator.config.patch)
    latent_height = latent_width = 512 // ae.compression
    schedule = _standard_schedule(
        latent_height=latent_height,
        latent_width=latent_width,
        compression=ae.compression,
        patch=patch,
        steps=steps,
        y1=y1,
        y2=y2,
        mu=mu,
        device=distributed.device,
    )
    for validation_position in range(
        distributed.rank, len(indices), distributed.world_size
    ):
        dataset_index = indices[validation_position]
        _, text, mask = dataset[dataset_index]
        image_seed = seed + validation_position
        sample = gan_sample_images(
            root_generator,
            ae,
            text_embeddings=text.unsqueeze(0),
            text_masks=mask.unsqueeze(0),
            negative_text_embeddings=empty_text,
            negative_text_masks=empty_mask,
            latent_height=latent_height,
            latent_width=latent_width,
            steps=steps,
            draft_k=min(3, steps - 1),
            guidance=guidance,
            timesteps=schedule,
            seed=image_seed,
            y1=y1,
            y2=y2,
            mu=mu,
            differentiable=False,
        )
        require_distributed_finite(distributed, "validation pixels", sample.pixels)
        path = (
            output_dir
            / "validation"
            / f"step_{step:06d}"
            / f"sample_{validation_position:02d}_rank_{distributed.rank}.png"
        )
        _save_validation_image(sample.pixels[0], path)
        prompt = source_dataset.rows[dataset_index]["prompt"]
        records.append(
            {
                "path": str(path),
                "prompt": prompt,
                "seed": image_seed,
                "rank": distributed.rank,
                "dataset_index": dataset_index,
                "position": validation_position,
            }
        )
    gathered = gather_objects(records, distributed)
    return sorted(
        [record for rank_records in gathered for record in rank_records],
        key=lambda record: record["position"],
    )


def schedule_metrics(schedule) -> dict[str, float]:
    times = schedule.timesteps.float()
    deltas = schedule.deltas.float().abs()
    return {
        "schedule/tau_mean": float(schedule.tau.float().mean()),
        "schedule/tau_min": float(schedule.tau.float().min()),
        "schedule/tau_max": float(schedule.tau.float().max()),
        "schedule/base_tau_mean": float(schedule.base_tau.float().mean()),
        "schedule/delta_mean": float(deltas.mean()),
        "schedule/delta_min": float(deltas.min()),
        "schedule/delta_max": float(deltas.max()),
        "schedule/mu": float(schedule.mu),
        "schedule/terminal_start": float(times[:, schedule.grad_start].mean()),
    }


def _max_cuda_memory(distributed) -> float:
    if distributed.device.type != "cuda":
        return 0.0
    value = torch.tensor(
        torch.cuda.max_memory_allocated(distributed.device) / 2**30,
        device=distributed.device,
        dtype=torch.float32,
    )
    if distributed.enabled:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.item())


def _validate_args(
    *,
    steps: int,
    draft_k: int,
    batch_size: int,
    generator_every: int,
    global_loss_weight: float,
    validation_size: int,
    validation_every: int,
    save_every: int,
    keep_checkpoints: int,
    train_steps: int | None,
    epochs: int | None,
) -> None:
    if not 0 < draft_k < steps:
        raise click.ClickException("--draft-k must be positive and less than --steps")
    if batch_size != 1:
        raise click.ClickException("this trainer currently requires --batch-size 1")
    if generator_every <= 0:
        raise click.ClickException("--generator-every must be positive")
    if not math.isfinite(global_loss_weight) or global_loss_weight < 0:
        raise click.ClickException("--global-loss-weight must be non-negative")
    if validation_size <= 0 or validation_size % 6 or validation_every < 0:
        raise click.ClickException(
            "--validation-size must be a positive multiple of 6 and "
            "--validation-every must be non-negative"
        )
    if save_every < 0 or keep_checkpoints <= 0:
        raise click.ClickException("invalid checkpoint cadence/retention")
    if train_steps is not None and epochs is not None:
        raise click.ClickException("--train-steps and --epochs are mutually exclusive")
    if train_steps is None and epochs is None:
        raise click.ClickException("pass either --train-steps or --epochs")
    if train_steps is not None and train_steps <= 0:
        raise click.ClickException("--train-steps must be positive")
    if epochs is not None and epochs <= 0:
        raise click.ClickException("--epochs must be positive")


@click.command(help="Train a KREA 2 LoRA with DINOv3 patch and CLS discriminators.")
@click.option(
    "--raw-checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(Path.home() / "krea2-raw.safetensors"),
    show_default=True,
)
@click.option(
    "--base-lora",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default="runs/cc12m-realistic-r64-lr5e-5/lora_latest.safetensors",
    show_default=True,
)
@click.option(
    "--cache-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=str(Path.home() / "cc12m/krea2_sft_cache_multires_short"),
    show_default=True,
)
@click.option(
    "--csv-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(Path.home() / "cc12m/photography.csv"),
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default="runs/diffusiongan-pilot",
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
@click.option(
    "--discriminator-init",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Strict trainable DINO patch-discriminator safetensors checkpoint "
        "used before optimizer and DDP construction."
    ),
)
@click.option("--train-steps", type=int, default=None)
@click.option("--epochs", type=int, default=None)
@click.option("--batch-size", type=int, default=1, show_default=True)
@click.option("--num-workers", type=int, default=0, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--steps", type=int, default=20, show_default=True)
@click.option("--draft-k", type=int, default=3, show_default=True)
@click.option("--cfg", type=float, default=4.5, show_default=True)
@click.option("--y1", type=float, default=0.5, show_default=True)
@click.option("--y2", type=float, default=1.15, show_default=True)
@click.option("--mu", type=float, default=None)
@click.option("--generator-every", type=int, default=5, show_default=True)
@click.option("--generator-lr", type=float, default=5e-5, show_default=True)
@click.option(
    "--discriminator-backbone-lr", type=float, default=5e-6, show_default=True
)
@click.option("--discriminator-head-lr", type=float, default=2e-4, show_default=True)
@click.option(
    "--global-loss-weight",
    type=float,
    default=1.0,
    show_default=True,
    help=(
        "CLS-head weight relative to patch loss. Both are normalized by "
        "1 + weight so the adversarial scale stays stable."
    ),
)
@click.option("--l2sp-weight", type=float, default=0.1, show_default=True)
@click.option("--max-generator-grad-norm", type=float, default=1.0, show_default=True)
@click.option(
    "--max-discriminator-grad-norm", type=float, default=1.0, show_default=True
)
@click.option("--unfrozen-dino-blocks", type=int, default=1, show_default=True)
@click.option("--validation-every", type=int, default=100, show_default=True)
@click.option("--validation-size", type=int, default=6, show_default=True)
@click.option("--validation-steps", type=int, default=20, show_default=True)
@click.option("--validation-seed", type=int, default=202406, show_default=True)
@click.option(
    "--validation-at-start/--no-validation-at-start", default=True, show_default=True
)
@click.option(
    "--validation-at-end/--no-validation-at-end", default=True, show_default=True
)
@click.option("--save-every", type=int, default=200, show_default=True)
@click.option("--keep-checkpoints", type=int, default=10, show_default=True)
@click.option(
    "--save-final-checkpoint/--no-save-final-checkpoint",
    default=True,
    show_default=True,
)
@click.option("--log-every", type=int, default=1, show_default=True)
@click.option("--checkpoint-vae/--no-checkpoint-vae", default=True, show_default=True)
@click.option(
    "--quantization-type",
    type=click.Choice(["rowwise", "blockwise"]),
    default="rowwise",
    show_default=True,
)
@click.option(
    "--resume-training-state",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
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
    raw_checkpoint,
    base_lora,
    cache_dir,
    csv_path,
    output_dir,
    dino_repo,
    dino_weights,
    discriminator_init,
    train_steps,
    epochs,
    batch_size,
    num_workers,
    seed,
    steps,
    draft_k,
    cfg,
    y1,
    y2,
    mu,
    generator_every,
    generator_lr,
    discriminator_backbone_lr,
    discriminator_head_lr,
    global_loss_weight,
    l2sp_weight,
    max_generator_grad_norm,
    max_discriminator_grad_norm,
    unfrozen_dino_blocks,
    validation_every,
    validation_size,
    validation_steps,
    validation_seed,
    validation_at_start,
    validation_at_end,
    save_every,
    keep_checkpoints,
    save_final_checkpoint,
    log_every,
    checkpoint_vae,
    quantization_type,
    resume_training_state,
    wandb_mode,
    wandb_project,
    env_file,
):
    if train_steps is None and epochs is None:
        train_steps = 100
    _validate_args(
        steps=steps,
        draft_k=draft_k,
        batch_size=batch_size,
        generator_every=generator_every,
        global_loss_weight=global_loss_weight,
        validation_size=validation_size,
        validation_every=validation_every,
        save_every=save_every,
        keep_checkpoints=keep_checkpoints,
        train_steps=train_steps,
        epochs=epochs,
    )
    raw_checkpoint = Path(raw_checkpoint).expanduser().resolve()
    base_lora = Path(base_lora).expanduser().resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    csv_path = Path(csv_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    dino_repo = Path(dino_repo).expanduser().resolve()
    dino_weights = Path(dino_weights).expanduser().resolve()
    discriminator_init = (
        None
        if discriminator_init is None
        else Path(discriminator_init).expanduser().resolve()
    )
    env_file = Path(env_file).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    distributed = initialize_distributed()
    echo = click.echo if distributed.is_main else lambda *args, **kwargs: None
    try:
        _run_training(
            distributed=distributed,
            echo=echo,
            raw_checkpoint=raw_checkpoint,
            base_lora=base_lora,
            cache_dir=cache_dir,
            csv_path=csv_path,
            output_dir=output_dir,
            dino_repo=dino_repo,
            dino_weights=dino_weights,
            discriminator_init=discriminator_init,
            train_steps=train_steps,
            epochs=epochs,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            steps=steps,
            draft_k=draft_k,
            cfg=cfg,
            y1=y1,
            y2=y2,
            mu=mu,
            generator_every=generator_every,
            generator_lr=generator_lr,
            discriminator_backbone_lr=discriminator_backbone_lr,
            discriminator_head_lr=discriminator_head_lr,
            global_loss_weight=global_loss_weight,
            l2sp_weight=l2sp_weight,
            max_generator_grad_norm=max_generator_grad_norm,
            max_discriminator_grad_norm=max_discriminator_grad_norm,
            unfrozen_dino_blocks=unfrozen_dino_blocks,
            validation_every=validation_every,
            validation_size=validation_size,
            validation_steps=validation_steps,
            validation_seed=validation_seed,
            validation_at_start=validation_at_start,
            validation_at_end=validation_at_end,
            save_every=save_every,
            keep_checkpoints=keep_checkpoints,
            save_final_checkpoint=save_final_checkpoint,
            log_every=log_every,
            checkpoint_vae=checkpoint_vae,
            quantization_type=quantization_type,
            resume_training_state=resume_training_state,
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
    raw_checkpoint: Path,
    base_lora: Path,
    cache_dir: Path,
    csv_path: Path,
    output_dir: Path,
    dino_repo: Path,
    dino_weights: Path,
    discriminator_init: Path | None,
    train_steps: int | None,
    epochs: int | None,
    batch_size: int,
    num_workers: int,
    seed: int,
    steps: int,
    draft_k: int,
    cfg: float,
    y1: float,
    y2: float,
    mu: float | None,
    generator_every: int,
    generator_lr: float,
    discriminator_backbone_lr: float,
    discriminator_head_lr: float,
    global_loss_weight: float,
    l2sp_weight: float,
    max_generator_grad_norm: float,
    max_discriminator_grad_norm: float,
    unfrozen_dino_blocks: int,
    validation_every: int,
    validation_size: int,
    validation_steps: int,
    validation_seed: int,
    validation_at_start: bool,
    validation_at_end: bool,
    save_every: int,
    keep_checkpoints: int,
    save_final_checkpoint: bool,
    log_every: int,
    checkpoint_vae: bool,
    quantization_type: str,
    resume_training_state: Path | None,
    wandb_mode: str,
    wandb_project: str,
    env_file: Path,
) -> None:
    device = distributed.device
    if device.type != "cuda":
        raise click.ClickException("GAN training requires CUDA")
    if distributed.world_size != 6:
        raise click.ClickException(
            "GAN training requires six torchrun processes so each validation "
            "image is generated by one GPU"
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed + distributed.rank)
    torch.cuda.manual_seed(seed + distributed.rank)

    resume_state = (
        load_gan_training_state(resume_training_state)
        if resume_training_state is not None
        else None
    )
    initial_step = 0 if resume_state is None else int(resume_state["global_step"])
    generator_step = 0 if resume_state is None else int(resume_state["generator_step"])
    discriminator_step = (
        0 if resume_state is None else int(resume_state["discriminator_step"])
    )
    wandb_run_id = None if resume_state is None else resume_state["wandb_run_id"]

    empty_text, empty_mask = ensure_empty_conditioning(
        cache_dir / "empty_prompt.safetensors",
        distributed=distributed,
        quantization_type=quantization_type,
    )
    dataset = DiskCachedSFTDataset(cache_dir)
    if validation_size > len(dataset):
        raise click.ClickException("--validation-size exceeds the cached dataset")
    source_dataset = ImagePromptDataset(
        csv_path,
        dataset_format="cc12m-realistic",
        caption_column="caption_llava_short",
        aspect_buckets=CC12M_ASPECT_BUCKETS,
    )
    if len(source_dataset) != len(dataset):
        raise click.ClickException(
            "the source CSV and latent cache contain different row counts"
        )
    sampler = DistributedShardSampler(
        dataset.bucket_shards,
        batch_size=batch_size,
        num_replicas=distributed.world_size,
        rank=distributed.rank,
        seed=seed + 1_000_000,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        collate_fn=collate_disk_cached_sft,
    )
    updates_to_run = (
        int(train_steps) if train_steps is not None else int(epochs) * sampler.updates
    )
    final_step = initial_step + updates_to_run
    echo(
        f"dataset rows={len(dataset)} updates_per_epoch={sampler.updates} "
        f"padding={sampler.padding} run_steps={updates_to_run}"
    )

    digest_box = [sha256_file(base_lora) if distributed.is_main else None]
    if distributed.enabled:
        dist.broadcast_object_list(digest_box, src=0)
    initial_lora_digest = str(digest_box[0])
    discriminator_init_record = None
    discriminator_init_digest = None
    discriminator_init_metadata: dict[str, str] = {}
    if discriminator_init is not None:
        discriminator_init_record = str(discriminator_init)
        discriminator_digest_box = [
            sha256_file(discriminator_init) if distributed.is_main else None
        ]
        if distributed.enabled:
            dist.broadcast_object_list(discriminator_digest_box, src=0)
        discriminator_init_digest = str(discriminator_digest_box[0])
    elif resume_state is not None:
        saved_compatibility = resume_state["compatibility"]
        discriminator_init_record = saved_compatibility.get("discriminator_init")
        discriminator_init_digest = saved_compatibility.get("discriminator_init_digest")
        discriminator_init_metadata = dict(
            saved_compatibility.get("discriminator_init_metadata") or {}
        )

    echo("loading decode-only VAE")
    ae = build_int8_autoencoder(device=device, dtype=torch.bfloat16)
    offloaded = offload_vae_encoder_to_cpu(ae)
    echo(f"offloaded VAE encode modules: {','.join(offloaded) or 'none'}")
    echo("loading INT8 KREA 2 generator and starting SFT adapter")
    generator = build_int8_transformer(
        checkpoint_path=raw_checkpoint,
        device=device,
        dtype=torch.bfloat16,
        lora=base_lora,
        quantization_type=quantization_type,
    )
    trainable_targets = set_lora_trainable(generator, "all")
    generator_parameters = list(lora_parameters(generator))
    if not generator_parameters:
        raise click.ClickException("the generator contains no trainable LoRA weights")
    l2sp = LoraL2SP(generator_parameters)
    apply_block_checkpointing(generator)
    generator_optimizer = torch.optim.AdamW(
        generator_parameters,
        lr=generator_lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )

    echo("loading DINOv3 H+/16 patch discriminator")
    discriminator = load_dinov3_patch_discriminator(
        dino_repo,
        dino_weights,
        device=device,
        unfrozen_blocks=unfrozen_dino_blocks,
        use_bf16_autocast=True,
    )
    if discriminator_init is not None:
        echo(
            "loading pretrained discriminator "
            f"{discriminator_init} (sha256={discriminator_init_digest[:12]})"
        )
        try:
            discriminator_init_metadata = load_discriminator_initialization(
                discriminator,
                discriminator_init,
                unfrozen_dino_blocks=unfrozen_dino_blocks,
            )
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
    _synchronize_discriminator_head_buffers(discriminator, distributed)
    discriminator_groups = discriminator.optimizer_param_groups(
        backbone_lr=discriminator_backbone_lr,
        head_lr=discriminator_head_lr,
        backbone_weight_decay=0.0,
        head_weight_decay=0.01,
    )
    discriminator_parameters = [
        parameter for group in discriminator_groups for parameter in group["params"]
    ]
    discriminator_optimizer = torch.optim.AdamW(
        discriminator_groups,
        betas=(0.0, 0.99),
    )

    config = GANConfig(
        raw_checkpoint=str(raw_checkpoint),
        base_lora=str(base_lora),
        cache_dir=str(cache_dir),
        csv_path=str(csv_path),
        output_dir=str(output_dir),
        dino_repo=str(dino_repo),
        dino_weights=str(dino_weights),
        discriminator_init=discriminator_init_record,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        steps=steps,
        draft_k=draft_k,
        cfg=cfg,
        y1=y1,
        y2=y2,
        mu=mu,
        generator_every=generator_every,
        generator_lr=generator_lr,
        discriminator_backbone_lr=discriminator_backbone_lr,
        discriminator_head_lr=discriminator_head_lr,
        global_loss_weight=global_loss_weight,
        l2sp_weight=l2sp_weight,
        max_generator_grad_norm=max_generator_grad_norm,
        max_discriminator_grad_norm=max_discriminator_grad_norm,
        unfrozen_dino_blocks=unfrozen_dino_blocks,
        validation_every=validation_every,
        validation_size=validation_size,
        validation_steps=validation_steps,
        validation_seed=validation_seed,
        save_every=save_every,
        keep_checkpoints=keep_checkpoints,
        quantization_type=quantization_type,
    )
    compatibility = {
        "format": "krea2-dinov3-patch-cls-gan-v2",
        "raw_checkpoint": str(raw_checkpoint),
        "base_lora": str(base_lora),
        "cache_fingerprint": dataset.fingerprint,
        "dataset_size": len(dataset),
        "world_size": distributed.world_size,
        "batch_size": batch_size,
        "seed": seed,
        "steps": steps,
        "draft_k": draft_k,
        "cfg": float(cfg),
        "y1": float(y1),
        "y2": float(y2),
        "mu": None if mu is None else float(mu),
        "generator_every": generator_every,
        "generator_lr": float(generator_lr),
        "discriminator_backbone_lr": float(discriminator_backbone_lr),
        "discriminator_head_lr": float(discriminator_head_lr),
        "global_loss_weight": float(global_loss_weight),
        "l2sp_weight": float(l2sp_weight),
        "max_generator_grad_norm": float(max_generator_grad_norm),
        "max_discriminator_grad_norm": float(max_discriminator_grad_norm),
        "unfrozen_dino_blocks": unfrozen_dino_blocks,
        "dino_weights": str(dino_weights),
        "quantization_type": quantization_type,
        "wandb_project": wandb_project,
        "generator_optimizer_moment_offload": "cpu_between_updates",
    }
    if discriminator_init_record is not None:
        compatibility.update(
            {
                "discriminator_init": discriminator_init_record,
                "discriminator_init_digest": discriminator_init_digest,
                "discriminator_init_metadata": discriminator_init_metadata,
            }
        )
    if resume_state is not None:
        try:
            validate_gan_training_state(
                resume_state,
                compatibility,
                initial_lora_digest=initial_lora_digest,
                world_size=distributed.world_size,
            )
            metadata = restore_gan_training_state(
                resume_state,
                generator=generator,
                discriminator=discriminator,
                generator_optimizer=generator_optimizer,
                discriminator_optimizer=discriminator_optimizer,
                sampler=sampler,
                expected_compatibility=compatibility,
                expected_initial_lora_digest=initial_lora_digest,
                world_size=distributed.world_size,
                rank=distributed.rank,
                device=device,
                restore_rng=False,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise click.ClickException(str(exc)) from exc
        initial_step = int(metadata["global_step"])
        generator_step = int(metadata["generator_step"])
        discriminator_step = int(metadata["discriminator_step"])
        wandb_run_id = metadata["wandb_run_id"]
        move_adam_moments(generator_optimizer, "cpu")

    generator_ddp = (
        DistributedDataParallel(
            generator,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        if distributed.enabled
        else generator
    )
    discriminator_ddp = (
        DistributedDataParallel(
            discriminator,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        if distributed.enabled
        else discriminator
    )
    validation_indices = fixed_validation_indices(
        len(dataset), validation_size, validation_seed
    )
    run_config = {
        **asdict(config),
        "initial_step": initial_step,
        "final_step": final_step,
        "epochs": epochs,
        "train_steps": updates_to_run,
        "global_batch_size": batch_size * distributed.world_size,
        "dataset_fingerprint": dataset.fingerprint,
        "validation_indices": validation_indices,
        "validation_at_start": validation_at_start,
        "validation_at_end": validation_at_end,
        "save_final_checkpoint": save_final_checkpoint,
        "augmentation": {
            "policy": "color,translation,cutout",
            "brightness": discriminator.augmentation.brightness,
            "saturation": discriminator.augmentation.saturation,
            "contrast": discriminator.augmentation.contrast,
            "translation_ratio": discriminator.augmentation.translation_ratio,
            "cutout_ratio": discriminator.augmentation.cutout_ratio,
        },
        "trainable_lora_modules": len(trainable_targets),
        "trainable_generator_parameters": sum(p.numel() for p in generator_parameters),
        "trainable_discriminator_parameters": sum(
            p.numel() for p in discriminator_parameters
        ),
        "discriminator_init_digest": discriminator_init_digest,
        "discriminator_init_metadata": discriminator_init_metadata,
        "generator_optimizer_moment_offload": "cpu_between_updates",
    }
    logger = WandbLogger(
        rank=distributed.rank,
        mode=wandb_mode,
        project=wandb_project,
        config=run_config,
        run_id=wandb_run_id,
        env_file=env_file,
        name=output_dir.name,
        output_dir=output_dir,
        tags=["krea2", "dinov3", "patchgan", "cls", "draft-k"],
    )
    wandb_run_id = logger.run_id
    if resume_state is not None:
        restore_rng_state(
            resume_state["rank_rng_states"][distributed.rank], device=device
        )
    metadata = {
        "objective": "dinov3_patch_cls_gan",
        "initial_lora_digest": initial_lora_digest,
        "rank": "64",
        "quantization_type": quantization_type,
        "steps": str(steps),
        "draft_k": str(draft_k),
        "cfg": str(cfg),
        "generator_lr": str(generator_lr),
        "discriminator_backbone_lr": str(discriminator_backbone_lr),
        "discriminator_head_lr": str(discriminator_head_lr),
        "global_loss_weight": str(global_loss_weight),
        "unfrozen_dino_blocks": str(unfrozen_dino_blocks),
        "l2sp_weight": str(l2sp_weight),
    }
    if discriminator_init_record is not None:
        metadata.update(
            {
                "discriminator_init": discriminator_init_record,
                "discriminator_init_digest": str(discriminator_init_digest),
                "discriminator_init_format": discriminator_init_metadata.get(
                    "format", "legacy-metadata-less"
                ),
            }
        )
    generator_parameter_count = sum(p.numel() for p in generator_parameters)
    discriminator_parameter_count = sum(p.numel() for p in discriminator_parameters)
    echo(
        f"trainable generator parameters={generator_parameter_count:,} "
        f"discriminator parameters={discriminator_parameter_count:,}"
    )

    def validate(step: int) -> None:
        records = run_validation(
            generator=generator,
            ae=ae,
            dataset=dataset,
            source_dataset=source_dataset,
            indices=validation_indices,
            empty_text=empty_text,
            empty_mask=empty_mask,
            output_dir=output_dir,
            step=step,
            steps=validation_steps,
            guidance=cfg,
            seed=validation_seed,
            y1=y1,
            y2=y2,
            mu=mu,
            distributed=distributed,
        )
        if distributed.is_main:
            logger.log_validation(
                [record["path"] for record in records],
                prompts=[record["prompt"] for record in records],
                seeds=[record["seed"] for record in records],
                ranks=[record["rank"] for record in records],
                step=step,
            )
            echo(f"validation step={step} saved to {Path(records[0]['path']).parent}")
        distributed.barrier()

    def save_checkpoint(step: int) -> None:
        rank_rng_states = gather_rng_states(distributed)
        if distributed.is_main:
            state_path, removed = save_numbered_checkpoint(
                output_dir=output_dir,
                step=step,
                generator=generator,
                discriminator=discriminator,
                generator_optimizer=generator_optimizer,
                discriminator_optimizer=discriminator_optimizer,
                sampler=sampler,
                generator_step=generator_step,
                discriminator_step=discriminator_step,
                compatibility=compatibility,
                initial_lora_digest=initial_lora_digest,
                rank_rng_states=rank_rng_states,
                wandb_run_id=wandb_run_id,
                metadata=metadata,
                keep_checkpoints=keep_checkpoints,
            )
            suffix = f"; removed oldest steps={removed}" if removed else ""
            echo(f"saved {state_path}{suffix}")
        distributed.barrier()

    exit_code = 1
    try:
        if validation_at_start and resume_state is None:
            validate(initial_step)

        data_iter = iter(loader)
        samples_in_epoch = sampler.start_index
        data_epoch = sampler.epoch
        torch.cuda.reset_peak_memory_stats(device)
        for local_step in range(1, updates_to_run + 1):
            step = initial_step + local_step
            _sync(device)
            step_start = time.perf_counter()
            try:
                latents, text_embeddings, text_masks = next(data_iter)
            except StopIteration:
                data_epoch += 1
                sampler.set_epoch(data_epoch)
                samples_in_epoch = 0
                data_iter = iter(loader)
                latents, text_embeddings, text_masks = next(data_iter)
            samples_in_epoch += batch_size
            sampler.start_index = min(samples_in_epoch, sampler.num_samples)

            latent_height, latent_width = map(int, latents.shape[-2:])
            trajectory_generator = torch.Generator(device=device).manual_seed(
                seed + step * distributed.world_size + distributed.rank
            )
            augment_generator = torch.Generator(device=device).manual_seed(
                seed + 500_000_000 + step * distributed.world_size + distributed.rank
            )

            generation_start = time.perf_counter()
            discriminator_fake = gan_sample_images(
                generator,
                ae,
                text_embeddings=text_embeddings,
                text_masks=text_masks,
                negative_text_embeddings=empty_text,
                negative_text_masks=empty_mask,
                latent_height=latent_height,
                latent_width=latent_width,
                steps=steps,
                draft_k=draft_k,
                guidance=cfg,
                generator=trajectory_generator,
                y1=y1,
                y2=y2,
                mu=mu,
                differentiable=False,
            )
            real_images = decode_cached_real(ae, latents, device)
            require_distributed_finite(
                distributed,
                "generated/real pixels",
                discriminator_fake.pixels,
                real_images,
            )
            _sync(device)
            generation_seconds = time.perf_counter() - generation_start

            discriminator_start = time.perf_counter()
            discriminator.train()
            discriminator.set_discriminator_requires_grad(True)
            discriminator_optimizer.zero_grad(set_to_none=True)
            sync_context = (
                discriminator_ddp.no_sync() if distributed.enabled else nullcontext()
            )
            with sync_context:
                real_patch_logits, real_global_logits = discriminator_ddp(
                    real_images,
                    for_generator=False,
                    augment=True,
                    generator=augment_generator,
                    return_global=True,
                )
                require_distributed_finite(
                    distributed,
                    "real logits",
                    real_patch_logits,
                    real_global_logits,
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
                    real_patch_hinge + global_loss_weight * real_global_hinge
                ) / (1.0 + global_loss_weight)
                real_hinge.backward()
            detached_real_patch_logits = real_patch_logits.detach()
            detached_real_global_logits = real_global_logits.detach()
            del real_patch_logits, real_global_logits
            del real_patch_hinge, real_global_hinge, real_hinge
            fake_patch_logits, fake_global_logits = discriminator_ddp(
                discriminator_fake.pixels.detach(),
                for_generator=False,
                augment=True,
                generator=augment_generator,
                return_global=True,
            )
            require_distributed_finite(
                distributed,
                "fake logits",
                fake_patch_logits,
                fake_global_logits,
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
                fake_patch_hinge + global_loss_weight * fake_global_hinge
            ) / (1.0 + global_loss_weight)
            fake_hinge.backward()
            detached_fake_patch_logits = fake_patch_logits.detach()
            detached_fake_global_logits = fake_global_logits.detach()
            del fake_patch_logits, fake_global_logits
            del fake_patch_hinge, fake_global_hinge, fake_hinge
            discriminator_grad_norm = _grad_norm(
                discriminator_parameters, max_discriminator_grad_norm
            )
            require_distributed_finite(
                distributed, "discriminator gradients", discriminator_grad_norm
            )
            discriminator_optimizer.step()
            discriminator_step += 1
            discriminator_optimizer.zero_grad(set_to_none=True)
            _, discriminator_metrics = discriminator_hinge_loss(
                detached_real_patch_logits,
                detached_fake_patch_logits,
                real_global_logits=detached_real_global_logits,
                fake_global_logits=detached_fake_global_logits,
                global_weight=global_loss_weight,
            )
            del detached_real_patch_logits, detached_fake_patch_logits
            del detached_real_global_logits, detached_fake_global_logits
            _sync(device)
            discriminator_seconds = time.perf_counter() - discriminator_start

            generator_metrics = {}
            generator_seconds = 0.0
            generator_grad_norm = torch.zeros((), device=device)
            if step % generator_every == 0:
                generator_start = time.perf_counter()
                generator_optimizer.zero_grad(set_to_none=True)
                replay = gan_sample_images(
                    generator_ddp,
                    ae,
                    text_embeddings=text_embeddings,
                    text_masks=text_masks,
                    negative_text_embeddings=empty_text,
                    negative_text_masks=empty_mask,
                    steps=steps,
                    draft_k=draft_k,
                    guidance=cfg,
                    noise=discriminator_fake.noise,
                    timesteps=discriminator_fake.schedule.timesteps,
                    y1=y1,
                    y2=y2,
                    mu=mu,
                    differentiable=True,
                    checkpoint_vae=checkpoint_vae,
                )
                require_distributed_finite(
                    distributed, "generator replay pixels", replay.pixels
                )
                with discriminator.frozen_for_generator():
                    generator_patch_logits, generator_global_logits = discriminator(
                        replay.pixels,
                        for_generator=True,
                        augment=True,
                        generator=augment_generator,
                        return_global=True,
                    )
                    adversarial_loss, generator_metrics = generator_hinge_loss(
                        generator_patch_logits,
                        global_logits=generator_global_logits,
                        global_weight=global_loss_weight,
                    )
                    regularization = l2sp()
                    generator_loss = adversarial_loss + l2sp_weight * regularization
                    require_distributed_finite(
                        distributed,
                        "generator loss",
                        generator_patch_logits,
                        generator_global_logits,
                        adversarial_loss,
                        regularization,
                        generator_loss,
                    )
                    generator_loss.backward()
                generator_grad_norm = _grad_norm(
                    generator_parameters, max_generator_grad_norm
                )
                require_distributed_finite(
                    distributed, "generator gradients", generator_grad_norm
                )
                move_adam_moments(generator_optimizer, device)
                generator_optimizer.step()
                move_adam_moments(generator_optimizer, "cpu")
                generator_step += 1
                generator_optimizer.zero_grad(set_to_none=True)
                generator_metrics = {
                    **generator_metrics,
                    "g_loss": generator_loss.detach(),
                    "g_l2sp": regularization.detach(),
                    "g_l2sp_weighted": (l2sp_weight * regularization).detach(),
                }
                del replay, generator_patch_logits, generator_global_logits
                del adversarial_loss
                del regularization, generator_loss
                _sync(device)
                generator_seconds = time.perf_counter() - generator_start

            _sync(device)
            step_seconds = time.perf_counter() - step_start
            height, width = map(int, real_images.shape[-2:])
            prefixed_discriminator = {
                f"discriminator/{name}": value
                for name, value in discriminator_metrics.items()
            }
            prefixed_generator = {
                f"generator/{name}": value for name, value in generator_metrics.items()
            }
            metrics = {
                **prefixed_discriminator,
                **prefixed_generator,
                **schedule_metrics(discriminator_fake.schedule),
                "grad_norm/discriminator": discriminator_grad_norm,
                "grad_norm/generator": generator_grad_norm,
                "optimizer/generator_lr": generator_optimizer.param_groups[0]["lr"],
                "optimizer/discriminator_backbone_lr": (
                    discriminator_optimizer.param_groups[0]["lr"]
                ),
                "optimizer/discriminator_head_lr": (
                    discriminator_optimizer.param_groups[1]["lr"]
                ),
                "step/generator_updates": generator_step,
                "step/discriminator_updates": discriminator_step,
                "data/epoch": data_epoch,
                "data/height": height,
                "data/width": width,
                "data/dino_patch_count": (height // 16) * (width // 16),
                "performance/generation_seconds": generation_seconds,
                "performance/discriminator_seconds": discriminator_seconds,
                "performance/generator_seconds": generator_seconds,
                "performance/step_seconds": step_seconds,
                "performance/steps_per_second": 1.0 / max(step_seconds, 1e-12),
                "performance/global_samples_per_second": (
                    batch_size * distributed.world_size / max(step_seconds, 1e-12)
                ),
                "memory/allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
                "memory/reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
                "memory/max_allocated_gib": _max_cuda_memory(distributed),
            }
            periodic_validation_due = (
                validation_every > 0 and step % validation_every == 0
            )
            final_validation_due = (
                validation_at_end
                and local_step == updates_to_run
                and not periodic_validation_due
            )
            if local_step == 1 or (log_every > 0 and step % log_every == 0):
                reduced = _reduce_metrics(metrics, distributed)
                if distributed.is_main:
                    logger.log_scalars(
                        reduced,
                        step=step,
                        commit=not (periodic_validation_due or final_validation_due),
                    )
                    g_text = (
                        f" g={reduced['generator/g_loss']:.4f}"
                        if "generator/g_loss" in reduced
                        else ""
                    )
                    echo(
                        f"step={step}/{final_step} "
                        f"d={reduced['discriminator/d_loss']:.4f}{g_text} "
                        f"tau={reduced['schedule/tau_mean']:.3f} "
                        f"time={reduced['performance/step_seconds']:.2f}s "
                        f"peak={reduced['memory/max_allocated_gib']:.2f}GiB"
                    )

            del discriminator_fake, real_images
            if save_every > 0 and step % save_every == 0:
                save_checkpoint(step)
            if periodic_validation_due:
                validate(step)

        if save_final_checkpoint and (save_every <= 0 or final_step % save_every != 0):
            save_checkpoint(final_step)
        if validation_at_end and (
            validation_every <= 0 or final_step % validation_every != 0
        ):
            validate(final_step)
        exit_code = 0
    finally:
        logger.finish(exit_code=exit_code)


if __name__ == "__main__":
    main()
