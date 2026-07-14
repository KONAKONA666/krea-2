"""DINOv3 patch discriminator and numerically stable GAN objectives.

The discriminator deliberately has two forward paths:

* The discriminator path detaches the frozen DINO prefix and only records the
  last ``unfrozen_blocks`` plus the final norm and patch head in autograd.
* The generator path checkpoints every transformer block.  Frozen DINO
  parameters still transmit gradients to the generated pixels without keeping
  all intermediate activations alive.

Images are expected in the KREA decoder range ``[-1, 1]``.  They retain their
native aspect ratio; only dimensions divisible by the DINO patch size are
accepted so every output logit maps to one complete image patch.
"""

from __future__ import annotations

import gc
import importlib
import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rand(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    return torch.rand(shape, device=device, dtype=torch.float32, generator=generator)


def _randint(
    low: int,
    high: int,
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    return torch.randint(low, high, shape, device=device, generator=generator)


class DiffAugment(nn.Module):
    """Differentiable color, translation, and cutout augmentation.

    This follows the lightweight DiffAugment policy commonly used for GANs.
    Randomness is independent per image.  Passing a device-local generator
    makes the policy deterministic without breaking image gradients.
    """

    def __init__(
        self,
        *,
        brightness: float = 0.5,
        saturation: float = 1.0,
        contrast: float = 0.5,
        translation_ratio: float = 0.125,
        cutout_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        values = {
            "brightness": brightness,
            "saturation": saturation,
            "contrast": contrast,
            "translation_ratio": translation_ratio,
            "cutout_ratio": cutout_ratio,
        }
        if any(value < 0 for value in values.values()):
            raise ValueError(f"DiffAugment strengths must be non-negative: {values}")
        if translation_ratio >= 1 or cutout_ratio >= 1:
            raise ValueError("translation_ratio and cutout_ratio must be less than 1")
        self.brightness = float(brightness)
        self.saturation = float(saturation)
        self.contrast = float(contrast)
        self.translation_ratio = float(translation_ratio)
        self.cutout_ratio = float(cutout_ratio)

    def _color(
        self, images: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        batch = images.shape[0]
        random_shape = (batch, 1, 1, 1)
        if self.brightness:
            delta = (
                _rand(random_shape, device=images.device, generator=generator) - 0.5
            ) * (2.0 * self.brightness)
            images = images + delta
        if self.saturation:
            channel_mean = images.mean(dim=1, keepdim=True)
            scale = 1.0 + (
                _rand(random_shape, device=images.device, generator=generator) * 2.0
                - 1.0
            ) * self.saturation
            images = (images - channel_mean) * scale + channel_mean
        if self.contrast:
            image_mean = images.mean(dim=(1, 2, 3), keepdim=True)
            scale = 1.0 + (
                _rand(random_shape, device=images.device, generator=generator) * 2.0
                - 1.0
            ) * self.contrast
            images = (images - image_mean) * scale + image_mean
        return images

    def _translation(
        self, images: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        batch, _, height, width = images.shape
        max_y = int(round(height * self.translation_ratio))
        max_x = int(round(width * self.translation_ratio))
        if max_y == 0 and max_x == 0:
            return images

        shift_y = _randint(
            -max_y,
            max_y + 1,
            (batch,),
            device=images.device,
            generator=generator,
        )
        shift_x = _randint(
            -max_x,
            max_x + 1,
            (batch,),
            device=images.device,
            generator=generator,
        )
        theta = torch.zeros(
            batch, 2, 3, device=images.device, dtype=torch.float32
        )
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = 2.0 * shift_x.float() / width
        theta[:, 1, 2] = 2.0 * shift_y.float() / height
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

    def _cutout(
        self, images: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        batch, _, height, width = images.shape
        cut_height = int(round(height * self.cutout_ratio))
        cut_width = int(round(width * self.cutout_ratio))
        if cut_height == 0 or cut_width == 0:
            return images

        center_y = _randint(
            0,
            height,
            (batch, 1, 1),
            device=images.device,
            generator=generator,
        )
        center_x = _randint(
            0,
            width,
            (batch, 1, 1),
            device=images.device,
            generator=generator,
        )
        rows = torch.arange(height, device=images.device).view(1, height, 1)
        cols = torch.arange(width, device=images.device).view(1, 1, width)
        inside_y = (rows >= center_y - cut_height // 2) & (
            rows < center_y + (cut_height + 1) // 2
        )
        inside_x = (cols >= center_x - cut_width // 2) & (
            cols < center_x + (cut_width + 1) // 2
        )
        keep = ~(inside_y & inside_x)
        return images * keep.unsqueeze(1).to(dtype=images.dtype)

    def forward(
        self,
        images: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "DiffAugment expects images with shape [batch, 3, height, width]"
            )
        # grid_sample does not support every low-precision CPU path.  FP32 is
        # inexpensive for three-channel images and preserves the pixel graph.
        images = images.float()
        images = self._color(images, generator)
        images = self._translation(images, generator)
        return self._cutout(images, generator)


def imagenet_normalize(images: torch.Tensor) -> torch.Tensor:
    """Normalize floating point ``[0, 1]`` RGB images for DINOv3."""

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("expected RGB images with shape [batch, 3, height, width]")
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def _patch_size(backbone: nn.Module) -> tuple[int, int]:
    value = getattr(backbone, "patch_size", None)
    if value is None and hasattr(backbone, "patch_embed"):
        value = getattr(backbone.patch_embed, "patch_size", None)
    if isinstance(value, int):
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise TypeError("DINO backbone must expose an integer or pair patch_size")


def _module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration as exc:
        raise ValueError("DINO backbone has no parameters") from exc


class DinoPatchDiscriminator(nn.Module):
    """Patchwise and optional global classifiers backed by a DINOv3 ViT."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        unfrozen_blocks: int = 1,
        augmentation: DiffAugment | None = None,
        use_bf16_autocast: bool = True,
    ) -> None:
        super().__init__()
        if not hasattr(backbone, "blocks") or not hasattr(
            backbone, "prepare_tokens_with_masks"
        ):
            raise TypeError("backbone does not expose the DINOv3 ViT token API")
        block_count = len(backbone.blocks)
        if not 0 <= unfrozen_blocks <= block_count:
            raise ValueError(
                f"unfrozen_blocks must be in [0, {block_count}], got "
                f"{unfrozen_blocks}"
            )
        if not hasattr(backbone, "norm"):
            raise TypeError("backbone does not expose its final norm")

        self.backbone = backbone
        self.unfrozen_blocks = int(unfrozen_blocks)
        self.frozen_block_count = block_count - self.unfrozen_blocks
        self.patch_height, self.patch_width = _patch_size(backbone)
        self.use_bf16_autocast = bool(use_bf16_autocast)
        self.augmentation = augmentation or DiffAugment()

        embed_dim = getattr(backbone, "embed_dim", None)
        if embed_dim is None:
            embed_dim = getattr(backbone, "num_features", None)
        if not isinstance(embed_dim, int):
            raise TypeError("DINO backbone must expose its integer embed_dim")

        # Keep frozen weights compact.  Trainable weights are restored to FP32
        # master copies and autocast to BF16 at operation boundaries on CUDA.
        self.backbone.requires_grad_(False)
        self.backbone.to(dtype=torch.bfloat16)
        rope_embed = getattr(self.backbone, "rope_embed", None)
        if rope_embed is not None:
            # The official ViT-H+ configuration intentionally computes RoPE in
            # FP32, and its `dtype` attribute is not changed by Module.to().
            rope_embed.to(dtype=torch.float32)
        for block in self.backbone.blocks[self.frozen_block_count :]:
            block.to(dtype=torch.float32)
            block.requires_grad_(True)
        self.backbone.norm.to(dtype=torch.float32)
        self.backbone.norm.requires_grad_(True)

        device = _module_device(backbone)

        def make_head() -> nn.Module:
            linear = nn.Linear(embed_dim, 1, device=device, dtype=torch.float32)
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
            nn.init.zeros_(linear.bias)
            return nn.utils.parametrizations.spectral_norm(linear)

        self.head = make_head()
        self.global_head = make_head()
        self.backbone.eval()

    def train(self, mode: bool = True) -> DinoPatchDiscriminator:
        super().train(mode)
        # DINO stochastic positional rescaling is a pretraining augmentation,
        # not appropriate for this fixed feature discriminator.
        self.backbone.eval()
        return self

    def backbone_trainable_parameters(self) -> Iterator[nn.Parameter]:
        for block in self.backbone.blocks[self.frozen_block_count :]:
            yield from block.parameters()
        yield from self.backbone.norm.parameters()

    def head_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.head.parameters()
        yield from self.global_head.parameters()

    def discriminator_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.backbone_trainable_parameters()
        yield from self.head_parameters()

    def set_discriminator_requires_grad(self, enabled: bool) -> None:
        """Toggle tail/norm/head gradients while keeping the prefix frozen."""

        for parameter in self.discriminator_parameters():
            parameter.requires_grad_(enabled)

    @contextmanager
    def frozen_for_generator(self) -> Iterator[None]:
        """Temporarily freeze trainable D parameters for a generator update."""

        parameters = list(self.discriminator_parameters())
        prior = [parameter.requires_grad for parameter in parameters]
        head_training = self.head.training
        global_head_training = self.global_head.training
        for parameter in parameters:
            parameter.requires_grad_(False)
        # Spectral normalization updates its power-iteration buffers in train
        # mode.  A G update must not mutate discriminator state.
        self.head.eval()
        self.global_head.eval()
        try:
            yield
        finally:
            for parameter, requires_grad in zip(parameters, prior):
                parameter.requires_grad_(requires_grad)
            self.head.train(head_training)
            self.global_head.train(global_head_training)

    def optimizer_param_groups(
        self,
        *,
        backbone_lr: float = 5e-6,
        head_lr: float = 2e-4,
        backbone_weight_decay: float = 0.0,
        head_weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Return separate AdamW groups for the DINO tail and both heads."""

        return [
            {
                "params": list(self.backbone_trainable_parameters()),
                "lr": backbone_lr,
                "weight_decay": backbone_weight_decay,
                "name": "dino_tail",
            },
            {
                "params": list(self.head_parameters()),
                "lr": head_lr,
                "weight_decay": head_weight_decay,
                "name": "patch_head",
            },
        ]

    def _autocast(self, images: torch.Tensor):
        enabled = self.use_bf16_autocast and images.device.type in {"cpu", "cuda"}
        return torch.autocast(
            device_type=images.device.type,
            dtype=torch.bfloat16,
            enabled=enabled,
        )

    def _validate_images(self, images: torch.Tensor) -> None:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("expected images with shape [batch, 3, height, width]")
        if images.shape[2] % self.patch_height or images.shape[3] % self.patch_width:
            raise ValueError(
                f"image dimensions {tuple(images.shape[2:])} must be divisible by "
                f"DINO patch size {(self.patch_height, self.patch_width)}"
            )
        if images.shape[2] == 0 or images.shape[3] == 0:
            raise ValueError("image dimensions must be non-zero")

    def _prepare_images(
        self,
        images: torch.Tensor,
        *,
        augment: bool,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        # KREA's VAE decoder emits [-1, 1].  Clamp before augmentation to avoid
        # presenting decoder overshoot as an easy real/fake discriminator cue.
        images = images.float().clamp(-1.0, 1.0).add(1.0).mul(0.5)
        if augment:
            images = self.augmentation(images, generator=generator)
        return imagenet_normalize(images)

    def _rope(self, height: int, width: int):
        rope_embed = getattr(self.backbone, "rope_embed", None)
        if rope_embed is None:
            return None
        return rope_embed(H=height, W=width)

    def _discriminator_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        # Even if all blocks are trainable, patch embedding and special tokens
        # stay frozen and need no activation graph for a discriminator update.
        with torch.no_grad():
            tokens, grid = self.backbone.prepare_tokens_with_masks(images)
            rope = self._rope(*grid)
            for block in self.backbone.blocks[: self.frozen_block_count]:
                tokens = block(tokens, rope)
        for block in self.backbone.blocks[self.frozen_block_count :]:
            tokens = block(tokens, rope)
        return tokens, grid

    def _generator_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        tokens, grid = self.backbone.prepare_tokens_with_masks(images)
        with torch.no_grad():
            rope = self._rope(*grid)
        for block in self.backbone.blocks:
            if torch.is_grad_enabled() and tokens.requires_grad:
                # Bind loop values now: checkpoint recomputes this closure in
                # backward, after the Python loop has advanced.
                def run_block(
                    value: torch.Tensor,
                    *,
                    active_block: nn.Module = block,
                    active_rope=rope,
                ) -> torch.Tensor:
                    return active_block(value, active_rope)

                tokens = checkpoint(
                    run_block,
                    tokens,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                tokens = block(tokens, rope)
        return tokens, grid

    def _patch_logits(
        self,
        normalized_tokens: torch.Tensor,
        grid: tuple[int, int],
    ) -> torch.Tensor:
        patch_start = int(getattr(self.backbone, "n_storage_tokens", 0)) + 1
        patch_tokens = normalized_tokens[:, patch_start:]
        batch, sequence, _ = patch_tokens.shape
        height, width = grid
        if sequence != height * width:
            raise RuntimeError(
                f"DINO returned {sequence} patch tokens for grid {(height, width)}"
            )
        logits = self.head(patch_tokens).squeeze(-1)
        return logits.reshape(batch, height, width)

    def _global_logits(self, normalized_tokens: torch.Tensor) -> torch.Tensor:
        # DINOv3 always places the CLS token first, before storage and patch
        # tokens.  Keep the singleton classifier dimension for a stable API.
        return self.global_head(normalized_tokens[:, 0])

    def forward(
        self,
        images: torch.Tensor,
        *,
        for_generator: bool = False,
        augment: bool = True,
        generator: torch.Generator | None = None,
        return_global: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return patch logits and, when requested, a CLS-token global logit.

        Use ``for_generator=False`` for D updates and ``for_generator=True``
        inside :meth:`frozen_for_generator` for G updates.  The default return
        value remains the patch tensor for compatibility.  With
        ``return_global=True``, return ``(patch_logits, global_logits)`` where
        the latter has shape ``[batch, 1]``.
        """

        self._validate_images(images)
        with self._autocast(images):
            prepared = self._prepare_images(
                images, augment=augment, generator=generator
            )
            if for_generator:
                tokens, grid = self._generator_features(prepared)
            else:
                tokens, grid = self._discriminator_features(prepared)
            normalized_tokens = self.backbone.norm(tokens)
            patch_logits = self._patch_logits(normalized_tokens, grid)
            if not return_global:
                return patch_logits
            return patch_logits, self._global_logits(normalized_tokens)


def _import_local_dinov3_builder(repo_path: Path):
    repo_path = repo_path.expanduser().resolve()
    package_path = repo_path / "dinov3"
    if not package_path.is_dir():
        raise FileNotFoundError(f"DINOv3 package not found at {package_path}")
    repo_string = str(repo_path)
    inserted = repo_string not in sys.path
    if inserted:
        sys.path.insert(0, repo_string)
    try:
        module = importlib.import_module("dinov3.hub.backbones")
    finally:
        if inserted:
            sys.path.remove(repo_string)
    module_file = Path(module.__file__).resolve()
    if not module_file.is_relative_to(package_path):
        raise ImportError(
            f"loaded DINOv3 from {module_file}, expected repository {repo_path}"
        )
    return module.dinov3_vith16plus


def load_dinov3_patch_discriminator(
    repo_path: str | Path,
    weights_path: str | Path,
    *,
    device: str | torch.device,
    unfrozen_blocks: int = 1,
    augmentation: DiffAugment | None = None,
    use_bf16_autocast: bool = True,
) -> DinoPatchDiscriminator:
    """Strictly load local ViT-H+/16 weights with minimal host RAM overhead.

    The model is constructed on ``meta`` and ``torch.load(..., mmap=True)``
    maps the checkpoint rather than eagerly copying its roughly 3.4 GB state.
    ``assign=True`` materializes the meta module directly from that mapping.
    """

    weights_path = Path(weights_path).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"DINOv3 weights not found at {weights_path}")
    builder = _import_local_dinov3_builder(Path(repo_path))
    with torch.device("meta"):
        backbone = builder(pretrained=False)
    state_dict = torch.load(
        weights_path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    if not isinstance(state_dict, dict):
        raise TypeError("DINOv3 checkpoint must contain a top-level state dict")
    # strict=True raises before any training can begin if architecture and
    # checkpoint disagree.  assign=True avoids allocating a second FP32 model.
    backbone.load_state_dict(state_dict, strict=True, assign=True)
    backbone.to(device=torch.device(device), dtype=torch.bfloat16)
    del state_dict
    gc.collect()
    return DinoPatchDiscriminator(
        backbone,
        unfrozen_blocks=unfrozen_blocks,
        augmentation=augmentation,
        use_bf16_autocast=use_bf16_autocast,
    )


def _per_image_mean(values: torch.Tensor) -> torch.Tensor:
    if values.ndim < 2 or values.shape[0] == 0:
        raise ValueError("patch logits must have shape [batch, ...patches]")
    return values.float().flatten(start_dim=1).mean(dim=1)


def _validate_global_weight(global_weight: float) -> float:
    try:
        weight = float(global_weight)
    except (TypeError, ValueError) as exc:
        raise TypeError("global_weight must be a finite non-negative number") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("global_weight must be a finite non-negative number")
    return weight


def _validate_global_logits(
    logits: torch.Tensor,
    *,
    batch_size: int,
    name: str,
) -> None:
    if logits.ndim != 2 or logits.shape != (batch_size, 1):
        raise ValueError(f"{name} must have shape [batch, 1]")


def _blend(
    patch_value: torch.Tensor,
    global_value: torch.Tensor,
    global_weight: float,
) -> torch.Tensor:
    # Avoid even a zero multiplication so w=0 preserves the legacy value and
    # autograd graph exactly, including when global logits are also supplied.
    if global_weight == 0:
        return patch_value
    return (patch_value + global_weight * global_value) / (1.0 + global_weight)


def _discriminator_branch_metrics(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> dict[str, torch.Tensor]:
    real = real_logits.float()
    fake = fake_logits.float()
    real_loss = _per_image_mean(F.relu(1.0 - real)).mean()
    fake_loss = _per_image_mean(F.relu(1.0 + fake)).mean()
    real_score = _per_image_mean(real).mean()
    fake_score = _per_image_mean(fake).mean()
    real_accuracy = _per_image_mean((real > 0).float()).mean()
    fake_accuracy = _per_image_mean((fake < 0).float()).mean()
    return {
        "loss": real_loss + fake_loss,
        "real_loss": real_loss,
        "fake_loss": fake_loss,
        "real_logit": real_score,
        "fake_logit": fake_score,
        "real_accuracy": real_accuracy,
        "fake_accuracy": fake_accuracy,
        "balanced_accuracy": (real_accuracy + fake_accuracy) * 0.5,
        "logit_gap": real_score - fake_score,
        "logit_midpoint": (real_score + fake_score) * 0.5,
        "real_margin": real_score - 1.0,
        "fake_margin": -fake_score - 1.0,
        "real_hinge_active": _per_image_mean((real < 1.0).float()).mean(),
        "fake_hinge_active": _per_image_mean((fake > -1.0).float()).mean(),
    }


def discriminator_hinge_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    *,
    real_global_logits: torch.Tensor | None = None,
    fake_global_logits: torch.Tensor | None = None,
    global_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Blend per-image-balanced patch and optional global hinge losses."""

    weight = _validate_global_weight(global_weight)
    has_real_global = real_global_logits is not None
    has_fake_global = fake_global_logits is not None
    if has_real_global != has_fake_global:
        raise ValueError("real_global_logits and fake_global_logits must be paired")
    if weight > 0 and not has_real_global:
        raise ValueError("global logits are required when global_weight is positive")

    patch = _discriminator_branch_metrics(real_logits, fake_logits)
    global_metrics: dict[str, torch.Tensor] | None = None
    if real_global_logits is not None and fake_global_logits is not None:
        _validate_global_logits(
            real_global_logits,
            batch_size=real_logits.shape[0],
            name="real_global_logits",
        )
        _validate_global_logits(
            fake_global_logits,
            batch_size=fake_logits.shape[0],
            name="fake_global_logits",
        )
        global_metrics = _discriminator_branch_metrics(
            real_global_logits, fake_global_logits
        )

    if global_metrics is None:
        combined = patch
    else:
        combined = {
            name: _blend(value, global_metrics[name], weight)
            for name, value in patch.items()
        }
    loss = combined["loss"]

    # Historical metrics remain patch-oriented except d_loss, which is the
    # actual optimized objective.  Explicit namespaces remove ambiguity.
    metrics = {"d_loss": loss.detach()}
    metrics.update(
        {f"d_{name}": value.detach() for name, value in patch.items() if name != "loss"}
    )
    metrics.update({f"d_patch_{name}": value.detach() for name, value in patch.items()})
    metrics.update(
        {f"d_combined_{name}": value.detach() for name, value in combined.items()}
    )
    if global_metrics is not None:
        metrics.update(
            {
                f"d_global_{name}": value.detach()
                for name, value in global_metrics.items()
            }
        )
    return loss, metrics


def generator_hinge_loss(
    fake_logits: torch.Tensor,
    *,
    global_logits: torch.Tensor | None = None,
    global_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Blend patch and optional CLS-token non-saturating generator losses."""

    weight = _validate_global_weight(global_weight)
    if weight > 0 and global_logits is None:
        raise ValueError("global_logits are required when global_weight is positive")

    patch_score = _per_image_mean(fake_logits).mean()
    patch_loss = -patch_score
    patch_fool_accuracy = _per_image_mean((fake_logits > 0).float()).mean()

    global_score: torch.Tensor | None = None
    global_loss: torch.Tensor | None = None
    global_fool_accuracy: torch.Tensor | None = None
    if global_logits is not None:
        _validate_global_logits(
            global_logits,
            batch_size=fake_logits.shape[0],
            name="global_logits",
        )
        global_score = _per_image_mean(global_logits).mean()
        global_loss = -global_score
        global_fool_accuracy = _per_image_mean((global_logits > 0).float()).mean()

    if global_loss is None:
        loss = patch_loss
        combined_score = patch_score
        combined_fool_accuracy = patch_fool_accuracy
    else:
        loss = _blend(patch_loss, global_loss, weight)
        combined_score = _blend(patch_score, global_score, weight)
        combined_fool_accuracy = _blend(
            patch_fool_accuracy, global_fool_accuracy, weight
        )
    metrics = {
        "g_adversarial_loss": loss.detach(),
        "g_fake_logit": patch_score.detach(),
        "g_fool_accuracy": patch_fool_accuracy.detach(),
        "g_patch_adversarial_loss": patch_loss.detach(),
        "g_patch_fake_logit": patch_score.detach(),
        "g_patch_fool_accuracy": patch_fool_accuracy.detach(),
        "g_combined_adversarial_loss": loss.detach(),
        "g_combined_fake_logit": combined_score.detach(),
        "g_combined_fool_accuracy": combined_fool_accuracy.detach(),
    }
    if global_loss is not None:
        metrics.update(
            {
                "g_global_adversarial_loss": global_loss.detach(),
                "g_global_fake_logit": global_score.detach(),
                "g_global_fool_accuracy": global_fool_accuracy.detach(),
            }
        )
    return loss, metrics
