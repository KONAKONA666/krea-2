"""Correctness tests for the DINOv3 PatchGAN subsystem."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from krea2.training import gan_discriminator as gan_d
from krea2.training.gan_discriminator import (
    DiffAugment,
    DinoPatchDiscriminator,
    discriminator_hinge_loss,
    generator_hinge_loss,
    imagenet_normalize,
    load_dinov3_patch_discriminator,
)


class TinyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, rope=None) -> torch.Tensor:
        del rope
        return tokens + torch.tanh(self.proj(self.norm(tokens)))


class TinyDino(nn.Module):
    patch_size = 4
    embed_dim = 8
    num_features = 8
    n_storage_tokens = 1
    rope_embed = None

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 8) * 0.01)
        self.storage_tokens = nn.Parameter(torch.randn(1, 1, 8) * 0.01)
        self.mask_token = nn.Parameter(torch.zeros(1, 8))
        self.blocks = nn.ModuleList([TinyBlock(8), TinyBlock(8)])
        self.norm = nn.LayerNorm(8)

    def prepare_tokens_with_masks(self, images, masks=None):
        del masks
        patches = self.patch_embed(images)
        batch, _, height, width = patches.shape
        patches = patches.flatten(2).transpose(1, 2)
        tokens = torch.cat(
            (
                self.cls_token.expand(batch, -1, -1),
                self.storage_tokens.expand(batch, -1, -1),
                patches,
            ),
            dim=1,
        )
        return tokens, (height, width)


def tiny_discriminator(*, device: str = "cpu") -> DinoPatchDiscriminator:
    return DinoPatchDiscriminator(TinyDino().to(device), unfrozen_blocks=1)


def test_imagenet_normalize_matches_reference_values():
    images = torch.tensor([0.0, 0.5, 1.0]).view(1, 3, 1, 1)
    normalized = imagenet_normalize(images)
    mean = torch.tensor(gan_d.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(gan_d.IMAGENET_STD).view(1, 3, 1, 1)
    torch.testing.assert_close(normalized, (images - mean) / std)


def test_diffaugment_is_deterministic_and_differentiable():
    augment = DiffAugment()
    images = torch.linspace(0.1, 0.9, 2 * 3 * 12 * 16).reshape(2, 3, 12, 16)
    images.requires_grad_()
    first = augment(images, generator=torch.Generator().manual_seed(123))
    second = augment(images, generator=torch.Generator().manual_seed(123))

    torch.testing.assert_close(first, second)
    first.square().mean().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()
    assert images.grad.abs().sum() > 0


def test_patch_grid_preserves_native_aspect_ratio():
    discriminator = tiny_discriminator()
    portrait = torch.zeros(2, 3, 8, 12)
    landscape = torch.zeros(2, 3, 12, 8)

    assert discriminator(portrait, augment=False).shape == (2, 2, 3)
    assert discriminator(landscape, augment=False).shape == (2, 3, 2)
    patch_logits, global_logits = discriminator(
        portrait, augment=False, return_global=True
    )
    assert patch_logits.shape == (2, 2, 3)
    assert global_logits.shape == (2, 1)
    with pytest.raises(ValueError, match="must be divisible"):
        discriminator(torch.zeros(1, 3, 9, 12), augment=False)


def test_dtype_freezing_eval_mode_and_optimizer_groups():
    discriminator = tiny_discriminator()
    prefix = discriminator.backbone.blocks[0]
    tail = discriminator.backbone.blocks[1]

    assert {parameter.dtype for parameter in prefix.parameters()} == {
        torch.bfloat16
    }
    assert not any(parameter.requires_grad for parameter in prefix.parameters())
    assert {parameter.dtype for parameter in tail.parameters()} == {torch.float32}
    assert all(parameter.requires_grad for parameter in tail.parameters())
    assert all(
        parameter.dtype == torch.float32
        for parameter in discriminator.backbone.norm.parameters()
    )
    assert all(
        parameter.dtype == torch.float32
        for parameter in discriminator.head.parameters()
    )
    assert all(
        parameter.dtype == torch.float32
        for parameter in discriminator.global_head.parameters()
    )
    assert hasattr(discriminator.head, "parametrizations")
    assert hasattr(discriminator.head.parametrizations, "weight")
    assert hasattr(discriminator.global_head, "parametrizations")
    assert hasattr(discriminator.global_head.parametrizations, "weight")

    discriminator.train()
    assert discriminator.training
    assert discriminator.head.training
    assert discriminator.global_head.training
    assert not discriminator.backbone.training

    groups = discriminator.optimizer_param_groups()
    assert [group["name"] for group in groups] == ["dino_tail", "patch_head"]
    assert [group["lr"] for group in groups] == [5e-6, 2e-4]
    assert [group["weight_decay"] for group in groups] == [0.0, 0.01]
    assert {id(parameter) for group in groups for parameter in group["params"]} == {
        id(parameter) for parameter in discriminator.discriminator_parameters()
    }


def test_discriminator_path_detaches_pixels_but_trains_tail_and_head():
    discriminator = tiny_discriminator()
    images = torch.zeros(1, 3, 8, 12, requires_grad=True)
    logits = discriminator(images, augment=False)
    logits.float().mean().backward()

    assert images.grad is None
    assert all(
        parameter.grad is None
        for parameter in discriminator.backbone.blocks[0].parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in discriminator.backbone.blocks[1].parameters()
    )
    assert any(
        parameter.grad is not None for parameter in discriminator.head.parameters()
    )


def test_global_path_uses_cls_and_only_trains_global_head():
    discriminator = tiny_discriminator()
    images = torch.zeros(2, 3, 8, 12, requires_grad=True)
    patch_logits, global_logits = discriminator(
        images, augment=False, return_global=True
    )

    assert patch_logits.shape == (2, 2, 3)
    assert global_logits.shape == (2, 1)
    global_logits.float().mean().backward()

    assert images.grad is None
    assert all(parameter.grad is None for parameter in discriminator.head.parameters())
    assert any(
        parameter.grad is not None
        for parameter in discriminator.global_head.parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in discriminator.backbone.blocks[1].parameters()
    )


def test_generator_path_checkpoints_backbone_and_only_trains_pixels():
    discriminator = tiny_discriminator()
    images = torch.zeros(1, 3, 8, 12, requires_grad=True)
    parameters = list(discriminator.discriminator_parameters())

    with discriminator.frozen_for_generator():
        assert not any(parameter.requires_grad for parameter in parameters)
        assert not discriminator.head.training
        assert not discriminator.global_head.training
        logits, global_logits = discriminator(
            images,
            for_generator=True,
            augment=False,
            return_global=True,
        )
        generator_hinge_loss(logits, global_logits=global_logits, global_weight=1.0)[
            0
        ].backward()

    assert images.grad is not None
    assert torch.isfinite(images.grad).all()
    assert images.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in parameters)
    assert all(parameter.requires_grad for parameter in parameters)
    assert discriminator.head.training
    assert discriminator.global_head.training


def test_hinge_losses_and_metrics_are_patch_balanced_and_detached():
    real = torch.stack((torch.full((2, 3), 2.0), torch.zeros(2, 3)))
    fake = torch.stack((torch.full((2, 3), -2.0), torch.zeros(2, 3)))
    real.requires_grad_()
    fake.requires_grad_()

    d_loss, d_metrics = discriminator_hinge_loss(real, fake)
    torch.testing.assert_close(d_loss, torch.tensor(1.0))
    torch.testing.assert_close(d_metrics["d_real_loss"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_fake_loss"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_real_accuracy"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_fake_accuracy"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_balanced_accuracy"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_logit_gap"], torch.tensor(2.0))
    torch.testing.assert_close(d_metrics["d_logit_midpoint"], torch.tensor(0.0))
    assert all(not value.requires_grad for value in d_metrics.values())

    g_loss, g_metrics = generator_hinge_loss(fake)
    torch.testing.assert_close(g_loss, torch.tensor(1.0))
    torch.testing.assert_close(g_metrics["g_fake_logit"], torch.tensor(-1.0))
    assert all(not value.requires_grad for value in g_metrics.values())

    (d_loss + g_loss).backward()
    assert real.grad is not None
    assert fake.grad is not None


def test_hinge_losses_blend_patch_and_global_metrics():
    real = torch.stack((torch.full((2, 3), 2.0), torch.zeros(2, 3)))
    fake = torch.stack((torch.full((2, 3), -2.0), torch.zeros(2, 3)))
    real_global = torch.full((2, 1), 2.0)
    fake_global = torch.full((2, 1), -2.0)

    d_loss, d_metrics = discriminator_hinge_loss(
        real,
        fake,
        real_global_logits=real_global,
        fake_global_logits=fake_global,
        global_weight=1.0,
    )
    torch.testing.assert_close(d_loss, torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_loss"], torch.tensor(0.5))
    # Historical branch metrics remain patch-oriented.
    torch.testing.assert_close(d_metrics["d_real_loss"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_balanced_accuracy"], torch.tensor(0.5))
    torch.testing.assert_close(d_metrics["d_patch_loss"], torch.tensor(1.0))
    torch.testing.assert_close(d_metrics["d_global_loss"], torch.tensor(0.0))
    torch.testing.assert_close(d_metrics["d_combined_loss"], torch.tensor(0.5))
    torch.testing.assert_close(
        d_metrics["d_global_balanced_accuracy"], torch.tensor(1.0)
    )
    torch.testing.assert_close(
        d_metrics["d_combined_balanced_accuracy"], torch.tensor(0.75)
    )

    g_loss, g_metrics = generator_hinge_loss(
        fake,
        global_logits=torch.full((2, 1), 2.0),
        global_weight=1.0,
    )
    torch.testing.assert_close(g_loss, torch.tensor(-0.5))
    torch.testing.assert_close(g_metrics["g_adversarial_loss"], torch.tensor(-0.5))
    torch.testing.assert_close(g_metrics["g_fake_logit"], torch.tensor(-1.0))
    torch.testing.assert_close(g_metrics["g_patch_adversarial_loss"], torch.tensor(1.0))
    torch.testing.assert_close(
        g_metrics["g_global_adversarial_loss"], torch.tensor(-2.0)
    )
    torch.testing.assert_close(
        g_metrics["g_combined_adversarial_loss"], torch.tensor(-0.5)
    )
    assert all(not value.requires_grad for value in d_metrics.values())
    assert all(not value.requires_grad for value in g_metrics.values())


def test_zero_global_weight_exactly_preserves_legacy_losses():
    real = torch.randn(2, 2, 3, requires_grad=True)
    fake = torch.randn(2, 2, 3, requires_grad=True)
    real_global = torch.randn(2, 1, requires_grad=True)
    fake_global = torch.randn(2, 1, requires_grad=True)

    legacy_d_loss, legacy_d_metrics = discriminator_hinge_loss(real, fake)
    blended_d_loss, blended_d_metrics = discriminator_hinge_loss(
        real,
        fake,
        real_global_logits=real_global,
        fake_global_logits=fake_global,
        global_weight=0.0,
    )
    assert torch.equal(legacy_d_loss, blended_d_loss)
    for name in (
        "d_loss",
        "d_real_loss",
        "d_fake_loss",
        "d_balanced_accuracy",
        "d_logit_gap",
    ):
        assert torch.equal(legacy_d_metrics[name], blended_d_metrics[name])

    legacy_g_loss, legacy_g_metrics = generator_hinge_loss(fake)
    blended_g_loss, blended_g_metrics = generator_hinge_loss(
        fake,
        global_logits=fake_global,
        global_weight=0.0,
    )
    assert torch.equal(legacy_g_loss, blended_g_loss)
    for name in ("g_adversarial_loss", "g_fake_logit", "g_fool_accuracy"):
        assert torch.equal(legacy_g_metrics[name], blended_g_metrics[name])

    (blended_d_loss + blended_g_loss).backward()
    assert real_global.grad is None
    assert fake_global.grad is None


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_hinge_losses_reject_invalid_global_weight(weight):
    patch = torch.zeros(1, 2, 2)
    with pytest.raises(ValueError, match="global_weight"):
        discriminator_hinge_loss(patch, patch, global_weight=weight)
    with pytest.raises(ValueError, match="global_weight"):
        generator_hinge_loss(patch, global_weight=weight)


def test_hinge_losses_reject_missing_or_malformed_global_logits():
    patch = torch.zeros(2, 2, 2)
    global_logits = torch.zeros(2, 1)

    with pytest.raises(ValueError, match="must be paired"):
        discriminator_hinge_loss(
            patch,
            patch,
            real_global_logits=global_logits,
        )
    with pytest.raises(ValueError, match="required"):
        discriminator_hinge_loss(patch, patch, global_weight=0.5)
    with pytest.raises(ValueError, match=r"shape \[batch, 1\]"):
        discriminator_hinge_loss(
            patch,
            patch,
            real_global_logits=torch.zeros(2),
            fake_global_logits=global_logits,
        )
    with pytest.raises(ValueError, match="required"):
        generator_hinge_loss(patch, global_weight=0.5)
    with pytest.raises(ValueError, match=r"shape \[batch, 1\]"):
        generator_hinge_loss(patch, global_logits=torch.zeros(2))


def test_meta_mmap_factory_strictly_loads_checkpoint(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "tiny_dino.pth"
    torch.save(TinyDino().state_dict(), checkpoint_path)
    monkeypatch.setattr(
        gan_d,
        "_import_local_dinov3_builder",
        lambda path: lambda pretrained: TinyDino(),
    )

    observed = {}
    original_load = torch.load

    def spying_load(*args, **kwargs):
        observed.update(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spying_load)
    discriminator = load_dinov3_patch_discriminator(
        tmp_path,
        checkpoint_path,
        device="cpu",
    )

    assert observed["mmap"] is True
    assert observed["weights_only"] is True
    assert observed["map_location"] == "cpu"
    assert discriminator(torch.zeros(1, 3, 8, 12), augment=False).shape == (1, 2, 3)


def test_meta_mmap_factory_rejects_non_strict_checkpoint(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "incomplete.pth"
    state = TinyDino().state_dict()
    state.pop("norm.bias")
    torch.save(state, checkpoint_path)
    monkeypatch.setattr(
        gan_d,
        "_import_local_dinov3_builder",
        lambda path: lambda pretrained: TinyDino(),
    )

    with pytest.raises(RuntimeError, match="Missing key"):
        load_dinov3_patch_discriminator(
            tmp_path,
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_bf16_autocast_generator_image_gradient():
    discriminator = tiny_discriminator(device="cuda")
    images = torch.zeros(1, 3, 16, 16, device="cuda", requires_grad=True)
    with discriminator.frozen_for_generator():
        logits = discriminator(images, for_generator=True, augment=False)
        assert logits.dtype == torch.bfloat16
        logits.float().mean().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or os.environ.get("RUN_FULL_DINOV3_TEST") != "1",
    reason="requires CUDA and RUN_FULL_DINOV3_TEST=1",
)
def test_local_vith16plus_strict_load_and_all_native_patch_grids():
    discriminator = load_dinov3_patch_discriminator(
        Path.home() / "dinov3",
        Path.home() / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
        device="cuda",
    )
    expected = {
        (512, 512): (32, 32),
        (768, 512): (48, 32),
        (512, 768): (32, 48),
        (432, 768): (27, 48),
    }
    with torch.no_grad():
        for (height, width), grid in expected.items():
            images = torch.zeros(1, 3, height, width, device="cuda")
            patch_logits, global_logits = discriminator(
                images, augment=False, return_global=True
            )
            assert patch_logits.shape[1:] == grid
            assert global_logits.shape == (1, 1)
