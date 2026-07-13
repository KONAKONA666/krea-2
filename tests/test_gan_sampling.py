"""Correctness tests for randomized terminal-DRaFT-K GAN sampling."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import krea2.training.gan_sampling as gan_sampling
from krea2.training.gan_sampling import (
    gan_sample_images,
    inverse_krea_time_shift,
    krea_time_shift,
    variable_terminal_schedule,
)


class TinyAutoencoder(nn.Module):
    channels = 4
    compression = 2

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.grad_flags: list[bool] = []

    def decode(self, latents):
        self.grad_flags.append(torch.is_grad_enabled())
        pixels = latents[:, :3] * self.scale
        return F.interpolate(pixels, scale_factor=self.compression, mode="nearest")


class StaticFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.05))
        self.config = SimpleNamespace(patch=2)
        self.grad_flags: list[bool] = []

    def forward(self, *, img, context, t, pos, mask):
        del context, pos, mask
        self.grad_flags.append(torch.is_grad_enabled())
        return img * self.scale + t[:, None, None] * 0.01


class DDPish(nn.Module):
    """The relevant public surface of DistributedDataParallel."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class PerStepFlow(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.01)) for _ in range(steps)]
        )
        self.config = SimpleNamespace(patch=2)
        self.grad_flags: list[bool] = []

    def forward(self, *, img, context, t, pos, mask):
        del context, t, pos, mask
        index = len(self.grad_flags)
        self.grad_flags.append(torch.is_grad_enabled())
        return torch.ones_like(img) * self.weights[index]


class BranchFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.conditional = nn.Parameter(torch.tensor(0.02))
        self.unconditional = nn.Parameter(torch.tensor(-0.01))
        self.config = SimpleNamespace(patch=2)
        self.calls: list[tuple[str, bool]] = []

    def forward(self, *, img, context, t, pos, mask):
        del t, pos, mask
        branch = "conditional" if context[0, 0, 0].item() > 0.5 else "unconditional"
        self.calls.append((branch, torch.is_grad_enabled()))
        parameter = (
            self.conditional if branch == "conditional" else self.unconditional
        )
        return torch.ones_like(img) * parameter


def conditioning(batch, *, device="cpu"):
    text = torch.ones(batch, 3, 5, device=device)
    mask = torch.ones(batch, 3, dtype=torch.bool, device=device)
    negative = torch.zeros_like(text)
    return text, mask, negative, mask.clone()


def test_krea_shift_inverse_round_trip_and_endpoints():
    base = torch.tensor([0.0, 1e-4, 0.1, 0.5, 0.9, 1.0])
    shifted = krea_time_shift(base, mu=1.15, sigma=0.8)
    restored = inverse_krea_time_shift(shifted, mu=1.15, sigma=0.8)

    assert shifted[0].item() == 0.0
    assert shifted[-1].item() == 1.0
    torch.testing.assert_close(restored, base, atol=2e-6, rtol=2e-6)


def test_variable_schedule_has_per_sample_boundary_and_two_base_grids():
    tau = torch.tensor([0.1, 0.45, 0.9])
    schedule = variable_terminal_schedule(
        3,
        steps=7,
        draft_k=3,
        seq_len=96,
        device="cpu",
        tau=tau,
        mu=0.9,
        sigma=1.2,
    )

    assert schedule.timesteps.shape == (3, 8)
    assert schedule.deltas.shape == (3, 7)
    assert schedule.grad_start == 4
    assert torch.equal(schedule.timesteps[:, 0], torch.ones(3))
    assert torch.equal(schedule.timesteps[:, -1], torch.zeros(3))
    assert torch.equal(schedule.timesteps[:, schedule.grad_start], tau)
    assert torch.all(schedule.deltas < 0)
    assert not torch.equal(schedule.timesteps[0], schedule.timesteps[1])

    base_grid = inverse_krea_time_shift(
        schedule.timesteps, mu=schedule.mu, sigma=schedule.sigma
    )
    expected_prefix_step = (schedule.base_tau - 1.0) / schedule.grad_start
    prefix_steps = base_grid[:, 1 : schedule.grad_start + 1] - base_grid[
        :, : schedule.grad_start
    ]
    torch.testing.assert_close(
        prefix_steps,
        expected_prefix_step[:, None].expand_as(prefix_steps),
        atol=2e-6,
        rtol=2e-6,
    )
    expected_suffix_step = -schedule.base_tau / schedule.draft_k
    suffix_steps = base_grid[:, schedule.grad_start + 1 :] - base_grid[
        :, schedule.grad_start : -1
    ]
    torch.testing.assert_close(
        suffix_steps,
        expected_suffix_step[:, None].expand_as(suffix_steps),
        atol=2e-6,
        rtol=2e-6,
    )


def test_random_schedule_is_seeded_and_replayable():
    first = variable_terminal_schedule(
        8,
        9,
        3,
        seq_len=64,
        device="cpu",
        generator=torch.Generator().manual_seed(123),
    )
    second = variable_terminal_schedule(
        8,
        9,
        3,
        seq_len=64,
        device="cpu",
        generator=torch.Generator().manual_seed(123),
    )
    replay = variable_terminal_schedule(
        8,
        9,
        3,
        seq_len=64,
        device="cpu",
        timesteps=first.timesteps,
    )

    assert torch.equal(first.tau, second.tau)
    assert torch.equal(first.timesteps, second.timesteps)
    assert first.tau.unique().numel() > 1
    assert torch.equal(replay.timesteps, first.timesteps)
    torch.testing.assert_close(replay.base_tau, first.base_tau)


def test_tau_is_uniform_in_actual_not_inverse_shifted_time():
    schedule = variable_terminal_schedule(
        20_000,
        7,
        3,
        seq_len=64,
        device="cpu",
        generator=torch.Generator().manual_seed(321),
        mu=3.0,
    )

    assert abs(schedule.tau.mean().item() - 0.5) < 0.01
    # A large positive KREA shift makes the corresponding base-time boundary
    # substantially smaller; drawing base time uniformly would fail this check.
    assert schedule.base_tau.mean().item() < 0.2


def test_terminal_k_has_exact_parameter_gradient_isolation():
    steps, draft_k, batch = 5, 2, 2
    model = PerStepFlow(steps)
    ae = TinyAutoencoder()
    text, mask, _, _ = conditioning(batch)
    tau = torch.tensor([0.35, 0.8])
    noise = torch.zeros(batch, ae.channels, 4, 6)

    sample = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        latent_height=4,
        latent_width=6,
        steps=steps,
        draft_k=draft_k,
        guidance=0,
        noise=noise,
        tau=tau,
        dtype=torch.float32,
        checkpoint_vae=False,
    )
    sample.pixels.sum().backward()

    assert model.grad_flags == [False, False, False, True, True]
    assert all(parameter.grad is None for parameter in model.weights[: steps - draft_k])
    per_sample_pixel_count = 3 * (4 * ae.compression) * (6 * ae.compression)
    for index in range(steps - draft_k, steps):
        expected = sample.schedule.deltas[:, index].sum() * per_sample_pixel_count
        assert model.weights[index].grad is not None
        torch.testing.assert_close(model.weights[index].grad, expected)


def test_cfg_only_conditional_branch_receives_gradients():
    model = BranchFlow()
    ae = TinyAutoencoder()
    text, mask, negative, negative_mask = conditioning(1)

    sample = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        negative_text_embeddings=negative,
        negative_text_masks=negative_mask,
        latent_height=4,
        latent_width=4,
        steps=4,
        draft_k=2,
        guidance=3.0,
        noise=torch.zeros(1, ae.channels, 4, 4),
        tau=0.6,
        dtype=torch.float32,
        checkpoint_vae=False,
    )
    sample.pixels.sum().backward()

    assert model.calls == [
        ("conditional", False),
        ("unconditional", False),
        ("conditional", False),
        ("unconditional", False),
        ("conditional", True),
        ("unconditional", False),
        ("conditional", True),
        ("unconditional", False),
    ]
    assert model.conditional.grad is not None
    assert model.conditional.grad.abs() > 0
    assert model.unconditional.grad is None


def test_discriminator_mode_and_ddp_replay_at_arbitrary_resolution():
    inner = StaticFlow()
    model = DDPish(inner)
    ae = TinyAutoencoder()
    text, mask, negative, negative_mask = conditioning(2)

    discriminator_fake = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        negative_text_embeddings=negative,
        negative_text_masks=negative_mask,
        latent_height=6,
        latent_width=10,
        steps=5,
        draft_k=2,
        guidance=2.0,
        seed=77,
        dtype=torch.float32,
        differentiable=False,
    )
    discriminator_flags = list(inner.grad_flags)
    generator_fake = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        negative_text_embeddings=negative,
        negative_text_masks=negative_mask,
        steps=5,
        draft_k=2,
        guidance=2.0,
        noise=discriminator_fake.noise,
        timesteps=discriminator_fake.schedule.timesteps,
        dtype=torch.float32,
        differentiable=True,
        checkpoint_vae=False,
    )

    assert discriminator_fake.pixels.shape == (2, 3, 12, 20)
    assert discriminator_fake.pixels.amin() >= -1
    assert discriminator_fake.pixels.amax() <= 1
    assert not discriminator_fake.pixels.requires_grad
    assert all(flag is False for flag in discriminator_flags)
    assert ae.grad_flags[0] is False
    assert generator_fake.pixels.requires_grad
    assert torch.equal(generator_fake.noise, discriminator_fake.noise)
    assert torch.equal(
        generator_fake.schedule.timesteps,
        discriminator_fake.schedule.timesteps,
    )
    torch.testing.assert_close(generator_fake.pixels, discriminator_fake.pixels)


def test_generator_uses_checkpointed_vae_decode(monkeypatch):
    calls = []
    real_checkpoint = gan_sampling.checkpoint

    def recording_checkpoint(function, *args, **kwargs):
        calls.append(True)
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(gan_sampling, "checkpoint", recording_checkpoint)
    model = StaticFlow()
    ae = TinyAutoencoder()
    text, mask, _, _ = conditioning(1)
    sample = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        latent_height=4,
        latent_width=4,
        steps=4,
        draft_k=2,
        guidance=0,
        seed=5,
        tau=0.5,
        dtype=torch.float32,
        checkpoint_vae=True,
    )
    sample.pixels.mean().backward()

    assert calls == [True]
    assert model.scale.grad is not None
    assert ae.scale.grad is not None


def test_schedule_rejects_degenerate_or_nonmonotone_inputs():
    with pytest.raises(ValueError, match="draft_k"):
        variable_terminal_schedule(1, 3, 3, seq_len=4, device="cpu")
    with pytest.raises(ValueError, match="strictly between"):
        variable_terminal_schedule(
            1, 3, 1, seq_len=4, device="cpu", tau=torch.tensor([0.0])
        )
    with pytest.raises(ValueError, match="strictly decreasing"):
        variable_terminal_schedule(
            1,
            3,
            1,
            seq_len=4,
            device="cpu",
            timesteps=torch.tensor([[1.0, 0.8, 0.8, 0.0]]),
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_d_and_g_replay_and_backward():
    device = torch.device("cuda")
    model = DDPish(StaticFlow().to(device))
    ae = TinyAutoencoder().to(device)
    text, mask, negative, negative_mask = conditioning(2, device=device)
    discriminator_fake = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        negative_text_embeddings=negative,
        negative_text_masks=negative_mask,
        latent_height=4,
        latent_width=6,
        steps=4,
        draft_k=2,
        guidance=2.0,
        seed=19,
        dtype=torch.bfloat16,
        differentiable=False,
    )
    generator_fake = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        negative_text_embeddings=negative,
        negative_text_masks=negative_mask,
        steps=4,
        draft_k=2,
        guidance=2.0,
        noise=discriminator_fake.noise,
        timesteps=discriminator_fake.schedule.timesteps,
        dtype=torch.bfloat16,
        differentiable=True,
        checkpoint_vae=True,
    )
    torch.testing.assert_close(generator_fake.pixels, discriminator_fake.pixels)
    assert torch.all(generator_fake.schedule.deltas < 0)
    generator_fake.pixels.float().mean().backward()
    assert model.module.scale.grad is not None
    assert torch.isfinite(model.module.scale.grad)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_exact_terminal_k_gradient_isolation():
    device = torch.device("cuda")
    steps, draft_k = 4, 2
    model = PerStepFlow(steps).to(device)
    ae = TinyAutoencoder().to(device)
    text, mask, _, _ = conditioning(1, device=device)
    sample = gan_sample_images(
        model,
        ae,
        text_embeddings=text,
        text_masks=mask,
        steps=steps,
        draft_k=draft_k,
        guidance=0,
        noise=torch.zeros(1, ae.channels, 4, 4, device=device),
        tau=0.4,
        dtype=torch.float32,
        checkpoint_vae=True,
    )
    sample.pixels.sum().backward()

    assert model.grad_flags == [False, False, True, True]
    assert model.weights[0].grad is None
    assert model.weights[1].grad is None
    assert model.weights[2].grad is not None
    assert model.weights[3].grad is not None
