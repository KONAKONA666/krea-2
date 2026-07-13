"""Variable-schedule, terminal-DRaFT-K sampling for adversarial training.

KREA's flow model integrates from ``t=1`` (noise) to ``t=0`` (data) on a
resolution-shifted time grid.  For GAN training we randomize the time at which
the differentiable terminal segment starts.  The boundary is sampled uniformly
in *shifted* (model) time, inverted into the base grid, and the two sides of the
grid are built independently before applying the KREA shift again.

The sampler deliberately accepts and returns both the initial noise and the
complete timestep tensor.  A discriminator update can therefore generate a
fake without gradients and a subsequent generator update can reproduce exactly
the same trajectory with gradients through only its final ``draft_k`` steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from krea2.inference.sampling import prepare


@dataclass(frozen=True)
class ScheduleDiagnostics:
    """The randomized time grid and values useful for logging/replay.

    All tensor fields are detached. ``timesteps`` and ``deltas`` have shapes
    ``[batch, steps + 1]`` and ``[batch, steps]`` respectively. ``tau`` is the
    actual shifted boundary timestep; ``base_tau`` is its inverse-shifted value.
    """

    timesteps: torch.Tensor
    deltas: torch.Tensor
    tau: torch.Tensor
    base_tau: torch.Tensor
    mu: float
    sigma: float
    grad_start: int
    draft_k: int

    @property
    def steps(self) -> int:
        return self.timesteps.shape[1] - 1


@dataclass(frozen=True)
class GANSample:
    """A generated image batch plus deterministic trajectory replay inputs."""

    pixels: torch.Tensor
    noise: torch.Tensor
    schedule: ScheduleDiagnostics


def krea_time_shift(
    base_t: torch.Tensor, *, mu: float, sigma: float = 1.0
) -> torch.Tensor:
    """Apply KREA's logistic time shift while preserving exact endpoints."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    base_t = torch.as_tensor(base_t)
    if not base_t.is_floating_point():
        base_t = base_t.float()
    if torch.any((base_t < 0) | (base_t > 1)):
        raise ValueError("base timesteps must lie in [0, 1]")
    shifted = torch.sigmoid(float(mu) + float(sigma) * torch.logit(base_t))
    # sigmoid(logit(endpoint)) is exact today, but setting these explicitly also
    # protects the public endpoint contract from lower-precision implementations.
    return torch.where(
        base_t == 0,
        torch.zeros_like(shifted),
        torch.where(base_t == 1, torch.ones_like(shifted), shifted),
    )


def inverse_krea_time_shift(
    shifted_t: torch.Tensor, *, mu: float, sigma: float = 1.0
) -> torch.Tensor:
    """Invert :func:`krea_time_shift`."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    shifted_t = torch.as_tensor(shifted_t)
    if not shifted_t.is_floating_point():
        shifted_t = shifted_t.float()
    if torch.any((shifted_t < 0) | (shifted_t > 1)):
        raise ValueError("shifted timesteps must lie in [0, 1]")
    base = torch.sigmoid((torch.logit(shifted_t) - float(mu)) / float(sigma))
    return torch.where(
        shifted_t == 0,
        torch.zeros_like(base),
        torch.where(shifted_t == 1, torch.ones_like(base), base),
    )


def resolution_schedule_mu(
    seq_len: int,
    *,
    minres: int = 256,
    maxres: int = 1280,
    y1: float = 0.5,
    y2: float = 1.15,
    mu: float | None = None,
    compression: int = 8,
    patch: int = 2,
) -> float:
    """Resolve the standard KREA time-shift parameter for a token grid."""
    if mu is not None:
        return float(mu)
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if minres <= 0 or maxres <= minres:
        raise ValueError("expected 0 < minres < maxres")
    if compression <= 0 or patch <= 0:
        raise ValueError("compression and patch must be positive")
    x1 = (minres // (compression * patch)) ** 2
    x2 = (maxres // (compression * patch)) ** 2
    if x1 == x2:
        raise ValueError("resolution endpoints collapse to the same token count")
    slope = (float(y2) - float(y1)) / (x2 - x1)
    return slope * int(seq_len) + (float(y1) - slope * x1)


def variable_terminal_schedule(
    batch_size: int,
    steps: int,
    draft_k: int,
    *,
    seq_len: int,
    device: torch.device | str,
    tau: torch.Tensor | float | None = None,
    timesteps: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    minres: int = 256,
    maxres: int = 1280,
    y1: float = 0.5,
    y2: float = 1.15,
    mu: float | None = None,
    sigma: float = 1.0,
    compression: int = 8,
    patch: int = 2,
) -> ScheduleDiagnostics:
    """Build a per-sample randomized terminal-DRaFT-K time grid.

    ``tau`` is uniform in actual model time when omitted.  There are
    ``steps - draft_k`` intervals from 1 to ``tau`` and exactly ``draft_k``
    intervals from ``tau`` to 0.  Supplying ``timesteps`` replays a previously
    returned schedule and is mutually exclusive with ``tau``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if steps <= 1:
        raise ValueError(f"steps must be greater than one, got {steps}")
    if not 0 < draft_k < steps:
        raise ValueError(
            f"draft_k must satisfy 0 < draft_k < steps, got {draft_k} and {steps}"
        )
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    device = torch.device(device)
    grad_start = steps - draft_k
    resolved_mu = resolution_schedule_mu(
        seq_len,
        minres=minres,
        maxres=maxres,
        y1=y1,
        y2=y2,
        mu=mu,
        compression=compression,
        patch=patch,
    )

    if timesteps is not None:
        if tau is not None:
            raise ValueError("timesteps and tau are mutually exclusive")
        times = torch.as_tensor(timesteps, device=device, dtype=torch.float32)
        if times.ndim == 1:
            times = times.unsqueeze(0)
        if times.shape == (1, steps + 1) and batch_size != 1:
            times = times.expand(batch_size, -1)
        if times.shape != (batch_size, steps + 1):
            raise ValueError(
                "timesteps must have shape "
                f"[{batch_size}, {steps + 1}], got {list(times.shape)}"
            )
        if not torch.isfinite(times).all():
            raise ValueError("timesteps must be finite")
        if torch.any((times < 0) | (times > 1)):
            raise ValueError("timesteps must lie in [0, 1]")
        if not torch.equal(times[:, 0], torch.ones_like(times[:, 0])):
            raise ValueError("timesteps must start exactly at 1")
        if not torch.equal(times[:, -1], torch.zeros_like(times[:, -1])):
            raise ValueError("timesteps must end exactly at 0")
        if torch.any(times[:, 1:] >= times[:, :-1]):
            raise ValueError("timesteps must be strictly decreasing")
        actual_tau = times[:, grad_start]
        base_tau = inverse_krea_time_shift(
            actual_tau, mu=resolved_mu, sigma=sigma
        )
    else:
        if tau is None:
            # Avoid degenerate zero-width segments without materially changing a
            # continuous Uniform(0, 1) draw.
            # This is the same negligible endpoint trim used by the existing
            # stochastic training schedule.  A single float32 epsilon is not
            # enough here: splitting a boundary that close to one into many
            # prefix intervals can round adjacent grid values together.
            eps = max(
                1e-5,
                8.0 * steps * torch.finfo(torch.float32).eps,
            )
            actual_tau = torch.rand(
                batch_size,
                device=device,
                dtype=torch.float32,
                generator=generator,
            ).clamp_(eps, 1.0 - eps)
        else:
            actual_tau = torch.as_tensor(tau, device=device, dtype=torch.float32)
            if actual_tau.ndim == 0:
                actual_tau = actual_tau.expand(batch_size)
            elif actual_tau.shape == (1,) and batch_size != 1:
                actual_tau = actual_tau.expand(batch_size)
            if actual_tau.shape != (batch_size,):
                raise ValueError(
                    f"tau must be scalar or shape [{batch_size}], "
                    f"got {list(actual_tau.shape)}"
                )
            if not torch.isfinite(actual_tau).all():
                raise ValueError("tau must be finite")
            if torch.any((actual_tau <= 0) | (actual_tau >= 1)):
                raise ValueError("tau must lie strictly between 0 and 1")

        base_tau = inverse_krea_time_shift(
            actual_tau, mu=resolved_mu, sigma=sigma
        )
        prefix_fraction = torch.linspace(
            0,
            1,
            grad_start + 1,
            device=device,
            dtype=torch.float32,
        )
        prefix = 1.0 + (base_tau[:, None] - 1.0) * prefix_fraction[None, :]
        suffix_fraction = torch.arange(
            1,
            draft_k + 1,
            device=device,
            dtype=torch.float32,
        ) / float(draft_k)
        suffix = base_tau[:, None] * (1.0 - suffix_fraction[None, :])
        base_times = torch.cat((prefix, suffix), dim=1)
        times = krea_time_shift(base_times, mu=resolved_mu, sigma=sigma)
        # Make the replay/logging values exact at the three semantic anchors.
        times[:, 0] = 1.0
        times[:, grad_start] = actual_tau
        times[:, -1] = 0.0
        if torch.any(times[:, 1:] >= times[:, :-1]):
            raise ValueError(
                "tau is too close to an endpoint for a strictly decreasing "
                "float32 schedule"
            )

    times = times.detach()
    actual_tau = actual_tau.detach()
    base_tau = base_tau.detach()
    return ScheduleDiagnostics(
        timesteps=times,
        deltas=(times[:, 1:] - times[:, :-1]).detach(),
        tau=actual_tau,
        base_tau=base_tau,
        mu=resolved_mu,
        sigma=float(sigma),
        grad_start=grad_start,
        draft_k=draft_k,
    )


def _model_config(model: nn.Module):
    """Read static model configuration through DDP-like wrappers."""
    module = model
    seen: set[int] = set()
    while not hasattr(module, "config") and hasattr(module, "module"):
        if id(module) in seen:
            break
        seen.add(id(module))
        module = module.module
    if not hasattr(module, "config"):
        raise AttributeError("model (or model.module) must expose config.patch")
    return module.config


def _module_device(model: nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def _cfg_velocity(
    model: nn.Module,
    img: torch.Tensor,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    negative_text: torch.Tensor | None,
    negative_mask: torch.Tensor | None,
    t: torch.Tensor,
    pos: torch.Tensor,
    negative_pos: torch.Tensor | None,
    guidance: float,
) -> torch.Tensor:
    """CFG with a differentiable conditional and detached unconditional call."""
    conditional = model(img=img, context=text, t=t, pos=pos, mask=text_mask)
    if guidance <= 0:
        return conditional
    if negative_text is None or negative_mask is None or negative_pos is None:
        raise ValueError("negative conditioning is required when guidance is positive")
    with torch.no_grad():
        unconditional = model(
            img=img,
            context=negative_text,
            t=t,
            pos=negative_pos,
            mask=negative_mask,
        )
    return conditional + float(guidance) * (conditional - unconditional.detach())


def _unpatchify(
    tokens: torch.Tensor, *, latent_height: int, latent_width: int, patch: int
) -> torch.Tensor:
    return rearrange(
        tokens,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=latent_height // patch,
        w=latent_width // patch,
        ph=patch,
        pw=patch,
    )


def _decode(
    ae: nn.Module,
    latents: torch.Tensor,
    *,
    differentiable: bool,
    checkpoint_vae: bool,
) -> torch.Tensor:
    def run(z: torch.Tensor) -> torch.Tensor:
        return ae.decode(z)

    if differentiable and checkpoint_vae:
        return checkpoint(run, latents, use_reentrant=False, preserve_rng_state=False)
    return run(latents)


def gan_sample_images(
    model: nn.Module,
    ae: nn.Module,
    *,
    text_embeddings: torch.Tensor,
    text_masks: torch.Tensor,
    negative_text_embeddings: torch.Tensor | None = None,
    negative_text_masks: torch.Tensor | None = None,
    latent_height: int | None = None,
    latent_width: int | None = None,
    steps: int = 28,
    draft_k: int = 3,
    guidance: float = 4.5,
    noise: torch.Tensor | None = None,
    tau: torch.Tensor | float | None = None,
    timesteps: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    minres: int = 256,
    maxres: int = 1280,
    y1: float = 0.5,
    y2: float = 1.15,
    mu: float | None = None,
    sigma: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
    differentiable: bool = True,
    checkpoint_vae: bool = True,
) -> GANSample:
    """Generate pure-noise fakes for discriminator or generator training.

    Set ``differentiable=False`` for a fully no-grad discriminator fake.  For a
    subsequent generator update, pass that result's ``noise`` and
    ``schedule.timesteps`` back with ``differentiable=True``.  The prefix is
    always evaluated under ``no_grad`` and detached at the randomized boundary;
    only the final ``draft_k`` model calls and VAE decode remain differentiable.
    """
    if text_embeddings.ndim < 2:
        raise ValueError("text_embeddings must have a batch and sequence dimension")
    batch_size = text_embeddings.shape[0]
    if text_masks.shape[0] != batch_size:
        raise ValueError("text_embeddings and text_masks batch sizes differ")
    if guidance > 0:
        if negative_text_embeddings is None or negative_text_masks is None:
            raise ValueError(
                "negative text embeddings and masks are required for positive CFG"
            )
        if (
            negative_text_embeddings.shape[0] != batch_size
            or negative_text_masks.shape[0] != batch_size
        ):
            raise ValueError("negative conditioning batch size differs")
    if generator is not None and seed is not None:
        raise ValueError("pass either generator or seed, not both")

    fallback_device = text_embeddings.device
    device = _module_device(model, fallback_device)
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    patch = int(_model_config(model).patch)
    compression = int(ae.compression)
    channels = int(ae.channels)

    if noise is None:
        if latent_height is None or latent_width is None:
            raise ValueError(
                "latent_height and latent_width are required when noise is omitted"
            )
        if latent_height <= 0 or latent_width <= 0:
            raise ValueError("latent dimensions must be positive")
        noise = torch.randn(
            batch_size,
            channels,
            latent_height,
            latent_width,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    else:
        if noise.ndim != 4:
            raise ValueError("noise must have shape [batch, channels, height, width]")
        if noise.shape[:2] != (batch_size, channels):
            raise ValueError(
                f"noise must start with [{batch_size}, {channels}], "
                f"got {list(noise.shape[:2])}"
            )
        inferred_height, inferred_width = noise.shape[-2:]
        if latent_height is not None and latent_height != inferred_height:
            raise ValueError("latent_height does not match supplied noise")
        if latent_width is not None and latent_width != inferred_width:
            raise ValueError("latent_width does not match supplied noise")
        latent_height, latent_width = inferred_height, inferred_width
        noise = noise.detach().to(device=device, dtype=dtype, non_blocking=True)
    assert latent_height is not None and latent_width is not None
    if latent_height % patch or latent_width % patch:
        raise ValueError(
            f"latent dimensions must be divisible by model patch size {patch}"
        )

    text = text_embeddings.to(device=device, dtype=dtype, non_blocking=True)
    text_mask = text_masks.to(device=device, dtype=torch.bool, non_blocking=True)
    image_tokens, pos, model_mask = prepare(
        noise, text.shape[1], patch, text_mask
    )
    negative_text = negative_pos = negative_model_mask = None
    if guidance > 0:
        assert negative_text_embeddings is not None
        assert negative_text_masks is not None
        negative_text = negative_text_embeddings.to(
            device=device, dtype=dtype, non_blocking=True
        )
        negative_mask = negative_text_masks.to(
            device=device, dtype=torch.bool, non_blocking=True
        )
        _, negative_pos, negative_model_mask = prepare(
            noise, negative_text.shape[1], patch, negative_mask
        )

    schedule = variable_terminal_schedule(
        batch_size,
        steps,
        draft_k,
        seq_len=image_tokens.shape[1],
        device=device,
        tau=tau,
        timesteps=timesteps,
        generator=generator,
        minres=minres,
        maxres=maxres,
        y1=y1,
        y2=y2,
        mu=mu,
        sigma=sigma,
        compression=compression,
        patch=patch,
    )

    image = image_tokens
    if differentiable:
        # Prefix computation must not leave a graph.  Detaching once more at the
        # semantic boundary makes the truncated-BPTT contract explicit.
        with torch.no_grad():
            for index in range(schedule.grad_start):
                t = schedule.timesteps[:, index].to(dtype=image.dtype)
                velocity = _cfg_velocity(
                    model,
                    image,
                    text,
                    model_mask,
                    negative_text,
                    negative_model_mask,
                    t,
                    pos,
                    negative_pos,
                    guidance,
                )
                delta = schedule.deltas[:, index].to(dtype=image.dtype)
                image = image + delta[:, None, None] * velocity
        image = image.detach()
        for index in range(schedule.grad_start, steps):
            t = schedule.timesteps[:, index].to(dtype=image.dtype)
            velocity = _cfg_velocity(
                model,
                image,
                text,
                model_mask,
                negative_text,
                negative_model_mask,
                t,
                pos,
                negative_pos,
                guidance,
            )
            delta = schedule.deltas[:, index].to(dtype=image.dtype)
            image = image + delta[:, None, None] * velocity
        latents = _unpatchify(
            image,
            latent_height=latent_height,
            latent_width=latent_width,
            patch=patch,
        )
        pixels = _decode(
            ae,
            latents,
            differentiable=True,
            checkpoint_vae=checkpoint_vae,
        ).clamp(-1, 1)
    else:
        with torch.no_grad():
            for index in range(steps):
                t = schedule.timesteps[:, index].to(dtype=image.dtype)
                velocity = _cfg_velocity(
                    model,
                    image,
                    text,
                    model_mask,
                    negative_text,
                    negative_model_mask,
                    t,
                    pos,
                    negative_pos,
                    guidance,
                )
                delta = schedule.deltas[:, index].to(dtype=image.dtype)
                image = image + delta[:, None, None] * velocity
            latents = _unpatchify(
                image,
                latent_height=latent_height,
                latent_width=latent_width,
                patch=patch,
            )
            pixels = _decode(
                ae,
                latents,
                differentiable=False,
                checkpoint_vae=False,
            ).clamp(-1, 1)

    return GANSample(
        pixels=pixels,
        noise=noise.detach(),
        schedule=schedule,
    )


__all__ = [
    "GANSample",
    "ScheduleDiagnostics",
    "gan_sample_images",
    "inverse_krea_time_shift",
    "krea_time_shift",
    "resolution_schedule_mu",
    "variable_terminal_schedule",
]
