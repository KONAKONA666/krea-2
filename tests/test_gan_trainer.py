"""Focused tests for GAN trainer orchestration helpers."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click import ClickException
from click.testing import CliRunner
from safetensors.torch import save_file
from torch import nn

from krea2.training.discriminator_pretrainer import save_discriminator_checkpoint
from krea2.training.gan_state import trainable_state_tensors
from krea2.training.gan_trainer import (
    DISCRIMINATOR_CHECKPOINT_FORMAT,
    DISCRIMINATOR_CHECKPOINT_VERSION,
    LoraL2SP,
    _rng_from_wire,
    _rng_to_wire,
    _standard_schedule,
    _synchronize_discriminator_head_buffers,
    _validate_args,
    ensure_empty_conditioning,
    fixed_validation_indices,
    load_discriminator_initialization,
    main,
    move_adam_moments,
    rotate_checkpoints,
)


class TinyInitDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen_prefix = nn.Linear(4, 4)
        self.tail = nn.Linear(4, 4)
        self.head = nn.utils.parametrizations.spectral_norm(nn.Linear(4, 1))
        self.global_head = nn.utils.parametrizations.spectral_norm(nn.Linear(4, 1))
        self.frozen_prefix.requires_grad_(False)


def _write_discriminator_init(path, discriminator, *, metadata=None, drop=None):
    tensors = {
        name: tensor.clone().contiguous()
        for name, tensor in trainable_state_tensors(discriminator).items()
        if name != drop
    }
    save_file(tensors, path, metadata=metadata)
    return tensors


def test_l2sp_is_normalized_per_tensor_against_starting_adapter():
    first = nn.Parameter(torch.tensor([0.1234567, -0.9876543], dtype=torch.float32))
    second = nn.Parameter(torch.tensor([0.2345678, -0.8765432], dtype=torch.float32))
    regularizer = LoraL2SP([first, second])
    initial_loss = regularizer()
    initial_loss.backward()
    assert initial_loss.item() == 0.0
    assert torch.equal(first.grad, torch.zeros_like(first))
    assert torch.equal(second.grad, torch.zeros_like(second))
    first.grad = second.grad = None
    first_start = first.detach().clone()
    second_start = second.detach().clone()
    with torch.no_grad():
        first.add_(1.0)
        second.add_(2.0)

    expected_first = torch.tensor(1.0) / first_start.square().mean()
    expected_second = torch.tensor(4.0) / second_start.square().mean()
    torch.testing.assert_close(regularizer(), (expected_first + expected_second) * 0.5)


def test_checkpoint_rotation_deletes_oldest_complete_bundles(tmp_path):
    for step in range(1, 13):
        for prefix, suffix in (
            ("lora_step", ".safetensors"),
            ("discriminator_step", ".safetensors"),
            ("training_state_step", ".pt"),
        ):
            (tmp_path / f"{prefix}_{step:06d}{suffix}").write_bytes(b"state")

    removed = rotate_checkpoints(tmp_path, keep=10)

    assert removed == [1, 2]
    for step in (1, 2):
        assert not list(tmp_path.glob(f"*_step_{step:06d}.*"))
    for step in range(3, 13):
        assert len(list(tmp_path.glob(f"*_step_{step:06d}.*"))) == 3


def test_validation_indices_are_fixed_unique_and_seeded():
    first = fixed_validation_indices(100, 6, 123)
    second = fixed_validation_indices(100, 6, 123)
    different = fixed_validation_indices(100, 6, 124)
    assert first == second
    assert first != different
    assert len(first) == len(set(first)) == 6


def test_validation_size_accepts_three_images_per_gpu():
    arguments = {
        "steps": 20,
        "draft_k": 3,
        "batch_size": 1,
        "generator_every": 5,
        "global_loss_weight": 1.0,
        "validation_size": 18,
        "validation_every": 100,
        "save_every": 200,
        "keep_checkpoints": 10,
        "train_steps": 100,
        "epochs": None,
    }
    _validate_args(**arguments)
    arguments["validation_size"] = 17
    with pytest.raises(ClickException, match="positive multiple of 6"):
        _validate_args(**arguments)


def test_deployment_validation_schedule_uses_twenty_steps():
    schedule = _standard_schedule(
        latent_height=64,
        latent_width=64,
        compression=8,
        patch=2,
        steps=20,
        y1=0.5,
        y2=1.15,
        mu=None,
        device=torch.device("cpu"),
    )
    assert schedule.shape == (1, 21)
    assert schedule[0, 0].item() == 1.0
    assert schedule[0, -1].item() == 0.0
    assert torch.all(schedule[:, 1:] < schedule[:, :-1])


def test_existing_empty_conditioning_is_loaded_without_encoder(tmp_path):
    path = tmp_path / "empty.safetensors"
    expected_text = torch.randn(1, 4, 2, 3, dtype=torch.bfloat16)
    expected_mask = torch.ones(1, 4, dtype=torch.bool)
    save_file(
        {"text_embeddings": expected_text, "text_masks": expected_mask}, str(path)
    )
    distributed = SimpleNamespace(is_main=True, barrier=lambda: None)

    text, mask = ensure_empty_conditioning(
        path, distributed=distributed, quantization_type="rowwise"
    )

    torch.testing.assert_close(text, expected_text)
    assert torch.equal(mask, expected_mask)


def test_cli_documents_twenty_step_defaults():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "--steps INTEGER" in result.output
    assert "--discriminator-init FILE" in result.output
    assert "--global-loss-weight FLOAT" in result.output
    assert "[default: 20]" in result.output
    assert Path("scripts/train_gan.py").is_file()


def test_pretrained_discriminator_init_strictly_restores_trainable_subset(tmp_path):
    torch.manual_seed(123)
    source = TinyInitDiscriminator()
    with torch.no_grad():
        for index, parameter in enumerate(
            (parameter for parameter in source.parameters() if parameter.requires_grad)
        ):
            parameter.fill_(index + 0.25)
    path = tmp_path / "discriminator.safetensors"
    expected = _write_discriminator_init(
        path,
        source,
        metadata={
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": DISCRIMINATOR_CHECKPOINT_VERSION,
            "unfrozen_dino_blocks": "1",
            "source": "unit-test",
        },
    )

    torch.manual_seed(999)
    target = TinyInitDiscriminator()
    frozen_before = {
        name: tensor.clone()
        for name, tensor in target.frozen_prefix.state_dict().items()
    }
    metadata = load_discriminator_initialization(target, path, unfrozen_dino_blocks=1)

    assert metadata["source"] == "unit-test"
    restored = trainable_state_tensors(target)
    assert restored.keys() == expected.keys()
    for name, tensor in restored.items():
        torch.testing.assert_close(tensor, expected[name], atol=0, rtol=0)
    for name, tensor in target.frozen_prefix.state_dict().items():
        torch.testing.assert_close(tensor, frozen_before[name], atol=0, rtol=0)


def test_v2_pretrainer_checkpoint_roundtrips_through_online_loader(tmp_path):
    source = TinyInitDiscriminator()
    path = tmp_path / "pretrained-v2.safetensors"
    save_discriminator_checkpoint(
        path,
        source,
        metadata={
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": DISCRIMINATOR_CHECKPOINT_VERSION,
            "unfrozen_dino_blocks": "1",
            "global_loss_weight": "1.0",
        },
    )

    target = TinyInitDiscriminator()
    metadata = load_discriminator_initialization(
        target, path, unfrozen_dino_blocks=1
    )

    assert metadata["format_version"] == "2"
    assert metadata["global_loss_weight"] == "1.0"
    source_state = trainable_state_tensors(source)
    target_state = trainable_state_tensors(target)
    assert source_state.keys() == target_state.keys()
    for name, tensor in source_state.items():
        torch.testing.assert_close(tensor, target_state[name], atol=0, rtol=0)


def test_pretrained_discriminator_init_rejects_incomplete_state(tmp_path):
    discriminator = TinyInitDiscriminator()
    missing = next(iter(trainable_state_tensors(discriminator)))
    path = tmp_path / "incomplete.safetensors"
    _write_discriminator_init(path, discriminator, drop=missing)

    with pytest.raises(RuntimeError, match="state mismatch"):
        load_discriminator_initialization(
            TinyInitDiscriminator(), path, unfrozen_dino_blocks=1
        )


def test_legacy_patch_only_init_bootstraps_cls_head(tmp_path):
    source = TinyInitDiscriminator()
    tensors = {
        name: tensor.clone().contiguous()
        for name, tensor in trainable_state_tensors(source).items()
        if not name.startswith("global_head.")
    }
    path = tmp_path / "legacy-patch-only.safetensors"
    save_file(
        tensors,
        path,
        metadata={
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": "1",
            "unfrozen_dino_blocks": "1",
        },
    )

    target = TinyInitDiscriminator()
    metadata = load_discriminator_initialization(
        target, path, unfrozen_dino_blocks=1
    )

    assert metadata["global_head_initialization"] == "copied_from_patch_head"
    restored = trainable_state_tensors(target)
    for global_name in (name for name in restored if name.startswith("global_head.")):
        patch_name = f"head.{global_name.removeprefix('global_head.')}"
        torch.testing.assert_close(restored[global_name], restored[patch_name])


def test_pretrained_discriminator_init_rejects_wrong_tail_depth(tmp_path):
    path = tmp_path / "wrong-depth.safetensors"
    _write_discriminator_init(
        path,
        TinyInitDiscriminator(),
        metadata={
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": DISCRIMINATOR_CHECKPOINT_VERSION,
            "unfrozen_dino_blocks": "2",
        },
    )

    with pytest.raises(RuntimeError, match="DINO tail mismatch"):
        load_discriminator_initialization(
            TinyInitDiscriminator(), path, unfrozen_dino_blocks=1
        )


def test_discriminator_head_buffers_are_broadcast_from_rank_zero(monkeypatch):
    discriminator = TinyInitDiscriminator()
    buffers = list(discriminator.head.buffers()) + list(
        discriminator.global_head.buffers()
    )
    calls = []

    def fake_broadcast(tensor, *, src):
        calls.append((tensor, src))

    monkeypatch.setattr("krea2.training.gan_trainer.dist.broadcast", fake_broadcast)
    distributed = SimpleNamespace(enabled=True)
    _synchronize_discriminator_head_buffers(discriminator, distributed)

    assert [tensor for tensor, _ in calls] == buffers
    assert all(src == 0 for _, src in calls)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_adam_moments_can_reside_on_cpu_between_generator_updates():
    parameter = nn.Parameter(torch.ones(8, device="cuda"))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    move_adam_moments(optimizer, "cpu")
    state = optimizer.state[parameter]
    assert state["exp_avg"].device.type == "cpu"
    assert state["exp_avg_sq"].device.type == "cpu"

    move_adam_moments(optimizer, parameter.device)
    assert state["exp_avg"].device.type == "cuda"
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()


def test_rng_wire_format_contains_no_tensors_and_roundtrips():
    original = {
        "torch": torch.arange(8, dtype=torch.uint8),
        "cuda": None,
        "nested": (torch.tensor([1, 2], dtype=torch.int64), ["value"]),
    }
    wire = _rng_to_wire(original)

    def contains_tensor(value):
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, dict):
            return any(contains_tensor(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(contains_tensor(item) for item in value)
        return False

    assert not contains_tensor(wire)
    restored = _rng_from_wire(wire)
    assert torch.equal(restored["torch"], original["torch"])
    assert torch.equal(restored["nested"][0], original["nested"][0])
    assert restored["nested"][1] == ["value"]
