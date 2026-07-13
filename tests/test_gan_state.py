import random
from pathlib import Path

import pytest
import torch
from torch import nn

from krea2.quantization.int8 import (
    LinearLoraINT8,
    lora_parameters,
    lora_state_tensors,
)
from krea2.training import gan_state


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = LinearLoraINT8(
            128,
            128,
            rank=32,
            bias=False,
            device="cpu",
            quantization_type="rowwise",
        )


class TinyDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen_prefix = nn.Linear(4, 4)
        self.tail = nn.Linear(4, 4)
        self.head = nn.utils.parametrizations.spectral_norm(nn.Linear(4, 1))
        self.frozen_prefix.requires_grad_(False)


class ShardLikeSampler:
    def __init__(self, *, rank=0):
        self.rank = rank
        self.epoch = 2
        self.start_index = 7

    def state_dict(self):
        return {
            "epoch": self.epoch,
            "start_index": self.start_index,
            "rank": self.rank,
        }

    def set_epoch(self, epoch, *, start_index=0):
        self.epoch = epoch
        self.start_index = start_index


def _step(optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    for parameter in parameters:
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()


def _make_training_objects():
    generator = TinyGenerator()
    discriminator = TinyDiscriminator()
    generator_parameters = list(lora_parameters(generator))
    discriminator_parameters = [
        parameter
        for parameter in discriminator.parameters()
        if parameter.requires_grad
    ]
    generator_optimizer = torch.optim.AdamW(generator_parameters, lr=1e-4)
    discriminator_optimizer = torch.optim.AdamW(
        discriminator_parameters, lr=2e-4
    )
    _step(generator_optimizer, generator_parameters)
    _step(discriminator_optimizer, discriminator_parameters)
    generator_scheduler = torch.optim.lr_scheduler.StepLR(
        generator_optimizer, step_size=1, gamma=0.5
    )
    discriminator_scheduler = torch.optim.lr_scheduler.StepLR(
        discriminator_optimizer, step_size=1, gamma=0.5
    )
    _step(generator_optimizer, generator_parameters)
    _step(discriminator_optimizer, discriminator_parameters)
    generator_scheduler.step()
    discriminator_scheduler.step()
    return (
        generator,
        discriminator,
        generator_optimizer,
        discriminator_optimizer,
        generator_scheduler,
        discriminator_scheduler,
    )


def test_gan_state_roundtrip_restores_exact_mutable_state(tmp_path):
    torch.manual_seed(123)
    random.seed(456)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(789)
    (
        generator,
        discriminator,
        generator_optimizer,
        discriminator_optimizer,
        generator_scheduler,
        discriminator_scheduler,
    ) = _make_training_objects()
    sampler = ShardLikeSampler(rank=0)
    generator_saved = {
        name: value.clone() for name, value in lora_state_tensors(generator).items()
    }
    discriminator_saved = {
        name: value.clone()
        for name, value in gan_state.trainable_state_tensors(discriminator).items()
    }
    rng = gan_state.capture_rng_state("cpu")

    path = tmp_path / "state.pt"
    result = gan_state.write_gan_training_state(
        path,
        generator=generator,
        discriminator=discriminator,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        generator_scheduler=generator_scheduler,
        discriminator_scheduler=discriminator_scheduler,
        sampler=sampler,
        global_step=19,
        generator_step=3,
        discriminator_step=19,
        compatibility={"steps": 28, "draft_k": 3},
        initial_lora_digest="initial-adapter-digest",
        rank_rng_states=[rng],
        wandb_run_id="wandb-run-1",
    )
    assert result == path
    assert path.is_file()
    assert not Path(str(path) + ".tmp").exists()

    state = gan_state.load_gan_training_state(path)
    assert not any(name.startswith("frozen_prefix.") for name in state["discriminator"])
    gan_state.validate_gan_training_state(
        state,
        {"steps": 28, "draft_k": 3},
        initial_lora_digest="initial-adapter-digest",
        world_size=1,
    )

    with torch.no_grad():
        for parameter in lora_parameters(generator):
            parameter.fill_(9)
        for parameter in discriminator.parameters():
            parameter.fill_(8)
    frozen_after_mutation = {
        name: value.clone()
        for name, value in discriminator.frozen_prefix.state_dict().items()
    }
    generator_scheduler.last_epoch = 999
    discriminator_scheduler.last_epoch = 999
    sampler.epoch = 0
    sampler.start_index = 0
    torch.manual_seed(1)
    random.seed(1)
    if np is not None:
        np.random.seed(1)

    metadata = gan_state.restore_gan_training_state(
        state,
        generator=generator,
        discriminator=discriminator,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        generator_scheduler=generator_scheduler,
        discriminator_scheduler=discriminator_scheduler,
        sampler=sampler,
        expected_compatibility={"steps": 28, "draft_k": 3},
        expected_initial_lora_digest="initial-adapter-digest",
        world_size=1,
        rank=0,
        device="cpu",
    )
    assert metadata == {
        "global_step": 19,
        "generator_step": 3,
        "discriminator_step": 19,
        "wandb_run_id": "wandb-run-1",
    }
    for name, value in lora_state_tensors(generator).items():
        torch.testing.assert_close(value, generator_saved[name], atol=0, rtol=0)
    restored_discriminator = gan_state.trainable_state_tensors(discriminator)
    for name, value in restored_discriminator.items():
        torch.testing.assert_close(value, discriminator_saved[name], atol=0, rtol=0)
    for name, value in discriminator.frozen_prefix.state_dict().items():
        torch.testing.assert_close(value, frozen_after_mutation[name], atol=0, rtol=0)
    assert generator_scheduler.last_epoch == 1
    assert discriminator_scheduler.last_epoch == 1
    assert (sampler.epoch, sampler.start_index, sampler.rank) == (2, 7, 0)

    gan_state.restore_rng_state(rng, device="cpu")
    expected_torch = torch.rand(4)
    expected_python = random.random()
    expected_numpy = None if np is None else np.random.rand(4)
    torch.manual_seed(99)
    random.seed(99)
    if np is not None:
        np.random.seed(99)
    gan_state.restore_rng_state(rng, device="cpu")
    torch.testing.assert_close(torch.rand(4), expected_torch, atol=0, rtol=0)
    assert random.random() == expected_python
    if np is not None:
        assert np.array_equal(np.random.rand(4), expected_numpy)


def test_distributed_shard_sampler_restore_keeps_current_rank():
    saved = ShardLikeSampler(rank=0).state_dict()
    resumed = ShardLikeSampler(rank=4)
    resumed.epoch = 0
    resumed.start_index = 0
    gan_state._restore_sampler(resumed, saved)
    assert resumed.rank == 4
    assert resumed.epoch == 2
    assert resumed.start_index == 7


def test_validation_rejects_incompatible_state(tmp_path):
    objects = _make_training_objects()
    path = tmp_path / "state.pt"
    gan_state.write_gan_training_state(
        path,
        generator=objects[0],
        discriminator=objects[1],
        generator_optimizer=objects[2],
        discriminator_optimizer=objects[3],
        sampler=ShardLikeSampler(),
        global_step=1,
        generator_step=1,
        discriminator_step=1,
        compatibility={"steps": 28},
        initial_lora_digest="digest-a",
        rank_rng_states=[gan_state.capture_rng_state("cpu")],
    )
    state = gan_state.load_gan_training_state(path)
    with pytest.raises(ValueError, match="steps"):
        gan_state.validate_gan_training_state(state, {"steps": 30})
    with pytest.raises(ValueError, match="digest"):
        gan_state.validate_gan_training_state(
            state, {"steps": 28}, initial_lora_digest="digest-b"
        )
    with pytest.raises(ValueError, match="world size"):
        gan_state.validate_gan_training_state(
            state, {"steps": 28}, world_size=6
        )
    state["format_version"] = 999
    with pytest.raises(ValueError, match="unsupported"):
        gan_state.validate_gan_training_state(state, {})


def test_atomic_write_removes_temporary_file_on_failure(tmp_path, monkeypatch):
    objects = _make_training_objects()
    path = tmp_path / "state.pt"

    def fail_save(state, destination):
        del state
        Path(destination).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(RuntimeError, match="disk full"):
        gan_state.write_gan_training_state(
            path,
            generator=objects[0],
            discriminator=objects[1],
            generator_optimizer=objects[2],
            discriminator_optimizer=objects[3],
            sampler=ShardLikeSampler(),
            global_step=1,
            generator_step=0,
            discriminator_step=1,
            compatibility={},
            initial_lora_digest="digest",
            rank_rng_states=[gan_state.capture_rng_state("cpu")],
        )
    assert not path.exists()
    assert not Path(str(path) + ".tmp").exists()
