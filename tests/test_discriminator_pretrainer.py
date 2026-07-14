"""Tests for cached-pair DINOv3 discriminator pretraining helpers."""

from __future__ import annotations

import json

import click
import pytest
import torch
from click.testing import CliRunner
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from krea2.training.discriminator_pretrainer import (
    DISCRIMINATOR_CHECKPOINT_FORMAT,
    PairedImageDataset,
    _synchronize_head_buffers,
    _validate_args,
    load_pair_manifest,
    rotate_numbered_checkpoints,
    save_discriminator_checkpoint,
    validation_target_reached,
)
from krea2.training.discriminator_pretrainer import (
    main as pretrain_main,
)
from krea2.training.gan_state import load_trainable_state_tensors


def _write_pair_cache(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "fake").mkdir()
    entries = []
    for pair_id, split in enumerate(("train", "train", "validation")):
        real_path = tmp_path / "real" / f"{pair_id:06d}.png"
        fake_path = tmp_path / "fake" / f"{pair_id:06d}.png"
        Image.new("RGB", (32, 16), (255, pair_id, 0)).save(real_path)
        Image.new("RGB", (32, 16), (0, pair_id, 255)).save(fake_path)
        entries.append(
            {
                "pair_id": pair_id,
                "split": split,
                "dataset_index": pair_id + 100,
                "prompt": f"prompt {pair_id}",
                "real_path": str(real_path.relative_to(tmp_path)),
                "fake_path": str(fake_path.relative_to(tmp_path)),
                "width": 32,
                "height": 16,
            }
        )
    manifest = {
        "format": "krea2-dino-pair-cache",
        "version": 1,
        "count": 3,
        "train_count": 2,
        "validation_count": 1,
        "entries": entries,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return path, entries


def test_pair_manifest_and_dataset_load_decoder_range_images(tmp_path):
    manifest, _ = _write_pair_cache(tmp_path)
    source, records = load_pair_manifest(manifest)

    assert source == manifest
    assert [record.split for record in records] == [
        "train",
        "train",
        "validation",
    ]
    item = PairedImageDataset(records)[0]
    assert item["real"].shape == (3, 16, 32)
    assert item["fake"].shape == (3, 16, 32)
    torch.testing.assert_close(item["real"][:, 0, 0], torch.tensor([1.0, -1.0, -1.0]))
    torch.testing.assert_close(item["fake"][:, 0, 0], torch.tensor([-1.0, -1.0, 1.0]))


def test_jsonl_manifest_fallback_and_strict_validation(tmp_path):
    manifest, entries = _write_pair_cache(tmp_path)
    manifest.unlink()
    source, records = load_pair_manifest(tmp_path)
    assert source.name == "manifest.jsonl"
    assert len(records) == 3

    entries[1]["pair_id"] = entries[0]["pair_id"]
    source.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate pair_id"):
        load_pair_manifest(source)


class TinyCheckpointDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(2, 2)
        self.trainable = nn.Linear(2, 1)
        self.register_buffer("unowned", torch.tensor(5.0))
        self.trainable.register_buffer("running", torch.tensor(3.0))
        self.frozen.requires_grad_(False)


def test_checkpoint_is_atomic_metadata_rich_and_strictly_reloadable(tmp_path):
    model = TinyCheckpointDiscriminator()
    path = tmp_path / "discriminator.safetensors"
    save_discriminator_checkpoint(
        path,
        model,
        metadata={
            "format": DISCRIMINATOR_CHECKPOINT_FORMAT,
            "format_version": "1",
            "unfrozen_dino_blocks": "1",
        },
    )

    tensors = load_file(path)
    assert set(tensors) == {
        "trainable.bias",
        "trainable.weight",
        "trainable.running",
    }
    with safe_open(path, framework="pt", device="cpu") as handle:
        assert handle.metadata()["format"] == DISCRIMINATOR_CHECKPOINT_FORMAT
    restored = TinyCheckpointDiscriminator()
    restored.trainable.weight.data.zero_()
    load_trainable_state_tensors(restored, tensors)
    torch.testing.assert_close(restored.trainable.weight, model.trainable.weight)
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (
            {
                "d_balanced_accuracy": 0.72,
                "d_real_accuracy": 0.69,
                "d_fake_accuracy": 0.75,
                "d_logit_gap": 0.3,
            },
            True,
        ),
        (
            {
                "d_balanced_accuracy": 0.72,
                "d_real_accuracy": 0.49,
                "d_fake_accuracy": 0.95,
                "d_logit_gap": 0.3,
            },
            False,
        ),
        (
            {
                "d_balanced_accuracy": 0.72,
                "d_real_accuracy": 0.70,
                "d_fake_accuracy": 0.74,
                "d_logit_gap": -0.1,
            },
            False,
        ),
    ],
)
def test_validation_target_rejects_class_collapse(metrics, expected):
    assert (
        validation_target_reached(
            metrics,
            target_balanced_accuracy=0.70,
            target_min_class_accuracy=0.50,
        )
        is expected
    )


def test_validation_target_can_require_similar_class_accuracies():
    metrics = {
        "d_balanced_accuracy": 0.72,
        "d_real_accuracy": 0.83,
        "d_fake_accuracy": 0.61,
        "d_logit_gap": 0.3,
    }

    assert validation_target_reached(
        metrics,
        target_balanced_accuracy=0.70,
        target_min_class_accuracy=0.60,
    )
    assert not validation_target_reached(
        metrics,
        target_balanced_accuracy=0.70,
        target_min_class_accuracy=0.60,
        target_max_class_accuracy_gap=0.15,
    )


def test_validation_target_accepts_class_accuracy_gap_boundary():
    metrics = {
        "d_balanced_accuracy": 0.75,
        "d_real_accuracy": 0.8125,
        "d_fake_accuracy": 0.6875,
        "d_logit_gap": 0.3,
    }

    assert validation_target_reached(
        metrics,
        target_balanced_accuracy=0.70,
        target_min_class_accuracy=0.60,
        target_max_class_accuracy_gap=0.125,
    )


def test_pretrainer_help_documents_optional_class_accuracy_gap_cap():
    result = CliRunner().invoke(pretrain_main, ["--help"])

    assert result.exit_code == 0
    assert "--target-max-class-accuracy-gap FLOAT" in result.output
    assert "legacy no-cap behavior" in result.output


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_pretrainer_rejects_invalid_class_accuracy_gap_cap(value):
    with pytest.raises(
        click.ClickException, match="target-max-class-accuracy-gap"
    ):
        _validate_args(
            epochs=10,
            head_only_epochs=1,
            batch_size=1,
            unfrozen_dino_blocks=1,
            backbone_lr=5e-6,
            head_lr=2e-4,
            max_grad_norm=1.0,
            validation_every=25,
            save_every=75,
            keep_checkpoints=3,
            target_balanced_accuracy=0.70,
            target_min_class_accuracy=0.50,
            target_max_class_accuracy_gap=value,
        )


def test_numbered_checkpoint_rotation_deletes_oldest(tmp_path):
    for step in (25, 50, 75, 100):
        (tmp_path / f"discriminator_pretrain_step_{step:06d}.safetensors").touch()
    (tmp_path / "discriminator_pretrained.safetensors").touch()

    assert rotate_numbered_checkpoints(tmp_path, keep=2) == [25, 50]
    assert sorted(path.name for path in tmp_path.glob("*.safetensors")) == [
        "discriminator_pretrain_step_000075.safetensors",
        "discriminator_pretrain_step_000100.safetensors",
        "discriminator_pretrained.safetensors",
    ]


def test_spectral_head_buffers_are_broadcast_once(monkeypatch):
    class FakeDistributed:
        enabled = True

    class FakeDiscriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("backbone_buffer", torch.tensor(-1.0))
            self.head = nn.Module()
            self.head.register_buffer("u", torch.tensor(1.0))
            self.head.register_buffer("v", torch.tensor(2.0))

    observed = []
    monkeypatch.setattr(
        "krea2.training.discriminator_pretrainer.dist.broadcast",
        lambda tensor, src: observed.append((tensor, src)),
    )
    discriminator = FakeDiscriminator()
    _synchronize_head_buffers(discriminator, FakeDistributed())

    assert [tensor for tensor, _ in observed] == [
        discriminator.head.u,
        discriminator.head.v,
    ]
    assert [src for _, src in observed] == [0, 0]
