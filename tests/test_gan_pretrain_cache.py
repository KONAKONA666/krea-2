"""Tests for the resumable paired DINO pretraining cache."""

import json
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from krea2.training.gan_pretrain_cache import (
    CACHE_FORMAT,
    PAIR_COUNT,
    TRAIN_COUNT,
    VALIDATION_COUNT,
    assign_pairs_by_shard,
    deterministic_pair_indices,
    main,
    split_for_pair,
    write_pair_manifests,
)


def test_pair_selection_is_unique_seeded_and_rng_independent():
    first = deterministic_pair_indices(1000, seed=123)
    second = deterministic_pair_indices(1000, seed=123)
    different = deterministic_pair_indices(1000, seed=124)

    assert first == second
    assert first != different
    assert len(first) == len(set(first)) == PAIR_COUNT


def test_pair_split_is_exactly_450_50():
    splits = [split_for_pair(pair_id) for pair_id in range(PAIR_COUNT)]
    assert splits.count("train") == TRAIN_COUNT
    assert splits.count("validation") == VALIDATION_COUNT
    with pytest.raises(ValueError):
        split_for_pair(PAIR_COUNT)


def test_shard_assignment_balances_without_splitting_shards():
    indices = list(range(25))
    index_to_shard = {index: index // 3 for index in indices}
    assignments = assign_pairs_by_shard(indices, index_to_shard, world_size=6)

    assert sorted(pair for rank in assignments for pair in rank) == list(range(25))
    # Whole-shard placement bounds imbalance by one largest shard group.
    assert max(map(len, assignments)) - min(map(len, assignments)) <= 3
    owner = {}
    for rank, pair_ids in enumerate(assignments):
        for pair_id in pair_ids:
            shard = index_to_shard[indices[pair_id]]
            assert shard not in owner or owner[shard] == rank
            owner[shard] = rank


def test_manifest_contains_streaming_jsonl_and_fingerprint(tmp_path):
    config = {
        "sampling": {"steps": 20},
        "selection": {"seed": 7},
        "dataset_format": "image-prompt",
        "caption_column": "prompt",
        "text_pad_multiple": 32,
    }
    records = [
        {
            "pair_id": pair_id,
            "split": split_for_pair(pair_id),
            "real_path": f"real/{pair_id:06d}.png",
            "fake_path": f"fake/{pair_id:06d}.png",
        }
        for pair_id in range(PAIR_COUNT)
    ]

    path = write_pair_manifests(tmp_path, config=config, records=records)
    manifest = json.loads(path.read_text())
    lines = (tmp_path / "manifest.jsonl").read_text().splitlines()
    jsonl = [json.loads(line) for line in lines]

    assert manifest["format"] == CACHE_FORMAT
    assert manifest["count"] == PAIR_COUNT
    assert manifest["train_count"] == TRAIN_COUNT
    assert manifest["validation_count"] == VALIDATION_COUNT
    assert manifest["config"]["dataset_format"] == "image-prompt"
    assert manifest["config"]["caption_column"] == "prompt"
    assert manifest["config"]["text_pad_multiple"] == 32
    assert len(manifest["fingerprint"]) == 64
    assert jsonl == records


def test_cli_forwards_source_csv_schema_with_legacy_defaults(tmp_path, monkeypatch):
    help_result = CliRunner().invoke(main, ["--help"])
    assert help_result.exit_code == 0
    assert "--text-pad-multiple INTEGER RANGE" in help_result.output

    raw_checkpoint = tmp_path / "raw.safetensors"
    base_lora = tmp_path / "base_lora.safetensors"
    csv_path = tmp_path / "labels.csv"
    cache_dir = tmp_path / "cache"
    for path in (raw_checkpoint, base_lora, csv_path):
        path.write_bytes(b"test")
    cache_dir.mkdir()

    captured = []
    monkeypatch.setattr(
        "krea2.training.gan_pretrain_cache.initialize_distributed",
        lambda: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "krea2.training.gan_pretrain_cache.destroy_distributed", lambda: None
    )
    monkeypatch.setattr(
        "krea2.training.gan_pretrain_cache._run",
        lambda **kwargs: captured.append(kwargs),
    )
    common = [
        "--raw-checkpoint",
        str(raw_checkpoint),
        "--base-lora",
        str(base_lora),
        "--cache-dir",
        str(cache_dir),
        "--csv",
        str(csv_path),
        "--output-dir",
        str(tmp_path / "pairs"),
    ]

    legacy = CliRunner().invoke(main, common)
    pexels = CliRunner().invoke(
        main,
        common
        + [
            "--dataset-format",
            "image-prompt",
            "--caption-column",
            "prompt",
            "--text-pad-multiple",
            "64",
        ],
    )

    assert legacy.exit_code == 0, legacy.output
    assert pexels.exit_code == 0, pexels.output
    assert captured[0]["dataset_format"] == "cc12m-realistic"
    assert captured[0]["caption_column"] is None
    assert captured[0]["text_pad_multiple"] == 1
    assert captured[1]["dataset_format"] == "image-prompt"
    assert captured[1]["caption_column"] == "prompt"
    assert captured[1]["text_pad_multiple"] == 64
