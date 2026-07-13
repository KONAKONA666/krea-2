"""Tests for the resumable paired DINO pretraining cache."""

import json

import pytest

from krea2.training.gan_pretrain_cache import (
    CACHE_FORMAT,
    PAIR_COUNT,
    TRAIN_COUNT,
    VALIDATION_COUNT,
    assign_pairs_by_shard,
    deterministic_pair_indices,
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
    config = {"sampling": {"steps": 20}, "selection": {"seed": 7}}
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
    assert len(manifest["fingerprint"]) == 64
    assert jsonl == records
