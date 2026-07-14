import csv
import tempfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from PIL import Image

from krea2.training.data import AspectBucket, ImagePromptDataset, read_csv_prompts
from krea2.training.disk_cache import (
    SHARD_SAMPLER_LEGACY_ORDER,
    SHARD_SAMPLER_LOCALITY_ORDER,
    DiskCachedSFTDataset,
    DistributedShardSampler,
    cache_config_digest,
    collate_disk_cached_sft,
    pad_text_conditioning,
    padded_text_length,
    shard_path,
    text_padding_config,
    write_cache_shard,
    write_manifest,
)
from krea2.training.state import validate_training_state
from krea2.training.trainer import main as train_main


def test_cc12m_realistic_dataset():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        image_path = root / "images" / "000000" / "000000001.jpg"
        image_path.parent.mkdir(parents=True)
        Image.new("RGB", (32, 48), color=(10, 20, 30)).save(image_path)
        csv_path = root / "photography.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "local_path",
                    "width",
                    "height",
                    "caption_llava_short",
                    "caption_llava",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "local_path": "images/000000/000000001.jpg",
                    "width": "32",
                    "height": "48",
                    "caption_llava_short": "  A photo\nwith whitespace.  ",
                    "caption_llava": "A longer caption.",
                }
            )
        dataset = ImagePromptDataset(
            csv_path,
            size=16,
            dataset_format="cc12m-realistic",
            aspect_buckets=(
                AspectBucket("square", 16, 16),
                AspectBucket("portrait", 16, 32),
            ),
        )
        image, prompt = dataset[0]
        assert image.shape == (3, 32, 16)
        assert dataset.bucket_index(0) == 1
        assert prompt == "A photo with whitespace."
        assert dataset.caption_column == "caption_llava_short"
        assert read_csv_prompts(
            csv_path, dataset_format="cc12m-realistic"
        ) == [prompt]


def _write_test_cache(root: Path) -> None:
    config = {"resolution": 16, "text_shape_tail": [2, 4]}
    digest = cache_config_digest(config)
    shard_entries = []
    token_counts = [2, 3, 1]
    for shard_id, indices in enumerate(([0, 2], [1])):
        embeddings = []
        masks = []
        latents = []
        for index in indices:
            length = token_counts[index]
            embedding = torch.full(
                (4, 2, 4), float(index + 1), dtype=torch.bfloat16
            )
            mask = torch.zeros(4, dtype=torch.bool)
            mask[:length] = True
            embeddings.append(embedding)
            masks.append(mask)
            latents.append(torch.full((1, 2, 2), float(index)))
        path = shard_path(root, shard_id)
        entry = write_cache_shard(
            path,
            indices=indices,
            latents=latents,
            text_embeddings=embeddings,
            text_masks=masks,
            config_digest=digest,
            source_digest=f"source-{shard_id}",
            bucket={"name": "square", "width": 16, "height": 16},
        )
        entry["shard_id"] = shard_id
        shard_entries.append(entry)
    write_manifest(
        root,
        {
            "config": config,
            "config_digest": digest,
            "dataset_signature": "dataset",
            "source_csv": "/tmp/test.csv",
            "count": 3,
            "shards": shard_entries,
            "total_tokens": sum(token_counts),
            "total_bytes": sum(item["bytes"] for item in shard_entries),
        },
    )


def test_disk_cache_roundtrip_and_collation():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_test_cache(root)
        dataset = DiskCachedSFTDataset(root)
        assert len(dataset) == 3
        latent0, text0, mask0 = dataset[0]
        latent1, text1, mask1 = dataset[1]
        assert latent0.shape == (1, 2, 2)
        assert text0.shape == (2, 2, 4)
        assert text1.shape == (3, 2, 4)
        assert mask0.all() and mask1.all()
        latents, text, mask = collate_disk_cached_sft(
            [(latent0, text0, mask0), (latent1, text1, mask1)]
        )
        assert latents.shape == (2, 1, 2, 2)
        assert text.shape == (2, 3, 2, 4)
        assert mask.tolist() == [[True, True, False], [True, True, True]]
        assert not text[0, 2].any()


def test_text_padding_buckets_preserve_tokens_and_masks_without_truncation():
    first = torch.arange(5 * 2 * 3).reshape(5, 2, 3).to(torch.bfloat16)
    second = torch.arange(33 * 2 * 3).reshape(33, 2, 3).to(torch.bfloat16)
    latents = [torch.zeros(1, 2, 2), torch.ones(1, 2, 2)]
    _, text, mask = collate_disk_cached_sft(
        [
            (latents[0], first, torch.ones(5, dtype=torch.bool)),
            (latents[1], second, torch.ones(33, dtype=torch.bool)),
        ],
        text_pad_multiple=32,
    )

    assert text.shape == (2, 64, 2, 3)
    assert mask.shape == (2, 64)
    torch.testing.assert_close(text[0, :5], first)
    torch.testing.assert_close(text[1, :33], second)
    assert mask[0, :5].all() and not mask[0, 5:].any()
    assert mask[1, :33].all() and not mask[1, 33:].any()
    assert not text[0, 5:].any() and not text[1, 33:].any()

    batched = second.unsqueeze(0)
    batched_mask = torch.ones(1, 33, dtype=torch.bool)
    padded, padded_mask = pad_text_conditioning(
        batched, batched_mask, multiple=32
    )
    assert padded.shape == (1, 64, 2, 3)
    torch.testing.assert_close(padded[:, :33], batched)
    assert padded_mask[:, :33].all() and not padded_mask[:, 33:].any()

    exact = torch.randn(1, 32, 2, 3)
    exact_mask = torch.ones(1, 32, dtype=torch.bool)
    unchanged, unchanged_mask = pad_text_conditioning(
        exact, exact_mask, multiple=32
    )
    assert unchanged is exact
    assert unchanged_mask is exact_mask

    assert padded_text_length(200, 32) == 224
    assert text_padding_config(1) == {}
    assert text_padding_config(32) == {"text_pad_multiple": 32}
    assert text_padding_config(1, saved_config={"text_pad_multiple": 32}) == {
        "text_pad_multiple": 1
    }
    with pytest.raises(ValueError, match="positive"):
        padded_text_length(33, 0)


def test_text_padding_cli_and_exact_resume_compatibility():
    help_result = CliRunner().invoke(train_main, ["--help"])
    assert help_result.exit_code == 0
    assert "--text-pad-multiple INTEGER RANGE" in help_result.output
    assert "[default: 1;" in help_result.output
    assert "x>=1]" in help_result.output

    legacy_state = {"compatibility": {"objective": "sft"}}
    padded_state = {
        "compatibility": {"objective": "sft", "text_pad_multiple": 32}
    }
    legacy_expected = {
        "objective": "sft",
        **text_padding_config(
            1, saved_config=legacy_state["compatibility"]
        ),
    }
    padded_expected = {
        "objective": "sft",
        **text_padding_config(
            32, saved_config=padded_state["compatibility"]
        ),
    }

    validate_training_state(legacy_state, legacy_expected)
    validate_training_state(padded_state, padded_expected)
    with pytest.raises(ValueError, match="text_pad_multiple"):
        validate_training_state(
            legacy_state,
            {
                "objective": "sft",
                **text_padding_config(
                    32, saved_config=legacy_state["compatibility"]
                ),
            },
        )
    with pytest.raises(ValueError, match="text_pad_multiple"):
        validate_training_state(
            padded_state,
            {
                "objective": "sft",
                **text_padding_config(
                    1, saved_config=padded_state["compatibility"]
                ),
            },
        )


def test_distributed_shard_sampler_covers_cc12m_epoch():
    bucket_sizes = {
        "portrait_2_3": 13_119,
        "square_1_1": 1_903,
        "landscape_3_2": 23_751,
        "landscape_16_9": 3_547,
    }
    shard_size = 128
    next_index = 0
    bucket_shards = {}
    index_bucket = {}
    for bucket, size in bucket_sizes.items():
        indices = list(range(next_index, next_index + size))
        bucket_shards[bucket] = [
            indices[start : start + shard_size]
            for start in range(0, size, shard_size)
        ]
        index_bucket.update(dict.fromkeys(indices, bucket))
        next_index += size
    samplers = [
        DistributedShardSampler(
            bucket_shards,
            batch_size=1,
            num_replicas=6,
            rank=rank,
            seed=42,
        )
        for rank in range(6)
    ]
    per_rank = [list(sampler) for sampler in samplers]
    assert {len(values) for values in per_rank} == {7_056}
    counts = Counter(index for values in per_rank for index in values)
    assert len(counts) == 42_320
    assert sum(counts.values()) == 42_336
    assert sum(count - 1 for count in counts.values()) == 16
    for step in range(7_056):
        assert len({index_bucket[values[step]] for values in per_rank}) == 1
    for sampler in samplers:
        assert sampler.padding == 16
        assert list(sampler) == list(sampler)
        sampler.set_epoch(1)
    assert per_rank != [list(sampler) for sampler in samplers]


def test_distributed_sampler_handles_dataset_smaller_than_world():
    samplers = [
        DistributedShardSampler(
            {"square": [[0]]}, batch_size=1, num_replicas=6, rank=rank, seed=0
        )
        for rank in range(6)
    ]
    assert [list(sampler) for sampler in samplers] == [[0]] * 6


def _synthetic_bucket_shards():
    bucket_shards = {}
    index_bucket = {}
    index_shard = {}
    next_index = 0
    for bucket, shard_sizes in {
        "landscape": [31, 29, 27, 25, 23, 21],
        "portrait": [30, 28, 26, 24, 22],
        "square": [33, 27, 21, 15],
    }.items():
        bucket_shards[bucket] = []
        for shard_id, size in enumerate(shard_sizes):
            shard = list(range(next_index, next_index + size))
            bucket_shards[bucket].append(shard)
            index_bucket.update(dict.fromkeys(shard, bucket))
            index_shard.update(dict.fromkeys(shard, (bucket, shard_id)))
            next_index += size
    return bucket_shards, index_bucket, index_shard


def _shard_switches(indices, index_shard):
    return sum(
        index_shard[left] != index_shard[right]
        for left, right in zip(indices, indices[1:])
    )


def test_distributed_sampler_retains_shard_locality_while_mixing_buckets():
    bucket_shards, index_bucket, index_shard = _synthetic_bucket_shards()
    locality = DistributedShardSampler(
        bucket_shards,
        batch_size=1,
        num_replicas=6,
        rank=0,
        seed=123,
        order_version=SHARD_SAMPLER_LOCALITY_ORDER,
    )
    legacy = DistributedShardSampler(
        bucket_shards,
        batch_size=1,
        num_replicas=6,
        rank=0,
        seed=123,
        order_version=SHARD_SAMPLER_LEGACY_ORDER,
    )
    locality_indices = list(locality)
    legacy_indices = list(legacy)
    locality_switches = _shard_switches(locality_indices, index_shard)
    legacy_switches = _shard_switches(legacy_indices, index_shard)

    assert locality_switches <= 3 * sum(map(len, bucket_shards.values()))
    assert legacy_switches > len(legacy_indices) // 2
    assert locality_switches * 2 < legacy_switches
    assert len(
        {
            index_bucket[left]
            for left, right in zip(locality_indices, locality_indices[1:])
            if index_bucket[left] != index_bucket[right]
        }
    ) == len(bucket_shards)

    locality.set_epoch(1)
    assert locality_indices != list(locality)


def test_distributed_sampler_resume_is_exact_and_keeps_current_rank():
    bucket_shards, _, _ = _synthetic_bucket_shards()
    saved_sampler = DistributedShardSampler(
        bucket_shards,
        batch_size=2,
        num_replicas=3,
        rank=0,
        seed=77,
    )
    saved_sampler.set_epoch(4, start_index=18)
    state = saved_sampler.state_dict()

    resumed = DistributedShardSampler(
        bucket_shards,
        batch_size=2,
        num_replicas=3,
        rank=2,
        seed=77,
    )
    expected = DistributedShardSampler(
        bucket_shards,
        batch_size=2,
        num_replicas=3,
        rank=2,
        seed=77,
    )
    expected.set_epoch(4)
    expected_indices = list(expected)[18:]
    resumed.load_state_dict(state)

    assert resumed.rank == 2
    assert resumed.order_version == SHARD_SAMPLER_LOCALITY_ORDER
    assert list(resumed) == expected_indices
    assert len(resumed) == len(expected_indices)


def test_distributed_sampler_legacy_state_preserves_legacy_order():
    bucket_shards, _, _ = _synthetic_bucket_shards()
    legacy = DistributedShardSampler(
        bucket_shards,
        batch_size=1,
        num_replicas=6,
        rank=3,
        seed=91,
        order_version=SHARD_SAMPLER_LEGACY_ORDER,
    )
    legacy.set_epoch(2, start_index=11)
    legacy_state = legacy.state_dict()
    legacy_state.pop("order_version")

    resumed = DistributedShardSampler(
        bucket_shards,
        batch_size=1,
        num_replicas=6,
        rank=3,
        seed=91,
    )
    resumed.load_state_dict(legacy_state)

    assert resumed.order_version == SHARD_SAMPLER_LEGACY_ORDER
    assert list(resumed) == list(legacy)


def test_distributed_sampler_rejects_incompatible_resume_state():
    bucket_shards, _, _ = _synthetic_bucket_shards()
    sampler = DistributedShardSampler(bucket_shards, batch_size=1, seed=5)
    state = sampler.state_dict()
    state["dataset_size"] += 1
    with pytest.raises(ValueError, match="dataset_size"):
        sampler.load_state_dict(state)
