"""Versioned on-disk SFT caches and locality-aware distributed sampling."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset, Sampler

CACHE_FORMAT = "krea2-sft-cache"
CACHE_VERSION = 2
MANIFEST_NAME = "manifest.json"
DEFAULT_TEXT_PAD_MULTIPLE = 1

SHARD_SAMPLER_LEGACY_ORDER = 1
SHARD_SAMPLER_LOCALITY_ORDER = 2
SHARD_SAMPLER_ORDER_VERSION = SHARD_SAMPLER_LOCALITY_ORDER


def _json_digest(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def cache_config_digest(config: dict) -> str:
    return _json_digest(config)


def _indices_digest(indices: Iterable[int]) -> str:
    return hashlib.sha256(
        ",".join(str(int(index)) for index in indices).encode("ascii")
    ).hexdigest()


def shard_path(cache_dir: Path, shard_id: int) -> Path:
    return cache_dir / "shards" / f"part-{shard_id:06d}.safetensors"


def shard_is_current(
    path: Path,
    *,
    config_digest: str,
    source_digest: str,
    indices: list[int],
    bucket: dict,
) -> bool:
    if not path.is_file():
        return False
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            keys = set(handle.keys())
            expected = {"indices", "latents", "text_embeddings", "text_offsets"}
            return (
                keys == expected
                and metadata.get("format") == CACHE_FORMAT
                and metadata.get("version") == str(CACHE_VERSION)
                and metadata.get("config_digest") == config_digest
                and metadata.get("source_digest") == source_digest
                and metadata.get("indices_digest") == _indices_digest(indices)
                and metadata.get("count") == str(len(indices))
                and metadata.get("bucket") == str(bucket["name"])
                and metadata.get("width") == str(bucket["width"])
                and metadata.get("height") == str(bucket["height"])
            )
    except (OSError, ValueError):
        return False


def write_cache_shard(
    path: Path,
    *,
    indices: list[int],
    latents: Iterable[torch.Tensor],
    text_embeddings: Iterable[torch.Tensor],
    text_masks: Iterable[torch.Tensor],
    config_digest: str,
    source_digest: str,
    bucket: dict,
) -> dict:
    if not indices:
        raise ValueError("cannot write an empty cache shard")
    latent_items = list(latents)
    embedding_items = list(text_embeddings)
    mask_items = list(text_masks)
    if not (
        len(indices)
        == len(latent_items)
        == len(embedding_items)
        == len(mask_items)
    ):
        raise ValueError("cache shard tensors must match the index count")
    indices_tensor = torch.tensor(indices, dtype=torch.int64)
    latent_tensor = torch.stack(
        [item.detach().cpu().to(torch.bfloat16) for item in latent_items]
    ).contiguous()
    packed = []
    offsets = [0]
    for embedding, mask in zip(embedding_items, mask_items, strict=True):
        embedding = embedding.detach().cpu().to(torch.bfloat16)
        mask = mask.detach().cpu().bool()
        valid = embedding[mask].contiguous()
        if not len(valid):
            raise ValueError("text embedding has no valid tokens")
        packed.append(valid)
        offsets.append(offsets[-1] + len(valid))
    packed_tensor = torch.cat(packed, dim=0).contiguous()
    offset_tensor = torch.tensor(offsets, dtype=torch.int64)
    metadata = {
        "format": CACHE_FORMAT,
        "version": str(CACHE_VERSION),
        "config_digest": config_digest,
        "source_digest": source_digest,
        "indices_digest": _indices_digest(indices),
        "count": str(len(indices)),
        "bucket": str(bucket["name"]),
        "width": str(bucket["width"]),
        "height": str(bucket["height"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    save_file(
        {
            "indices": indices_tensor,
            "latents": latent_tensor,
            "text_embeddings": packed_tensor,
            "text_offsets": offset_tensor,
        },
        str(temporary),
        metadata=metadata,
    )
    temporary.replace(path)
    return {
        "file": str(path.name),
        "indices": [int(index) for index in indices],
        "count": len(indices),
        "source_digest": source_digest,
        "bucket": str(bucket["name"]),
        "width": int(bucket["width"]),
        "height": int(bucket["height"]),
        "tokens": int(packed_tensor.shape[0]),
        "bytes": path.stat().st_size,
    }


def load_manifest(cache_dir: str | Path) -> dict:
    cache_dir = Path(cache_dir)
    path = cache_dir / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid cache manifest {path}: {exc}") from exc
    if (
        manifest.get("format") != CACHE_FORMAT
        or manifest.get("version") != CACHE_VERSION
    ):
        raise ValueError(f"unsupported cache manifest {path}")
    expected_fingerprint = manifest.get("fingerprint")
    unsigned = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if expected_fingerprint != _json_digest(unsigned):
        raise ValueError(f"cache manifest fingerprint mismatch: {path}")
    return manifest


def write_manifest(cache_dir: Path, value: dict) -> Path:
    manifest = {
        "format": CACHE_FORMAT,
        "version": CACHE_VERSION,
        **value,
    }
    manifest["fingerprint"] = _json_digest(manifest)
    path = cache_dir / MANIFEST_NAME
    write_json_atomic(path, manifest)
    return path


class DiskCachedSFTDataset(Dataset):
    """Lazy reader for packed SFT cache shards."""

    def __init__(self, cache_dir: str | Path, *, validate_shards: bool = True):
        self.cache_dir = Path(cache_dir).resolve()
        self.manifest = load_manifest(self.cache_dir)
        self.shards = list(self.manifest.get("shards", ()))
        if not self.shards:
            raise ValueError("cache manifest contains no shards")
        dataset_count = int(self.manifest["count"])
        self._locations: list[tuple[int, int] | None] = [None] * dataset_count
        self._bucket_shards: dict[str, list[list[int]]] = {}
        for shard_id, shard in enumerate(self.shards):
            indices = [int(index) for index in shard.get("indices", ())]
            shard_count = int(shard["count"])
            if shard_count <= 0 or len(indices) != shard_count:
                raise ValueError("cache shard has invalid indices")
            bucket = {
                "name": str(shard["bucket"]),
                "width": int(shard["width"]),
                "height": int(shard["height"]),
            }
            path = self.cache_dir / "shards" / shard["file"]
            if not path.is_file():
                raise ValueError(f"cache shard is missing: {path}")
            if validate_shards and not shard_is_current(
                path,
                config_digest=self.manifest["config_digest"],
                source_digest=shard["source_digest"],
                indices=indices,
                bucket=bucket,
            ):
                raise ValueError(f"invalid cache shard: {path}")
            self._bucket_shards.setdefault(bucket["name"], []).append(indices)
            for local, index in enumerate(indices):
                if index < 0 or index >= len(self._locations):
                    raise ValueError(f"cache index out of range: {index}")
                if self._locations[index] is not None:
                    raise ValueError(f"duplicate cache index: {index}")
                self._locations[index] = (shard_id, local)
        if any(location is None for location in self._locations):
            raise ValueError("cache shards do not cover every dataset row")
        self._loaded_id: int | None = None
        self._loaded: dict[str, torch.Tensor] | None = None

    @property
    def fingerprint(self) -> str:
        return str(self.manifest["fingerprint"])

    @property
    def bucket_shards(self) -> dict[str, list[list[int]]]:
        return self._bucket_shards

    def __len__(self) -> int:
        return int(self.manifest["count"])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_loaded_id"] = None
        state["_loaded"] = None
        return state

    def _load_shard(self, shard_id: int) -> dict[str, torch.Tensor]:
        if self._loaded_id != shard_id:
            shard = self.shards[shard_id]
            path = self.cache_dir / "shards" / shard["file"]
            self._loaded = load_file(str(path), device="cpu")
            self._loaded_id = shard_id
        assert self._loaded is not None
        return self._loaded

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        location = self._locations[index]
        assert location is not None
        shard_id, local = location
        tensors = self._load_shard(shard_id)
        if int(tensors["indices"][local]) != index:
            raise ValueError(f"cache index mismatch at row {index}")
        offsets = tensors["text_offsets"]
        start = int(offsets[local])
        end = int(offsets[local + 1])
        text = tensors["text_embeddings"][start:end]
        mask = torch.ones(end - start, dtype=torch.bool)
        return tensors["latents"][local], text, mask


def padded_text_length(length: int, multiple: int) -> int:
    """Round a positive token length up without imposing a maximum length."""
    length = int(length)
    multiple = int(multiple)
    if length <= 0:
        raise ValueError("text length must be positive")
    if multiple <= 0:
        raise ValueError("text padding multiple must be positive")
    return math.ceil(length / multiple) * multiple


def text_padding_config(
    multiple: int,
    *,
    saved_config: dict | None = None,
) -> dict[str, int]:
    """Bind non-legacy padding to run state while keeping exact-length resumes."""
    multiple = int(multiple)
    if multiple <= 0:
        raise ValueError("text padding multiple must be positive")
    saved_has_binding = saved_config is not None and "text_pad_multiple" in saved_config
    if multiple == 1 and not saved_has_binding:
        return {}
    return {"text_pad_multiple": multiple}


def pad_text_conditioning(
    text: torch.Tensor,
    mask: torch.Tensor,
    *,
    multiple: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask-pad item or batched text conditioning to a length bucket."""
    if mask.ndim < 1 or text.ndim < mask.ndim:
        raise ValueError("text and mask must include a sequence dimension")
    if tuple(text.shape[: mask.ndim]) != tuple(mask.shape):
        raise ValueError("text and mask leading dimensions must match")
    sequence_dim = mask.ndim - 1
    length = int(mask.shape[-1])
    target = padded_text_length(length, multiple)
    mask = mask.bool()
    if target == length:
        return text, mask

    text_shape = list(text.shape)
    text_shape[sequence_dim] = target
    padded_text = text.new_zeros(text_shape)
    padded_mask = mask.new_zeros((*mask.shape[:-1], target))
    slices = [slice(None)] * text.ndim
    slices[sequence_dim] = slice(0, length)
    padded_text[tuple(slices)].copy_(text)
    padded_mask[..., :length].copy_(mask)
    return padded_text, padded_mask


def collate_disk_cached_sft(batch, *, text_pad_multiple: int = 1):
    latents, embeddings, masks = zip(*batch, strict=True)
    max_tokens = padded_text_length(
        max(item.shape[0] for item in embeddings), text_pad_multiple
    )
    layers, features = embeddings[0].shape[1:]
    text = torch.zeros(
        len(batch),
        max_tokens,
        layers,
        features,
        dtype=embeddings[0].dtype,
    )
    text_mask = torch.zeros(len(batch), max_tokens, dtype=torch.bool)
    for row, (embedding, mask) in enumerate(zip(embeddings, masks, strict=True)):
        length = embedding.shape[0]
        text[row, :length].copy_(embedding)
        text_mask[row, :length].copy_(mask)
    return torch.stack(latents), text, text_mask


class DistributedShardSampler(Sampler[int]):
    """Give all DDP ranks one resolution while retaining shard locality."""

    def __init__(
        self,
        bucket_shards: dict[str, list[list[int]]],
        *,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
        order_version: int = SHARD_SAMPLER_ORDER_VERSION,
    ):
        self.bucket_shards = {
            str(bucket): [list(map(int, shard)) for shard in shards]
            for bucket, shards in bucket_shards.items()
        }
        self.dataset_size = sum(
            len(shard)
            for shards in self.bucket_shards.values()
            for shard in shards
        )
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.order_version = int(order_version)
        self.epoch = 0
        self.start_index = 0
        if self.dataset_size <= 0 or self.batch_size <= 0:
            raise ValueError("invalid dataset or batch size")
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError("invalid distributed sampler rank")
        if self.order_version not in {
            SHARD_SAMPLER_LEGACY_ORDER,
            SHARD_SAMPLER_LOCALITY_ORDER,
        }:
            raise ValueError("unsupported distributed sampler order version")
        if not self.bucket_shards or any(
            not shards or any(not shard for shard in shards)
            for shards in self.bucket_shards.values()
        ):
            raise ValueError("aspect buckets and shards must be non-empty")
        self.global_batch = self.batch_size * self.num_replicas
        self.bucket_sizes = {
            bucket: sum(map(len, shards))
            for bucket, shards in self.bucket_shards.items()
        }
        self.padded_bucket_sizes = {
            bucket: math.ceil(size / self.global_batch) * self.global_batch
            for bucket, size in self.bucket_sizes.items()
        }
        self.total_size = sum(self.padded_bucket_sizes.values())
        self.updates = self.total_size // self.global_batch
        self.num_samples = self.updates * self.batch_size

    @property
    def padding(self) -> int:
        return self.total_size - self.dataset_size

    def set_epoch(self, epoch: int, *, start_index: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_index = int(start_index)
        if not 0 <= self.start_index <= self.num_samples:
            raise ValueError("invalid distributed sampler start index")

    def _legacy_local_indices(self) -> list[int]:
        generator = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
        global_batches: list[list[int]] = []
        for bucket in sorted(self.bucket_shards):
            shards = self.bucket_shards[bucket]
            shard_order = torch.randperm(len(shards), generator=generator).tolist()
            indices: list[int] = []
            for shard_id in shard_order:
                shard = shards[shard_id]
                order = torch.randperm(len(shard), generator=generator).tolist()
                indices.extend(shard[offset] for offset in order)
            padding = self.padded_bucket_sizes[bucket] - len(indices)
            if padding:
                repeats = math.ceil(padding / len(indices))
                indices.extend((indices * repeats)[:padding])
            global_batches.extend(
                indices[offset : offset + self.global_batch]
                for offset in range(0, len(indices), self.global_batch)
            )
        batch_order = torch.randperm(len(global_batches), generator=generator).tolist()
        start = self.rank * self.batch_size
        local: list[int] = []
        for batch_id in batch_order:
            batch = global_batches[batch_id]
            local.extend(batch[start : start + self.batch_size])
        return local

    def _locality_local_indices(self) -> list[int]:
        generator = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
        global_runs: list[list[list[int]]] = []
        for bucket in sorted(self.bucket_shards):
            shards = self.bucket_shards[bucket]
            shard_order = torch.randperm(len(shards), generator=generator).tolist()
            shuffled_shards: list[list[int]] = []
            bucket_indices: list[int] = []
            for shard_id in shard_order:
                shard = shards[shard_id]
                order = torch.randperm(len(shard), generator=generator).tolist()
                shuffled = [shard[offset] for offset in order]
                shuffled_shards.append(shuffled)
                bucket_indices.extend(shuffled)

            # Emit integral global batches after each shard. At most
            # ``global_batch - 1`` rows spill into the next shard-sized run,
            # so sequential workers keep reusing the same loaded shard.
            bucket_runs: list[list[list[int]]] = []
            carry: list[int] = []
            for shuffled in shuffled_shards:
                carry.extend(shuffled)
                full_size = len(carry) // self.global_batch * self.global_batch
                if not full_size:
                    continue
                run_indices = carry[:full_size]
                carry = carry[full_size:]
                bucket_runs.append(
                    [
                        run_indices[offset : offset + self.global_batch]
                        for offset in range(0, len(run_indices), self.global_batch)
                    ]
                )

            padding = self.padded_bucket_sizes[bucket] - len(bucket_indices)
            if padding:
                repeats = math.ceil(padding / len(bucket_indices))
                carry.extend((bucket_indices * repeats)[:padding])
            if carry:
                if len(carry) != self.global_batch:
                    raise RuntimeError("invalid distributed sampler padding")
                if bucket_runs:
                    bucket_runs[-1].append(carry)
                else:
                    bucket_runs.append([carry])
            global_runs.extend(bucket_runs)

        # Randomize at shard-sized granularity instead of globally permuting
        # individual batches. This mixes buckets and shards between epochs
        # without forcing a large safetensors reload on nearly every update.
        run_order = torch.randperm(len(global_runs), generator=generator).tolist()
        start = self.rank * self.batch_size
        local: list[int] = []
        for run_id in run_order:
            for batch in global_runs[run_id]:
                local.extend(batch[start : start + self.batch_size])
        return local

    def _local_indices(self) -> list[int]:
        if self.order_version == SHARD_SAMPLER_LEGACY_ORDER:
            return self._legacy_local_indices()
        return self._locality_local_indices()

    def __iter__(self):
        local = self._local_indices()
        return iter(local[self.start_index :])

    def __len__(self) -> int:
        return self.num_samples - self.start_index

    def state_dict(self) -> dict:
        return {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "num_replicas": self.num_replicas,
            "rank": self.rank,
            "seed": self.seed,
            "order_version": self.order_version,
            "bucket_sizes": self.bucket_sizes,
            "epoch": self.epoch,
            "start_index": self.start_index,
        }

    def load_state_dict(self, state: dict) -> None:
        expected = {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "num_replicas": self.num_replicas,
            "seed": self.seed,
            "bucket_sizes": self.bucket_sizes,
        }
        mismatches = {
            key: (state.get(key), value)
            for key, value in expected.items()
            if state.get(key) != value
        }
        if mismatches:
            details = ", ".join(
                f"{key}: saved={saved!r}, current={current!r}"
                for key, (saved, current) in sorted(mismatches.items())
            )
            raise ValueError(f"incompatible distributed sampler state ({details})")

        # States written before the locality fix used per-batch permutation.
        # Retaining that layout is necessary for exact mid-epoch resumes.
        order_version = int(state.get("order_version", SHARD_SAMPLER_LEGACY_ORDER))
        if order_version not in {
            SHARD_SAMPLER_LEGACY_ORDER,
            SHARD_SAMPLER_LOCALITY_ORDER,
        }:
            raise ValueError("unsupported distributed sampler order version")
        self.order_version = order_version
        self.set_epoch(
            int(state.get("epoch", 0)),
            start_index=int(state.get("start_index", 0)),
        )
