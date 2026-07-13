"""Multi-GPU preprocessing for disk-backed KREA 2 SFT datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import click
import torch
from safetensors import safe_open
from torch.utils.data import DataLoader, Dataset

from krea2.inference.bf16 import qwen3_vl_4b
from krea2.inference.int8 import build_int8_conditioners
from krea2.training.data import (
    CC12M_ASPECT_BUCKETS,
    CC12M_DEFAULT_CAPTION_COLUMN,
    DATASET_FORMATS,
    AspectBucket,
    ImagePromptDataset,
    sft_shard_source_signature,
)
from krea2.training.disk_cache import (
    CACHE_VERSION,
    cache_config_digest,
    shard_is_current,
    shard_path,
    write_cache_shard,
    write_manifest,
)
from krea2.training.distributed import destroy_distributed, initialize_distributed
from krea2.training.objectives import encode_latents


class _IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        index = self.indices[offset]
        image, prompt = self.dataset[index]
        return index, image, prompt


def _cache_config(dataset: ImagePromptDataset, *, shard_size: int) -> dict:
    buckets = (
        dataset.aspect_buckets
        if dataset.aspect_buckets
        else (AspectBucket("square", dataset.size, dataset.size),)
    )
    return {
        "cache_version": CACHE_VERSION,
        "dataset_format": dataset.dataset_format,
        "caption_column": dataset.caption_column,
        "aspect_buckets": [bucket.as_dict() for bucket in buckets],
        "shard_size": int(shard_size),
        "image_transform": "rgb-bicubic-cover-center-crop",
        "latent_dtype": "bfloat16",
        "latent_shapes": {
            bucket.name: [16, bucket.height // 8, bucket.width // 8]
            for bucket in buckets
        },
        "vae": "Qwen/Qwen-Image:vae",
        "text_encoder": qwen3_vl_4b.model_id,
        "text_max_length": qwen3_vl_4b.max_length,
        "text_select_layers": list(qwen3_vl_4b.select_layers),
        "text_dtype": "bfloat16",
        "text_shape_tail": [len(qwen3_vl_4b.select_layers), 2560],
    }


def _shard_record(path: Path, shard_id: int) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        tokens = int(handle.get_slice("text_embeddings").get_shape()[0])
        indices = handle.get_tensor("indices").tolist()
    return {
        "file": path.name,
        "indices": indices,
        "count": int(metadata["count"]),
        "source_digest": metadata["source_digest"],
        "bucket": metadata["bucket"],
        "width": int(metadata["width"]),
        "height": int(metadata["height"]),
        "tokens": tokens,
        "bytes": path.stat().st_size,
        "shard_id": shard_id,
    }


@click.command(help="Precompute KREA 2 SFT latents and text embeddings on disk.")
@click.option("--csv", "csv_path", required=True, type=click.Path(exists=True))
@click.option(
    "--dataset-format",
    type=click.Choice(DATASET_FORMATS),
    default="image-prompt",
    show_default=True,
)
@click.option("--caption-column", default=None)
@click.option(
    "--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option("--resolution", default=512, show_default=True, type=click.IntRange(16))
@click.option(
    "--aspect-buckets/--square-only",
    default=False,
    show_default=True,
    help="use the analyzed CC12M 1:1, 2:3, 3:2, and 16:9 buckets",
)
@click.option("--shard-size", default=128, show_default=True, type=click.IntRange(1))
@click.option("--batch-size", default=1, show_default=True, type=click.IntRange(1))
@click.option("--num-workers", default=4, show_default=True, type=click.IntRange(0))
@click.option(
    "--max-samples",
    default=None,
    type=click.IntRange(1),
    help="optional deterministic prefix for preprocessing smoke tests",
)
@click.option(
    "--quantization-type",
    default="rowwise",
    show_default=True,
    type=click.Choice(["blockwise", "rowwise"]),
)
def main(
    csv_path,
    dataset_format,
    caption_column,
    output_dir,
    resolution,
    aspect_buckets,
    shard_size,
    batch_size,
    num_workers,
    max_samples,
    quantization_type,
):
    context = initialize_distributed()
    try:
        if context.device.type != "cuda":
            raise click.ClickException("preprocessing requires CUDA")
        if resolution % 16:
            raise click.ClickException("--resolution must be a multiple of 16")
        if aspect_buckets and batch_size != 1:
            raise click.ClickException(
                "multi-aspect preprocessing currently requires --batch-size 1"
            )
        if dataset_format == "cc12m-realistic" and caption_column is None:
            caption_column = CC12M_DEFAULT_CAPTION_COLUMN
        dataset = ImagePromptDataset(
            csv_path,
            size=resolution,
            dataset_format=dataset_format,
            caption_column=caption_column,
            aspect_buckets=CC12M_ASPECT_BUCKETS if aspect_buckets else None,
        )
        if max_samples is not None:
            dataset.rows = dataset.rows[:max_samples]
        output_dir = output_dir.expanduser().resolve()
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "shards").mkdir(parents=True, exist_ok=True)
        context.barrier()

        config = _cache_config(dataset, shard_size=shard_size)
        config_digest = cache_config_digest(config)
        bucket_groups = dataset.bucket_groups()
        buckets = (
            dataset.aspect_buckets
            if dataset.aspect_buckets
            else (AspectBucket("square", resolution, resolution),)
        )
        shard_specs = []
        for bucket, group in zip(buckets, bucket_groups, strict=True):
            for offset in range(0, len(group), shard_size):
                shard_specs.append(
                    {
                        "indices": group[offset : offset + shard_size],
                        "bucket": bucket.as_dict(),
                    }
                )
        shard_count = len(shard_specs)
        source_digests = []
        missing_by_id: dict[int, dict] = {}
        for shard_id, spec in enumerate(shard_specs):
            source_digest = sft_shard_source_signature(dataset, spec["indices"])
            source_digests.append(source_digest)
            path = shard_path(output_dir, shard_id)
            if not shard_is_current(
                path,
                config_digest=config_digest,
                source_digest=source_digest,
                indices=spec["indices"],
                bucket=spec["bucket"],
            ):
                missing_by_id[shard_id] = spec

        owned = [
            shard_id
            for shard_id in sorted(missing_by_id)
            if shard_id % context.world_size == context.rank
        ]
        click.echo(
            f"rank={context.rank} cache_shards={len(owned)} "
            f"existing={shard_count - len(missing_by_id)} total={shard_count}"
        )
        if context.is_main:
            click.echo(
                "aspect_buckets="
                + ", ".join(
                    f"{bucket.name}:{bucket.width}x{bucket.height}={len(group)}"
                    for bucket, group in zip(buckets, bucket_groups, strict=True)
                )
            )
        if owned:
            indices = [
                index
                for shard_id in owned
                for index in missing_by_id[shard_id]["indices"]
            ]
            index_to_shard = {
                index: shard_id
                for shard_id in owned
                for index in missing_by_id[shard_id]["indices"]
            }
            loader = DataLoader(
                _IndexedDataset(dataset, indices),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                prefetch_factor=2 if num_workers > 0 else None,
            )
            ae, encoder = build_int8_conditioners(
                device=context.device,
                quantization_type=quantization_type,
            )
            buffers = {
                shard_id: {"indices": [], "latents": [], "text": [], "masks": []}
                for shard_id in owned
            }
            completed = 0
            with torch.inference_mode():
                for batch_indices, images, prompts in loader:
                    latents = encode_latents(ae, images)
                    text, masks = encoder(list(prompts))
                    for row, index_value in enumerate(batch_indices.tolist()):
                        shard_id = index_to_shard[index_value]
                        buffer = buffers[shard_id]
                        buffer["indices"].append(index_value)
                        buffer["latents"].append(latents[row].detach().cpu())
                        valid = masks[row].bool()
                        packed_text = text[row][valid].detach().cpu()
                        buffer["text"].append(packed_text)
                        buffer["masks"].append(
                            torch.ones(len(packed_text), dtype=torch.bool)
                        )
                        spec = missing_by_id[shard_id]
                        if len(buffer["indices"]) == len(spec["indices"]):
                            write_cache_shard(
                                shard_path(output_dir, shard_id),
                                indices=buffer["indices"],
                                latents=buffer["latents"],
                                text_embeddings=buffer["text"],
                                text_masks=buffer["masks"],
                                config_digest=config_digest,
                                source_digest=source_digests[shard_id],
                                bucket=spec["bucket"],
                            )
                            completed += 1
                            del buffers[shard_id]
                            click.echo(
                                f"rank={context.rank} "
                                f"wrote_shards={completed}/{len(owned)} "
                                f"last={shard_id}"
                            )
            if buffers:
                raise RuntimeError(f"incomplete shard buffers: {sorted(buffers)}")
            del ae, encoder
            torch.cuda.empty_cache()

        context.barrier()
        if context.is_main:
            shards = [
                _shard_record(shard_path(output_dir, shard_id), shard_id)
                for shard_id in range(shard_count)
            ]
            dataset_digest = hashlib.sha256(
                "".join(source_digests).encode("ascii")
            ).hexdigest()
            manifest_path = write_manifest(
                output_dir,
                {
                    "config": config,
                    "config_digest": config_digest,
                    "dataset_signature": dataset_digest,
                    "source_csv": str(Path(csv_path).expanduser().resolve()),
                    "count": len(dataset),
                    "shards": shards,
                    "total_tokens": sum(item["tokens"] for item in shards),
                    "total_bytes": sum(item["bytes"] for item in shards),
                },
            )
            total_gib = sum(item["bytes"] for item in shards) / 1024**3
            click.echo(
                f"wrote {manifest_path} rows={len(dataset)} shards={len(shards)} "
                f"size_gib={total_gib:.2f}"
            )
        context.barrier()
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
