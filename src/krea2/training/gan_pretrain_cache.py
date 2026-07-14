"""Build a paired real/fake image cache for DINO PatchGAN warm-starting.

The positive image for every pair is the decoded posterior-mode latent from the
SFT cache (``decode(encode(real))``).  The negative is produced by the frozen
base SFT LoRA with the same prompt, resolution, and variable terminal schedule
used by GAN training.  Each completed pair gets an atomic JSON sidecar so an
interrupted multi-hour generation job can resume without resampling it.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import click
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from krea2.training.data import (
    CC12M_ASPECT_BUCKETS,
    CC12M_DEFAULT_CAPTION_COLUMN,
    DATASET_FORMATS,
    ImagePromptDataset,
)
from krea2.training.disk_cache import (
    DEFAULT_TEXT_PAD_MULTIPLE,
    DiskCachedSFTDataset,
    pad_text_conditioning,
    text_padding_config,
    write_json_atomic,
)
from krea2.training.distributed import destroy_distributed, initialize_distributed
from krea2.training.gan_sampling import gan_sample_images

CACHE_FORMAT = "krea2-dino-pair-cache"
CACHE_VERSION = 1
PAIR_COUNT = 500
TRAIN_COUNT = 450
VALIDATION_COUNT = PAIR_COUNT - TRAIN_COUNT
MANIFEST_NAME = "manifest.json"
JSONL_MANIFEST_NAME = "manifest.jsonl"


def _json_digest(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_pair_indices(
    dataset_size: int,
    *,
    count: int = PAIR_COUNT,
    seed: int,
) -> list[int]:
    """Select unique source rows without depending on global RNG state."""
    if count <= 0 or count > dataset_size:
        raise ValueError("count must be in [1, dataset_size]")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randperm(dataset_size, generator=generator)[:count].tolist()


def split_for_pair(pair_id: int) -> str:
    if pair_id < 0 or pair_id >= PAIR_COUNT:
        raise ValueError(f"pair_id must be in [0, {PAIR_COUNT})")
    return "train" if pair_id < TRAIN_COUNT else "validation"


def assign_pairs_by_shard(
    indices: list[int],
    index_to_shard: dict[int, int],
    world_size: int,
) -> list[list[int]]:
    """Balance pair counts while loading each large SFT shard on one rank."""
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    groups: dict[int, list[int]] = defaultdict(list)
    for pair_id, dataset_index in enumerate(indices):
        try:
            shard_id = index_to_shard[dataset_index]
        except KeyError as exc:
            raise ValueError(f"dataset index {dataset_index} has no shard") from exc
        groups[shard_id].append(pair_id)

    assignments = [[] for _ in range(world_size)]
    loads = [0] * world_size
    ordered_groups = sorted(
        groups.items(), key=lambda item: (-len(item[1]), item[0])
    )
    for _, pair_ids in ordered_groups:
        rank = min(range(world_size), key=lambda item: (loads[item], item))
        assignments[rank].extend(pair_ids)
        loads[rank] += len(pair_ids)
    for pair_ids in assignments:
        pair_ids.sort(key=lambda pair_id: (index_to_shard[indices[pair_id]], pair_id))
    return assignments


def _relative_pair_paths(pair_id: int) -> tuple[Path, Path, Path]:
    stem = f"{pair_id:06d}"
    return (
        Path("real") / f"{stem}.png",
        Path("fake") / f"{stem}.png",
        Path("records") / f"{stem}.json",
    )


def _save_png_atomic(image: torch.Tensor, path: Path) -> None:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must have shape [3, height, width]")
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = ((image.detach().float().cpu().clamp(-1, 1) + 1) * 0.5).clamp(0, 1)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    try:
        TF.to_pil_image(pixels).save(temporary, format="PNG", compress_level=6)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_complete_record(
    output_dir: Path, pair_id: int, config_digest: str
) -> dict | None:
    real_relative, fake_relative, record_relative = _relative_pair_paths(pair_id)
    record_path = output_dir / record_relative
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if (
            record.get("config_digest") != config_digest
            or int(record.get("pair_id", -1)) != pair_id
            or record.get("real_path") != real_relative.as_posix()
            or record.get("fake_path") != fake_relative.as_posix()
        ):
            return None
        for relative in (real_relative, fake_relative):
            with Image.open(output_dir / relative) as image:
                image.verify()
            with Image.open(output_dir / relative) as image:
                if image.mode != "RGB" or image.size != (
                    int(record["width"]),
                    int(record["height"]),
                ):
                    return None
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    return record


def write_pair_manifests(
    output_dir: Path,
    *,
    config: dict,
    records: list[dict],
) -> Path:
    """Validate all 500 pairs and atomically publish JSON and JSONL manifests."""
    records = sorted(records, key=lambda item: int(item["pair_id"]))
    if len(records) != PAIR_COUNT:
        raise ValueError(f"expected {PAIR_COUNT} records, got {len(records)}")
    if [int(item["pair_id"]) for item in records] != list(range(PAIR_COUNT)):
        raise ValueError("records must contain every pair id exactly once")
    train_count = sum(item["split"] == "train" for item in records)
    validation_count = sum(item["split"] == "validation" for item in records)
    if (train_count, validation_count) != (TRAIN_COUNT, VALIDATION_COUNT):
        raise ValueError("record split does not match the required 450/50 split")

    manifest = {
        "format": CACHE_FORMAT,
        "version": CACHE_VERSION,
        "count": PAIR_COUNT,
        "train_count": TRAIN_COUNT,
        "validation_count": VALIDATION_COUNT,
        "config": config,
        "config_digest": _json_digest(config),
        "entries": records,
    }
    manifest["fingerprint"] = _json_digest(manifest)
    manifest_path = output_dir / MANIFEST_NAME
    write_json_atomic(manifest_path, manifest)

    jsonl_path = output_dir / JSONL_MANIFEST_NAME
    temporary = jsonl_path.with_name(f".{jsonl_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in records),
            encoding="utf-8",
        )
        temporary.replace(jsonl_path)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest_path


def _source_index_to_shard(dataset: DiskCachedSFTDataset) -> dict[int, int]:
    result = {}
    for shard_id, shard in enumerate(dataset.shards):
        for index in shard["indices"]:
            result[int(index)] = shard_id
    return result


def _schedule_record(sample) -> dict:
    schedule = sample.schedule
    return {
        "steps": int(schedule.steps),
        "draft_k": int(schedule.draft_k),
        "grad_start": int(schedule.grad_start),
        "tau": float(schedule.tau[0].float().cpu()),
        "base_tau": float(schedule.base_tau[0].float().cpu()),
        "mu": float(schedule.mu),
        "sigma": float(schedule.sigma),
        "timesteps": schedule.timesteps[0].float().cpu().tolist(),
        "deltas": schedule.deltas[0].float().cpu().tolist(),
    }


@click.command(help="Generate 500 paired PNGs for DINO discriminator pretraining.")
@click.option("--raw-checkpoint", default="~/krea2-raw.safetensors", show_default=True)
@click.option(
    "--base-lora",
    default="runs/cc12m-realistic-r64-lr5e-5/lora_latest.safetensors",
    show_default=True,
)
@click.option(
    "--cache-dir",
    default="~/cc12m/krea2_sft_cache_multires_short",
    show_default=True,
)
@click.option("--csv", "csv_path", default="~/cc12m/photography.csv", show_default=True)
@click.option(
    "--dataset-format",
    type=click.Choice(DATASET_FORMATS),
    default="cc12m-realistic",
    show_default=True,
)
@click.option(
    "--caption-column",
    default=None,
    help=(
        "Caption column for cc12m-realistic CSVs; image-prompt always uses "
        "the prompt column."
    ),
)
@click.option(
    "--output-dir",
    default="~/cc12m/dinov3_gan_pairs_500",
    show_default=True,
)
@click.option("--selection-seed", type=int, default=202407, show_default=True)
@click.option("--image-seed", type=int, default=947000000, show_default=True)
@click.option("--steps", type=click.IntRange(2), default=20, show_default=True)
@click.option("--draft-k", type=click.IntRange(1), default=3, show_default=True)
@click.option(
    "--text-pad-multiple",
    type=click.IntRange(1),
    default=DEFAULT_TEXT_PAD_MULTIPLE,
    show_default=True,
    help="mask-pad token length to reduce compiled generator shape variants",
)
@click.option("--cfg", type=float, default=4.5, show_default=True)
@click.option("--y1", type=float, default=0.5, show_default=True)
@click.option("--y2", type=float, default=1.15, show_default=True)
@click.option("--mu", type=float, default=None)
@click.option(
    "--quantization-type",
    type=click.Choice(["rowwise", "blockwise"]),
    default="rowwise",
    show_default=True,
)
@click.option("--resume/--no-resume", default=True, show_default=True)
def main(
    raw_checkpoint,
    base_lora,
    cache_dir,
    csv_path,
    dataset_format,
    caption_column,
    output_dir,
    selection_seed,
    image_seed,
    steps,
    draft_k,
    text_pad_multiple,
    cfg,
    y1,
    y2,
    mu,
    quantization_type,
    resume,
):
    if not 0 < draft_k < steps:
        raise click.ClickException("--draft-k must be positive and less than --steps")
    paths = {
        name: Path(value).expanduser().resolve()
        for name, value in {
            "raw checkpoint": raw_checkpoint,
            "base LoRA": base_lora,
            "SFT cache": cache_dir,
            "source CSV": csv_path,
        }.items()
    }
    for name, path in paths.items():
        if not path.exists():
            raise click.ClickException(f"{name} does not exist: {path}")
    output_dir = Path(output_dir).expanduser().resolve()

    distributed = initialize_distributed()
    try:
        _run(
            distributed=distributed,
            raw_checkpoint=paths["raw checkpoint"],
            base_lora=paths["base LoRA"],
            cache_dir=paths["SFT cache"],
            csv_path=paths["source CSV"],
            dataset_format=dataset_format,
            caption_column=caption_column,
            output_dir=output_dir,
            selection_seed=selection_seed,
            image_seed=image_seed,
            steps=steps,
            draft_k=draft_k,
            text_pad_multiple=text_pad_multiple,
            cfg=cfg,
            y1=y1,
            y2=y2,
            mu=mu,
            quantization_type=quantization_type,
            resume=resume,
        )
    finally:
        destroy_distributed()


def _run(
    *,
    distributed,
    raw_checkpoint: Path,
    base_lora: Path,
    cache_dir: Path,
    csv_path: Path,
    dataset_format: str,
    caption_column: str | None,
    output_dir: Path,
    selection_seed: int,
    image_seed: int,
    steps: int,
    draft_k: int,
    text_pad_multiple: int,
    cfg: float,
    y1: float,
    y2: float,
    mu: float | None,
    quantization_type: str,
    resume: bool,
) -> None:
    if distributed.device.type != "cuda":
        raise click.ClickException("pair-cache generation requires CUDA")
    if distributed.world_size != 6:
        raise click.ClickException("pair-cache generation requires six torchrun ranks")
    torch.backends.cuda.matmul.allow_tf32 = True

    if distributed.is_main:
        for name in ("real", "fake", "records"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)
    distributed.barrier()

    dataset = DiskCachedSFTDataset(cache_dir)
    source_dataset = ImagePromptDataset(
        csv_path,
        dataset_format=dataset_format,
        caption_column=caption_column,
        aspect_buckets=CC12M_ASPECT_BUCKETS,
    )
    cache_config = dataset.manifest.get("config", {})
    cached_dataset_format = cache_config.get("dataset_format")
    cached_caption_column = cache_config.get("caption_column")
    if cached_dataset_format is not None and (
        cached_dataset_format != source_dataset.dataset_format
    ):
        raise click.ClickException(
            "the source CSV dataset format does not match the SFT cache "
            f"({source_dataset.dataset_format!r} != {cached_dataset_format!r})"
        )
    if cached_caption_column is not None and (
        cached_caption_column != source_dataset.caption_column
    ):
        raise click.ClickException(
            "the source CSV caption column does not match the SFT cache "
            f"({source_dataset.caption_column!r} != {cached_caption_column!r})"
        )
    if len(dataset) != len(source_dataset):
        raise click.ClickException("source CSV and SFT cache row counts differ")
    indices = deterministic_pair_indices(
        len(dataset), count=PAIR_COUNT, seed=selection_seed
    )

    digest_box = [sha256_file(base_lora) if distributed.is_main else None]
    if distributed.enabled:
        torch.distributed.broadcast_object_list(digest_box, src=0)
    config = {
        "source_cache": str(cache_dir),
        "source_cache_fingerprint": dataset.fingerprint,
        "source_csv": str(csv_path),
        "raw_checkpoint": str(raw_checkpoint),
        "raw_checkpoint_bytes": raw_checkpoint.stat().st_size,
        "raw_checkpoint_mtime_ns": raw_checkpoint.stat().st_mtime_ns,
        "base_lora": str(base_lora),
        "base_lora_sha256": str(digest_box[0]),
        "selection": {
            "method": "torch-randperm-prefix",
            "seed": int(selection_seed),
            "count": PAIR_COUNT,
        },
        "sampling": {
            "steps": int(steps),
            "draft_k": int(draft_k),
            "guidance": float(cfg),
            "image_seed_base": int(image_seed),
            "schedule": "variable-terminal-krea-shift",
            "y1": float(y1),
            "y2": float(y2),
            "mu": None if mu is None else float(mu),
        },
        "quantization_type": quantization_type,
        "real_definition": "vae_decode(cached_posterior_mode_vae_encode(real))",
        "image_encoding": "lossless-png-rgb8",
        "aspect_policy": "source-closest-krea2-native-bucket",
    }
    config.update(text_padding_config(text_pad_multiple))
    if (
        source_dataset.dataset_format != "cc12m-realistic"
        or source_dataset.caption_column != CC12M_DEFAULT_CAPTION_COLUMN
    ):
        # The legacy default deliberately retains its original digest so an
        # interrupted CC12M cache can still resume without regenerating pairs.
        config.update(
            {
                "dataset_format": source_dataset.dataset_format,
                "caption_column": source_dataset.caption_column,
            }
        )
    config_digest = _json_digest(config)
    index_to_shard = _source_index_to_shard(dataset)
    assignments = assign_pairs_by_shard(
        indices, index_to_shard, distributed.world_size
    )
    owned = assignments[distributed.rank]
    click.echo(
        f"rank={distributed.rank} assigned_pairs={len(owned)} "
        f"existing_check={resume} config={config_digest[:12]}"
    )

    existing = {
        pair_id
        for pair_id in owned
        if resume and _load_complete_record(output_dir, pair_id, config_digest)
    }
    missing = [pair_id for pair_id in owned if pair_id not in existing]
    click.echo(
        f"rank={distributed.rank} reusable={len(existing)} missing={len(missing)}"
    )
    global_missing = torch.tensor(
        len(missing), device=distributed.device, dtype=torch.int64
    )
    if distributed.enabled:
        torch.distributed.all_reduce(global_missing, op=torch.distributed.ReduceOp.SUM)
    if int(global_missing.item()):
        from krea2.inference.int8 import build_int8_autoencoder, build_int8_transformer
        from krea2.training.cache import offload_vae_encoder_to_cpu
        from krea2.training.gan_trainer import (
            decode_cached_real,
            ensure_empty_conditioning,
        )

        empty_text, empty_mask = ensure_empty_conditioning(
            cache_dir / "empty_prompt.safetensors",
            distributed=distributed,
            quantization_type=quantization_type,
        )
    if missing:
        ae = build_int8_autoencoder(
            device=distributed.device, dtype=torch.bfloat16
        )
        offload_vae_encoder_to_cpu(ae)
        generator = build_int8_transformer(
            checkpoint_path=raw_checkpoint,
            device=distributed.device,
            dtype=torch.bfloat16,
            lora=base_lora,
            quantization_type=quantization_type,
        )
        generator.eval().requires_grad_(False)

        with torch.inference_mode():
            for done, pair_id in enumerate(missing, start=1):
                dataset_index = indices[pair_id]
                latents, text, mask = dataset[dataset_index]
                text_tokens = int(text.shape[0])
                text, mask = pad_text_conditioning(
                    text, mask, multiple=text_pad_multiple
                )
                latent_height, latent_width = map(int, latents.shape[-2:])
                seed = int(image_seed) + pair_id
                trajectory_generator = torch.Generator(
                    device=distributed.device
                ).manual_seed(seed)
                sample = gan_sample_images(
                    generator,
                    ae,
                    text_embeddings=text.unsqueeze(0),
                    text_masks=mask.unsqueeze(0),
                    negative_text_embeddings=empty_text,
                    negative_text_masks=empty_mask,
                    latent_height=latent_height,
                    latent_width=latent_width,
                    steps=steps,
                    draft_k=draft_k,
                    guidance=cfg,
                    generator=trajectory_generator,
                    y1=y1,
                    y2=y2,
                    mu=mu,
                    differentiable=False,
                )
                real = decode_cached_real(
                    ae, latents.unsqueeze(0), distributed.device
                )[0]
                fake = sample.pixels[0]
                if real.shape != fake.shape:
                    raise RuntimeError(
                        f"pair {pair_id} real/fake shape mismatch: "
                        f"{list(real.shape)} != {list(fake.shape)}"
                    )
                if not torch.isfinite(real).all() or not torch.isfinite(fake).all():
                    raise FloatingPointError(
                        f"pair {pair_id} contains non-finite pixels"
                    )

                real_relative, fake_relative, record_relative = _relative_pair_paths(
                    pair_id
                )
                _save_png_atomic(real, output_dir / real_relative)
                _save_png_atomic(fake, output_dir / fake_relative)
                height, width = map(int, real.shape[-2:])
                source_width, source_height = source_dataset.image_dimensions(
                    dataset_index
                )
                bucket = source_dataset.bucket_for_index(dataset_index)
                record = {
                    "pair_id": pair_id,
                    "split": split_for_pair(pair_id),
                    "dataset_index": dataset_index,
                    "prompt": source_dataset.rows[dataset_index]["prompt"],
                    "text_tokens": text_tokens,
                    "text_padded_tokens": int(text.shape[0]),
                    "seed": seed,
                    "schedule": _schedule_record(sample),
                    "real_path": real_relative.as_posix(),
                    "fake_path": fake_relative.as_posix(),
                    "width": width,
                    "height": height,
                    "source_width": source_width,
                    "source_height": source_height,
                    "aspect_bucket": bucket.name,
                    "config_digest": config_digest,
                }
                write_json_atomic(output_dir / record_relative, record)
                click.echo(
                    f"rank={distributed.rank} generated={done}/{len(missing)} "
                    f"pair={pair_id} size={width}x{height} tau="
                    f"{record['schedule']['tau']:.4f}"
                )
        del generator, ae
        torch.cuda.empty_cache()

    distributed.barrier()
    if distributed.is_main:
        records = []
        for pair_id in range(PAIR_COUNT):
            record = _load_complete_record(output_dir, pair_id, config_digest)
            if record is None:
                raise RuntimeError(
                    f"pair {pair_id} is absent or invalid after generation"
                )
            records.append(record)
        manifest_path = write_pair_manifests(
            output_dir, config=config, records=records
        )
        click.echo(
            f"wrote {manifest_path} pairs={PAIR_COUNT} "
            f"train={TRAIN_COUNT} validation={VALIDATION_COUNT}"
        )
    distributed.barrier()


__all__ = [
    "CACHE_FORMAT",
    "CACHE_VERSION",
    "MANIFEST_NAME",
    "PAIR_COUNT",
    "TRAIN_COUNT",
    "VALIDATION_COUNT",
    "assign_pairs_by_shard",
    "deterministic_pair_indices",
    "main",
    "split_for_pair",
    "write_pair_manifests",
]
