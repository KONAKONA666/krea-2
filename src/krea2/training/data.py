"""Datasets and deterministic sampling for LoRA training."""

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

DATASET_FORMATS = ("image-prompt", "cc12m-realistic")
CC12M_DEFAULT_CAPTION_COLUMN = "caption_llava_short"


@dataclass(frozen=True)
class AspectBucket:
    name: str
    width: int
    height: int

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("aspect-bucket dimensions must be positive")
        if self.width % 16 or self.height % 16:
            raise ValueError("aspect-bucket dimensions must be multiples of 16")

    @property
    def ratio(self) -> float:
        return self.width / self.height

    def as_dict(self) -> dict[str, str | int]:
        return {"name": self.name, "width": self.width, "height": self.height}


# Chosen from the 42,320-row CC12M realistic subset. Its median aspect ratio is
# 1.498 and 65.4% of the images are landscape, making 16:9 the strongest fourth
# bucket after the user-requested 1:1, 2:3, and 3:2 buckets.
CC12M_ASPECT_BUCKETS = (
    AspectBucket("square_1_1", 512, 512),
    AspectBucket("portrait_2_3", 512, 768),
    AspectBucket("landscape_3_2", 768, 512),
    AspectBucket("landscape_16_9", 768, 432),
)


def closest_aspect_bucket(
    width: int,
    height: int,
    buckets: tuple[AspectBucket, ...] = CC12M_ASPECT_BUCKETS,
) -> int:
    """Return the closest bucket using orientation-symmetric log distance."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    aspect = width / height
    return min(
        range(len(buckets)),
        key=lambda index: abs(math.log(aspect / buckets[index].ratio)),
    )


def resize_cover_center_crop(image: Image.Image, bucket: AspectBucket) -> Image.Image:
    """Resize without distortion, then center-crop to an exact bucket size."""
    width, height = image.size
    scale = max(bucket.width / width, bucket.height / height)
    resized_width = max(bucket.width, round(width * scale))
    resized_height = max(bucket.height, round(height * scale))
    image = TF.resize(
        image,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return TF.center_crop(image, [bucket.height, bucket.width])


def normalize_prompt(value: str) -> str:
    prompt = " ".join(str(value).split()).strip(" ,")
    if not prompt:
        raise ValueError("caption is empty")
    return prompt


def _canonical_rows(
    csv_path: Path,
    *,
    dataset_format: str,
    caption_column: str | None,
) -> tuple[list[dict[str, str]], str]:
    if dataset_format not in DATASET_FORMATS:
        raise ValueError(
            f"unknown dataset format {dataset_format!r}; expected {DATASET_FORMATS}"
        )
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if dataset_format == "image-prompt":
            image_column = "image_path"
            prompt_column = "prompt"
        else:
            image_column = "local_path"
            prompt_column = caption_column or CC12M_DEFAULT_CAPTION_COLUMN
        missing = {image_column, prompt_column} - fields
        if missing:
            raise ValueError(
                f"{csv_path} is missing required columns: {sorted(missing)}"
            )
        rows = []
        for row_number, source in enumerate(reader, start=2):
            image_path = (source.get(image_column) or "").strip()
            if not image_path:
                raise ValueError(f"row {row_number} has an empty {image_column}")
            try:
                prompt = normalize_prompt(source.get(prompt_column) or "")
            except ValueError as exc:
                raise ValueError(
                    f"row {row_number} has an empty {prompt_column}"
                ) from exc
            rows.append(
                {
                    "image_path": image_path,
                    "prompt": prompt,
                    "width": (source.get("width") or "").strip(),
                    "height": (source.get("height") or "").strip(),
                }
            )
    if not rows:
        raise ValueError(f"{csv_path} is empty")
    return rows, prompt_column


class ImagePromptDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        size: int = 512,
        *,
        dataset_format: str = "image-prompt",
        caption_column: str | None = None,
        aspect_buckets: tuple[AspectBucket, ...] | None = None,
    ):
        self.csv_path = Path(csv_path)
        self.size = size
        self.dataset_format = dataset_format
        self.aspect_buckets = tuple(aspect_buckets) if aspect_buckets else None
        self.rows, self.caption_column = _canonical_rows(
            self.csv_path,
            dataset_format=dataset_format,
            caption_column=caption_column,
        )

    def __len__(self):
        return len(self.rows)

    def _resolved_path(self, idx: int) -> Path:
        path = Path(self.rows[idx]["image_path"])
        return path if path.is_absolute() else self.csv_path.parent / path

    def image_dimensions(self, idx: int) -> tuple[int, int]:
        row = self.rows[idx]
        try:
            width, height = int(row.get("width", "")), int(row.get("height", ""))
            if width > 0 and height > 0:
                return width, height
        except ValueError:
            pass
        with Image.open(self._resolved_path(idx)) as image:
            width, height = image.size
        row["width"], row["height"] = str(width), str(height)
        return width, height

    def bucket_index(self, idx: int) -> int:
        if not self.aspect_buckets:
            return 0
        return closest_aspect_bucket(*self.image_dimensions(idx), self.aspect_buckets)

    def bucket_for_index(self, idx: int) -> AspectBucket:
        if self.aspect_buckets:
            return self.aspect_buckets[self.bucket_index(idx)]
        return AspectBucket("square", self.size, self.size)

    def bucket_groups(self) -> list[list[int]]:
        bucket_count = len(self.aspect_buckets) if self.aspect_buckets else 1
        groups = [[] for _ in range(bucket_count)]
        for index in range(len(self)):
            groups[self.bucket_index(index)].append(index)
        return groups

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = self._resolved_path(idx)
        with Image.open(path) as source:
            image = source.convert("RGB")
            image = resize_cover_center_crop(image, self.bucket_for_index(idx))
            tensor = TF.to_tensor(image) * 2.0 - 1.0
        return tensor, row["prompt"]


def read_csv_prompts(
    csv_path: str | Path,
    *,
    dataset_format: str = "image-prompt",
    caption_column: str | None = None,
) -> list[str]:
    path = Path(csv_path)
    rows, _ = _canonical_rows(
        path,
        dataset_format=dataset_format,
        caption_column=caption_column,
    )
    return [row["prompt"] for row in rows]


class PromptDataset(Dataset):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.prompts = [
            line.strip() for line in self.path.read_text().splitlines() if line.strip()
        ]
        if not self.prompts:
            raise ValueError(f"{self.path} does not contain any prompts")

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]


class CachedSFTDataset(Dataset):
    def __init__(
        self,
        latents: torch.Tensor,
        text_embeddings: torch.Tensor,
        text_masks: torch.Tensor,
    ):
        if not (latents.shape[0] == text_embeddings.shape[0] == text_masks.shape[0]):
            raise ValueError("cached latents/text tensors must have the same length")
        self.latents = latents.detach().cpu().contiguous()
        self.text_embeddings = text_embeddings.detach().cpu().contiguous()
        self.text_masks = text_masks.detach().cpu().bool().contiguous()

    def __len__(self):
        return self.latents.shape[0]

    def __getitem__(self, idx):
        return self.latents[idx], self.text_embeddings[idx], self.text_masks[idx]


class CachedDraftPromptDataset(Dataset):
    def __init__(
        self,
        prompts: list[str],
        text_embeddings: torch.Tensor,
        text_masks: torch.Tensor,
        negative_text_embeddings: torch.Tensor,
        negative_text_masks: torch.Tensor,
    ):
        if not (
            len(prompts)
            == text_embeddings.shape[0]
            == text_masks.shape[0]
            == negative_text_embeddings.shape[0]
            == negative_text_masks.shape[0]
        ):
            raise ValueError(
                "cached draft prompts/text tensors must have the same length"
            )
        self.prompts = list(prompts)
        self.text_embeddings = text_embeddings.detach().cpu().contiguous()
        self.text_masks = text_masks.detach().cpu().bool().contiguous()
        self.negative_text_embeddings = (
            negative_text_embeddings.detach().cpu().contiguous()
        )
        self.negative_text_masks = (
            negative_text_masks.detach().cpu().bool().contiguous()
        )

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {
            "prompt": self.prompts[idx],
            "text_embeddings": self.text_embeddings[idx],
            "text_masks": self.text_masks[idx],
            "negative_text_embeddings": self.negative_text_embeddings[idx],
            "negative_text_masks": self.negative_text_masks[idx],
        }


class StatefulShuffleBatchSampler(Sampler[list[int]]):
    """Infinite shuffled batches with an exactly serializable cursor."""

    def __init__(self, dataset_size: int, batch_size: int, seed: int):
        if dataset_size <= 0 or batch_size <= 0 or batch_size > dataset_size:
            raise ValueError("invalid dataset or batch size")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.permutation = torch.empty(0, dtype=torch.int64)
        self.cursor = 0
        self.epoch = 0

    def __iter__(self):
        while True:
            if self.cursor + self.batch_size > self.permutation.numel():
                self.permutation = torch.randperm(
                    self.dataset_size, generator=self.generator
                )
                self.cursor = 0
                self.epoch += 1
            batch = self.permutation[
                self.cursor : self.cursor + self.batch_size
            ].tolist()
            self.cursor += self.batch_size
            yield batch

    def __len__(self):
        return 2**31

    def state_dict(self) -> dict:
        return {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "generator_state": self.generator.get_state(),
            "permutation": self.permutation.clone(),
            "cursor": self.cursor,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["dataset_size"] != self.dataset_size:
            raise ValueError("sampler dataset size changed")
        if state["batch_size"] != self.batch_size:
            raise ValueError("sampler batch size changed")
        permutation = state["permutation"].to(dtype=torch.int64, device="cpu")
        if permutation.numel() not in {0, self.dataset_size}:
            raise ValueError("invalid sampler permutation")
        cursor = int(state["cursor"])
        if cursor < 0 or cursor > permutation.numel():
            raise ValueError("invalid sampler cursor")
        self.generator.set_state(state["generator_state"].cpu())
        self.permutation = permutation.clone()
        self.cursor = cursor
        self.epoch = int(state["epoch"])


def _resolved_image_path(dataset: ImagePromptDataset, row: dict) -> Path:
    path = Path(row["image_path"])
    return path if path.is_absolute() else dataset.csv_path.parent / path


def sft_dataset_signature(dataset: ImagePromptDataset) -> str:
    """Content signature for captions, ordering, and every training image."""
    digest = hashlib.sha256(dataset.csv_path.read_bytes())
    for row in dataset.rows:
        path = _resolved_image_path(dataset, row).resolve()
        digest.update(str(path).encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def sft_shard_source_signature(
    dataset: ImagePromptDataset,
    indices: Iterable[int] | int,
    end: int | None = None,
) -> str:
    """Fingerprint source rows and cheap image identity for cache resumption."""
    if isinstance(indices, int):
        if end is None:
            raise ValueError("end is required when a shard start is provided")
        indices = range(indices, end)
    digest = hashlib.sha256()
    for index in indices:
        row = dataset.rows[index]
        path = _resolved_image_path(dataset, row).resolve()
        stat = path.stat()
        digest.update(str(index).encode())
        digest.update(str(path).encode())
        digest.update(row["prompt"].encode("utf-8"))
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()
