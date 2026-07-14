# Krea 2 Character Training

Krea 2 - an image generation model from [Krea AI](https://www.krea.ai/).

This repository is a fork of
[krea-ai/krea-2](https://github.com/krea-ai/krea-2), focused on fast character
LoRA training with SFT and DRaFT-K.

## Character training

Install the training dependencies and point `OSS_RAW` at the Krea 2 RAW
checkpoint:

```bash
uv sync --extra train --extra face-reward
export OSS_RAW=/models/krea2-raw.safetensors
export DEEPINFRA_KEY=your_key

uv run --extra train --extra face-reward train_face.py IMAGES \
  --output-dir runs/my_character --trigger-word optional_token
```

`IMAGES` is searched recursively for JPG, PNG, WebP, BMP, or AVIF files. The
trigger word is optional. Missing antelopev2 face models are downloaded
automatically. Training defaults to 500 SFT updates followed by 60 QKVO-only
DRaFT-LV updates.

### Dataset formats

Automatic mode captions the image folder and creates 64 DRaFT prompts. For
offline training, captions use an `image_path,prompt` CSV:

```csv
image_path,prompt
images/01.jpg,A woman standing in a softly lit studio.
```

Relative image paths are resolved from the CSV location. Alternatively, place
a one-line caption beside every image (`01.jpg` and `01.txt`). DRaFT prompt
files contain one prompt per line.

Ready-made prompt files are included for
[women](prompts/draft_woman.txt) and [men](prompts/draft_man.txt).

### Training without DeepInfra

Provide local captions and prompts to bypass both DeepInfra stages:

```bash
uv run --extra train --extra face-reward train_face.py IMAGES \
  --output-dir runs/my_character \
  --captions /path/to/captions.csv \
  --draft-prompts prompts/draft_woman.txt
```

For a custom differentiable reward, use `main.py`. Individual SFT, DRaFT-K,
and flow objectives are available through `scripts/train.py`.

### ComfyUI conversion

```bash
uv run scripts/convert_lora_to_comfyui.py \
  runs/my_character/draft/lora_latest.safetensors \
  runs/my_character/comfyui_lora.safetensors
```

## Setup

For a complete development environment:

```bash
uv sync --extra train --extra face-reward --extra dev
```

PyTorch and torchvision intentionally have no version constraints. Download
Krea 2 RAW and Turbo from Hugging Face and set their paths as needed:

```bash
export OSS_RAW=/models/krea2-raw.safetensors
export OSS_TURBO=/models/krea2-turbo.safetensors
```

## Large-scale cached SFT

Large datasets can be preprocessed into sharded BF16 VAE latents and packed
Qwen3-VL text embeddings. `cc12m-realistic` reads image paths from `local_path`
and captions from `caption_llava_short` by default. The 42,320-row realistic
subset is assigned to the closest of four aspect ratios using symmetric
log-aspect distance, then resized without stretching and center-cropped:

- 1:1 at 512x512
- 2:3 at 512x768
- 3:2 at 768x512
- 16:9 at 768x432

The data is 65.4% landscape with a median aspect ratio of 1.498. Among the
tested fourth buckets, 16:9 minimized both mean crop loss and 95th-percentile
crop loss. Cache shards contain only one resolution.

Precompute with all six local GPUs. Shards are atomic and matching completed
shards are skipped when the command is restarted:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/cache_sft_dataset.py \
  --csv /home/gpuhead-2/cc12m/photography.csv \
  --dataset-format cc12m-realistic \
  --caption-column caption_llava_short \
  --output-dir /home/gpuhead-2/cc12m/krea2_sft_cache_multires_short \
  --aspect-buckets --shard-size 128 --batch-size 1 --num-workers 4
```

Launch DDP training with `torchrun`. `--batch-size` is per GPU; this command
uses a global batch of six. The sampler keeps every DDP update at one resolution
on all ranks and pads each bucket independently, adding 16 deterministic samples
so every rank performs the same 7,056 updates.

```bash
export OSS_RAW=/home/gpuhead-2/krea2-raw.safetensors
uv run --extra train torchrun --standalone --nproc_per_node=6 scripts/train.py \
  --objective sft \
  --cache-dir /home/gpuhead-2/cc12m/krea2_sft_cache_multires_short \
  --epochs 1 --batch-size 1 \
  --rank 64 --lora-alpha 64 --lora-target all --lr 5e-5 \
  --checkpoint oss_raw --quantization-type rowwise --compile-mode none \
  --seed 42 --num-workers 2 --save-every 1000 \
  --save-training-state \
    runs/cc12m-realistic-r64-lr5e-5/training_state.pt \
  --skip-final-sample \
  --output-dir runs/cc12m-realistic-r64-lr5e-5
```

`--compile-mode none` is intentional on the six local RTX 4090 GPUs. With the
installed PyTorch build, compiled blocks are incompatible with activation
checkpoint recomputation, while disabling checkpointing exceeds 24 GiB at the
3:2 and 2:3 resolutions.

### Completed CC12M realistic run

The local six-GPU run completed one epoch on all 42,320 rows. Bucket-wise DDP
padding added 16 deterministic repeats, for 7,056 optimizer updates at global
batch size six. The final run used rank/alpha 64, all LoRA linears, and learning
rate `5e-5`.

No trigger word was used. The adapter metadata contains an empty
`trigger_word`, and inference prompts should be ordinary natural-language
descriptions without a special token.

Run artifacts:

- Final training LoRA:
  `runs/cc12m-realistic-r64-lr5e-5/lora_step_007056.safetensors`
- Latest training LoRA:
  `runs/cc12m-realistic-r64-lr5e-5/lora_latest.safetensors`
- Exact optimizer/RNG/sampler resume state:
  `runs/cc12m-realistic-r64-lr5e-5/training_state.pt`
- Training metrics:
  `runs/cc12m-realistic-r64-lr5e-5/training_summary.json`
- Disk cache manifest:
  `/home/gpuhead-2/cc12m/krea2_sft_cache_multires_short/manifest.json`

The final adapter contains 224 rank-64 LoRA modules and strictly reloads into
the row-wise INT8 raw model. Convert it for ComfyUI with:

```bash
uv run scripts/convert_lora_to_comfyui.py \
  runs/cc12m-realistic-r64-lr5e-5/lora_latest.safetensors \
  runs/cc12m-realistic-r64-lr5e-5/comfyui_lora.safetensors
```

The completed conversion is a 410 MiB BF16 file with the effective LoRA scale
folded into `lora_B`:
`runs/cc12m-realistic-r64-lr5e-5/comfyui_lora.safetensors`.

## DINOv3 patch-and-global GAN fine-tuning

`scripts/train_gan.py` adversarially fine-tunes the realistic rank-64 adapter.
Real examples are the cached posterior modes decoded back through the VAE, so
the discriminator compares generated images against `decode(encode(real))`
instead of learning a VAE reconstruction shortcut. Generated examples start
from pure Gaussian noise.

The discriminator preserves each native aspect ratio and classifies every
DINOv3 H+/16 patch while a second head classifies the final CLS token for
global structure. Its frozen prefix is BF16; the last block, final norm, and
both spectral-normalized heads have FP32 master weights and BF16 computation.
Patch and global hinge losses are equally weighted by default and averaged to
preserve the previous adversarial-loss scale. Training also uses DiffAugment,
discriminator TTUR, gradient clipping, a generator update every five
discriminator updates, and normalized L2-SP against the starting SFT adapter.

The default learning rates are `5e-5` for the generator LoRA, `5e-6` for the
pretrained DINOv3 tail, and `2e-4` for the randomly initialized patch and CLS
heads. The heads therefore adapt quickly while the pretrained representation
moves more carefully; the discriminator still receives five updates per
generator update.

Every sample draws its own shifted-time terminal boundary. The first 17 calls
of the 20-step trajectory are detached, and gradients recurse through the last
three conditional CFG calls. The unconditional CFG branch remains detached.

Run the 100-step six-GPU pilot:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/train_gan.py \
  --train-steps 100 \
  --output-dir runs/diffusiongan-pilot
```

Pretrain both real/generated heads on the cached 500 image pairs. Early stopping
requires combined balanced accuracy of at least `0.75`, each branch at least
`0.70`, positive separation in both heads, and at most a `0.05` difference
between real and fake accuracy for two consecutive validations:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/pretrain_gan_discriminator.py \
  --manifest ~/cc12m/dinov3_gan_pairs_500 \
  --output-dir runs/diffusiongan-d-pretrain-patch-cls
```

To start from that binary real/generated pretraining run, pass its
trainable safetensors checkpoint with `--discriminator-init`. The loader
strictly checks every trainable DINO tail, norm, head, and spectral-normalization
buffer, and rejects checkpoints trained with a different unfrozen-block count.
Legacy v1 patch-only checkpoints remain accepted and initialize the CLS head
from the patch-head state:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/train_gan.py \
  --discriminator-init \
    runs/diffusiongan-d-pretrain-patch-cls/discriminator_pretrained_target.safetensors \
  --train-steps 100 \
  --output-dir runs/diffusiongan-pilot
```

Run one complete cached-dataset epoch after the pilot succeeds:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/train_gan.py \
  --epochs 1 \
  --discriminator-init \
    runs/diffusiongan-d-pretrain-patch-cls/discriminator_pretrained_target.safetensors \
  --validation-size 18 \
  --validation-every 100 \
  --save-every 200 \
  --keep-checkpoints 10 \
  --output-dir runs/diffusiongan-cc12m-full
```

Rank zero logs scalars and a fixed 18-image validation table to
`konakona/diffusiongan`. `WANDB_KEY` is read from `.env` and mapped to W&B's
standard API-key variable without printing it. Numbered LoRA, discriminator,
and exact resume-state bundles are written atomically; once there are more
than ten bundles, the oldest complete bundle is removed. Resume with:

```bash
uv run --extra train torchrun --standalone --nproc_per_node=6 \
  scripts/train_gan.py \
  --train-steps 1000 \
  --resume-training-state \
    runs/diffusiongan-cc12m-full/training_state_latest.pt \
  --output-dir runs/diffusiongan-cc12m-full
```

## License

The source code in this repository is released under Apache-2.0. The Krea 2
model weights are governed separately by the
[Krea 2 Community License Agreement](https://www.krea.ai/krea-2-licensing).
See [`NOTICE`](NOTICE) for third-party notices and licensing distinctions.

The bundled InsightFace model weights also have separate usage terms; review
their license before commercial use.

## Citation

```bibtex
@misc{krea-2-2026,
  author={Sangwu Lee, Erwann Millon, Le Zhuo, Matthew Newton, Andrei Filatov,
          Abhinay Devarinti, Dazhi Zhong, Avram Djordjevic, Gabriel Menezes,
          Will Beddow, Titus Ebbecke, Mihai Petrescu, Owen Fahey, Gian Saß,
          Felix Gil, Victor Perez},
  title={{Krea 2}},
  year={2026},
  howpublished={\url{https://www.krea.ai/blog/krea-2-technical-report}},
}
```

Thanks to [Krea AI](https://www.krea.ai/) and the
[krea-ai/krea-2](https://github.com/krea-ai/krea-2) contributors for creating
and releasing the model.
