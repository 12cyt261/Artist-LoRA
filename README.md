# Artist-LoRA

Train a content adapter from a single subject image and a style adapter from a
single style reference. Combine them at inference to render the subject in the
reference style. Each adapter can be reused with different partners.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The training and generation
commands below load [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [SDXL FP16-compatible VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)
on first use. For offline runs, pass the two local model directories via
`--pretrained_model_name_or_path` and `--pretrained_vae_model_name_or_path`
to **both** training and inference. 

## Train two adapters

Put your files at `data/subject.jpg` and `data/style.jpg`, or replace the paths
below. Each command accepts an image file or a directory holding exactly one
visible image. A directory with zero or multiple images is rejected before
model loading. Keep the two output directories separate.

```bash
python train_dreambooth_artist_lora_sdxl_content.py \
  --instance_data_dir data/subject.jpg \
  --instance_prompt 'A <v>' \
  --output_dir outputs/content

python train_dreambooth_artist_lora_sdxl_style.py \
  --instance_data_dir data/style.jpg \
  --instance_prompt 'An image in the style of <s>' \
  --output_dir outputs/style
```

## Compose and generate

```bash
python inference.py \
  --content_LoRA outputs/content \
  --style_LoRA outputs/style \
  --prompt 'A <v> in the style of <s>' \
  --content_alpha 1 --style_alpha 2 \
  --output_path outputs/images
```

## Training and inference settings

| Setting | Default |
| --- | --- |
| Reference preprocessing | RGB, resize shorter side to 1024, center crop to 1024 × 1024 |
| Trainable parameters | Rank-64 LoRA on the Q, K, V and output projections in two SDXL U-Net attention blocks |
| Training per reference | 1,000 optimizer steps, batch size 1, gradient checkpointing |
| Optimizer | AdamW, constant learning rate 5e-5, betas (0.9, 0.999), weight decay 1e-4 |
| Composition | Content scale 1, style scale 2 |

## Datasets

- Content images: DreamBooth dataset.
- Style images: StyleDrop dataset.
