# Artist-LoRA

Train a content adapter from a single subject image and a style adapter from a
single style reference. Combine them at inference to render the subject in the
reference style. Each adapter can be reused with different partners.

## Setup

Use Linux, Python 3.10 or 3.11 and a CUDA-enabled NVIDIA GPU. Run the following
commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on CPU without downloading SDXL. The training and generation
commands below load [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [SDXL FP16-compatible VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)
on first use. For offline runs, pass the two local model directories via
`--pretrained_model_name_or_path` and `--pretrained_vae_model_name_or_path`
to **both** training and inference. Use the SDXL pipeline directory containing
`model_index.json` and the separate VAE directory containing `config.json`.

The pinned Diffusers and PEFT versions use native Diffusers LoRA layers.
Changing the backend can change the checkpoint key format. The default optimizer
is PyTorch AdamW. The optional `--use_8bit_adam` flag requires bitsandbytes.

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

Each directory receives `pytorch_lora_weights.safetensors` and
`training_config.json`. For a short pipeline check, add `--max_train_steps 2`
to both commands and use separate temporary output directories. For periodic
adapter snapshots, set e.g. `--checkpointing_steps 250`. These snapshots contain
the LoRA weights only.

## Compose and generate

```bash
python inference.py \
  --content_LoRA outputs/content \
  --style_LoRA outputs/style \
  --prompt 'A <v> robot in the style of <s>' \
  --content_alpha 1 --style_alpha 2 \
  --seeds 606 607 2603 2689 \
  --output_path outputs/images
```

Replace `robot` with the subject class, or use the generic prompt
`A <v> in the style of <s>`. Each adapter argument accepts a training directory
or its local `.safetensors` file. Omit one adapter to use the other on its own.
The script writes one PNG per seed and preserves existing images. Instead of
`--seeds`, use `--seed 42 --num_images_per_prompt 2` to generate seeds 42
and 43. The default seeds are 0 through 3.

## Training and inference settings

| Setting | Default |
| --- | --- |
| Reference preprocessing | RGB, resize shorter side to 1024, center crop to 1024 × 1024 |
| Trainable parameters | Rank-64 LoRA on the Q, K, V and output projections in two SDXL U-Net attention blocks |
| Frozen parameters | Base U-Net, both text encoders and VAE |
| Training per reference | 1,000 optimizer steps, batch size 1, seed 0, gradient checkpointing |
| Optimizer | AdamW, constant learning rate 5e-5, betas (0.9, 0.999), weight decay 1e-4 |
| Precision | FP16 backbone, FP32 VAE encoding, LoRA parameters and loss computation |
| Generation | Euler, 30 steps, CFG 5, 1024 × 1024, empty negative prompt |
| Composition | Content scale 1, style scale 2 |

Each training run fits both `unet.up_blocks.0.attentions.0` and
`unet.up_blocks.0.attentions.1`. At generation time, the first block comes from
the content adapter and the second from the style adapter. Each scale multiplies
the up-projection once so the update is proportional to the requested scale.

The trainer adapts the Hugging Face Diffusers SDXL DreamBooth training example.
The attention-block selection follows [B-LoRA](https://github.com/yardenfren1996/B-LoRA).

## Datasets

- Content images: DreamBooth dataset.
- Style images: StyleDrop dataset.
