#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted for single-reference Artist-LoRA training on SDXL.

import argparse
import json
import math
from pathlib import Path

from utils import BLOCKS, MODEL, MODEL_REVISION, VAE, get_target_modules

PROMPTS = {"content": "A <v>", "style": "An image in the style of <s>"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def single_reference(path):
    """Resolve exactly one image. Extra metadata files are harmless."""
    path = Path(path).expanduser()
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        return path
    if not path.is_dir():
        raise ValueError(f"Expected a reference image or directory, got {path}")
    images = [p for p in path.iterdir()
              if not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS and p.is_file()]
    if len(images) != 1:
        raise ValueError(f"Expected exactly one reference image in {path}, found {len(images)}")
    return images[0]


def parse_args(role, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Train a single-reference Artist-LoRA {role} adapter",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--instance_data_dir", type=Path, required=True, help="One image or its directory")
    parser.add_argument("--instance_prompt", default=PROMPTS[role], help="Training prompt")
    parser.add_argument("--output_dir", type=Path, required=True, help="Adapter destination")
    parser.add_argument("--pretrained_model_name_or_path", default=MODEL)
    parser.add_argument("--pretrained_vae_model_name_or_path", default=VAE)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--center_crop", action="store_true", default=True, help="Always applied")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--max_train_steps", type=int, default=1000)
    parser.add_argument("--checkpointing_steps", type=int, default=0, help="Save adapter every N steps, 0 disables")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Independent draws of the same image")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument("--lr_scheduler", default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-4)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="fp16")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow_tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--report_to", default="none", choices=["none", "tensorboard", "wandb"])
    parser.add_argument("--objective_role", choices=[role], default=role)
    if role == "content":
        parser.add_argument("--content_gamma", type=float, default=0.2)
    else:
        parser.add_argument("--lambda_kde", type=float, default=4e-4)
        parser.add_argument("--lambda_reconstruction", type=float, default=1.5e-3)
        parser.add_argument("--kde_bins", type=int, default=400)
        parser.add_argument("--kde_sharpness", type=float, default=20.0)
        parser.add_argument("--kde_eta", type=float, default=1.0)
        parser.add_argument("--kde_epsilon", type=float, default=1e-6)
        parser.add_argument("--bandwidth_floor", type=float, default=1e-4)
    args = parser.parse_args(argv)
    if min(args.rank, args.train_batch_size, args.max_train_steps,
           args.gradient_accumulation_steps, args.resolution) < 1 or args.resolution % 8:
        parser.error("Use positive sizes and steps, with resolution a multiple of 8")
    if args.checkpointing_steps < 0 or args.lr_warmup_steps < 0:
        parser.error("Checkpoint and warmup intervals must be nonnegative")
    if any(isinstance(v, float) and not math.isfinite(v) for v in vars(args).values()):
        parser.error("All numeric settings must be finite")
    if role == "style" and (args.kde_bins < 2 or min(
            args.kde_eta, args.kde_sharpness, args.kde_epsilon, args.bandwidth_floor) <= 0):
        parser.error("KDE needs at least two bins and positive kernel parameters")
    return args


def preprocess(path, resolution):
    from PIL import Image, ImageOps
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    with Image.open(path) as image:
        return transform(ImageOps.exif_transpose(image).convert("RGB"))


def encode_prompt(args, device, dtype, model_kwargs):
    import torch
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    model = args.pretrained_model_name_or_path
    hidden = []
    for suffix, encoder_cls in (("", CLIPTextModel), ("_2", CLIPTextModelWithProjection)):
        tokenizer = AutoTokenizer.from_pretrained(
            model, subfolder=f"tokenizer{suffix}", use_fast=False, **model_kwargs
        )
        encoder = encoder_cls.from_pretrained(
            model, subfolder=f"text_encoder{suffix}", torch_dtype=dtype, **model_kwargs
        ).requires_grad_(False).eval().to(device)
        ids = tokenizer(args.instance_prompt, padding="max_length", truncation=True,
                        max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
        output = encoder(ids.to(device), output_hidden_states=True)
        hidden.append(output.hidden_states[-2])
        del encoder
    batch, size = args.train_batch_size, args.resolution
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=device, dtype=dtype)
    return torch.cat(hidden, dim=-1).repeat(batch, 1, 1), {
        "text_embeds": output.text_embeds.repeat(batch, 1),
        "time_ids": time_ids.repeat(batch, 1),
    }


def attach_adapters(unet, rank):
    from diffusers.models.lora import LoRALinearLayer

    targets = get_target_modules(unet)
    for blocks in BLOCKS.values():
        for block in blocks:
            if not any(name.startswith(block.removeprefix("unet.") + ".") for name in targets):
                raise ValueError(f"Missing SDXL attention block {block}")
    params = []
    for name in targets:
        projection = unet.get_submodule(name)
        adapter = LoRALinearLayer(projection.in_features, projection.out_features, rank=rank)
        projection.set_lora_layer(adapter)
        params.extend(adapter.parameters())
    return params


def save_adapter(accelerator, unet, directory):
    from diffusers import StableDiffusionXLPipeline
    from diffusers.training_utils import unet_lora_state_dict

    if accelerator.is_main_process:
        weights = unet_lora_state_dict(accelerator.unwrap_model(unet))
        if not weights:
            raise RuntimeError("No trained LoRA tensors to save")
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(directory), unet_lora_layers=weights, safe_serialization=True
        )
    accelerator.wait_for_everyone()


def main(args):
    reference = single_reference(args.instance_data_dir)
    pixels = preprocess(reference, args.resolution)

    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from diffusers.utils import USE_PEFT_BACKEND
    from tqdm.auto import tqdm

    from loss import objective

    if USE_PEFT_BACKEND:
        raise RuntimeError("This release uses native Diffusers LoRA layers. Install requirements.txt.")
    if not torch.cuda.is_available():
        raise RuntimeError("SDXL training requires CUDA")
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision, gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=None if args.report_to == "none" else args.report_to, project_dir=str(args.output_dir),
    )
    set_seed(args.seed)
    device = accelerator.device
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32}[args.mixed_precision]
    model = args.pretrained_model_name_or_path
    model_kwargs = {"revision": MODEL_REVISION} if model == MODEL else {}
    scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler", **model_kwargs)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("Artist-LoRA requires an epsilon-prediction checkpoint")
    prompt, conditions = encode_prompt(args, device, dtype, model_kwargs)
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_vae_model_name_or_path, torch_dtype=torch.float32,
    ).requires_grad_(False).eval().to(device)
    unet = UNet2DConditionModel.from_pretrained(
        model, subfolder="unet", torch_dtype=dtype, **model_kwargs
    ).requires_grad_(False).to(device)
    if args.enable_xformers_memory_efficient_attention:
        unet.enable_xformers_memory_efficient_attention()
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    params = attach_adapters(unet, args.rank)
    unet.train()
    optimizer_cls = torch.optim.AdamW
    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    lr = args.learning_rate
    if args.scale_lr:
        lr *= args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
    optimizer = optimizer_cls(params, lr=lr, betas=(args.adam_beta1, args.adam_beta2),
                              weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)
    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                                 num_warmup_steps=args.lr_warmup_steps,
                                 num_training_steps=args.max_train_steps)
    unet, optimizer = accelerator.prepare(unet, optimizer)
    pixels = pixels.unsqueeze(0).repeat(args.train_batch_size, 1, 1, 1).to(device)
    # The same image is reused, but latent, noise and timestep are resampled on each draw.
    if accelerator.num_processes > 1:
        set_seed(args.seed, device_specific=True)
    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(model_revision=model_kwargs.get("revision"), effective_learning_rate=lr,
                      beta_schedule=scheduler.config.beta_schedule)
        (args.output_dir / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(f"Training {args.objective_role} adapter from {reference} "
              f"with {sum(p.numel() for p in params):,} trainable parameters")
    if args.report_to != "none":
        accelerator.init_trackers("artist-lora")
    step = 0
    progress = tqdm(total=args.max_train_steps, disable=not accelerator.is_local_main_process)
    while step < args.max_train_steps:
        with accelerator.accumulate(unet):
            clean = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(clean)
            t = torch.randint(scheduler.config.num_train_timesteps, (len(clean),), device=device)
            noisy = scheduler.add_noise(clean, noise, t)
            pred = unet(noisy, t, prompt, added_cond_kwargs=conditions).sample
            loss, metrics = objective(pred, noise, clean, noisy, scheduler, t, args)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
        if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
            continue
        lr_scheduler.step()
        step += 1
        metrics.update(loss=loss.item(), lr=lr_scheduler.get_last_lr()[0])
        progress.update()
        progress.set_postfix(loss=f"{metrics['loss']:.5f}")
        if args.report_to != "none":
            accelerator.log(metrics, step=step)
        if args.checkpointing_steps and step % args.checkpointing_steps == 0:
            save_adapter(accelerator, unet, args.output_dir / f"checkpoint-{step}")
    progress.close()
    save_adapter(accelerator, unet, args.output_dir)
    accelerator.end_training()
