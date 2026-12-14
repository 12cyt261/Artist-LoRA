"""Compose independently trained Artist-LoRA adapters and save one PNG per seed."""

import argparse
import itertools
import re
from pathlib import Path

from utils import BLOCKS, MODEL, MODEL_REVISION, VAE, filter_lora, scale_lora


def checkpoint(value):
    path = Path(value).expanduser()
    if path.is_dir():
        path = path / "pytorch_lora_weights.safetensors"
    if not path.is_file() or path.suffix != ".safetensors":
        raise argparse.ArgumentTypeError(f"Expected a local LoRA .safetensors file at {path}")
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--output_path", type=Path, required=True, help="PNG output directory")
    for role, default in (("content", 1.0), ("style", 2.0)):
        parser.add_argument(f"--{role}_LoRA", type=checkpoint, help="Training directory or .safetensors file")
        parser.add_argument(f"--{role}_alpha", type=float, default=default, help=f"Scale (default {default})")
    parser.add_argument("--pretrained_model_name_or_path", default=MODEL)
    parser.add_argument("--pretrained_vae_model_name_or_path", default=VAE)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=0, help="First consecutive seed (default 0)")
    seeds.add_argument("--seeds", type=int, nargs="+", help="Explicit list of seeds")
    parser.add_argument("--num_images_per_prompt", type=int, help="Number of consecutive seeds (default 4)")
    args = parser.parse_args(argv)
    if not (args.content_LoRA or args.style_LoRA):
        parser.error("Provide --content_LoRA, --style_LoRA, or both")
    if args.num_inference_steps <= 0 or any(n <= 0 or n % 8 for n in (args.height, args.width)):
        parser.error("Use positive steps and image dimensions that are positive multiples of 8")
    if args.seeds is None:
        if args.num_images_per_prompt is None:
            args.num_images_per_prompt = 4
        if args.num_images_per_prompt <= 0:
            parser.error("--num_images_per_prompt must be positive")
        args.seeds = range(args.seed, args.seed + args.num_images_per_prompt)
    elif args.num_images_per_prompt not in (None, len(args.seeds)):
        parser.error("--num_images_per_prompt must match the number of explicit seeds")
    return args


def create_pipeline(args):
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline

    vae = AutoencoderKL.from_pretrained(args.pretrained_vae_model_name_or_path, torch_dtype=torch.float16)
    model = args.pretrained_model_name_or_path
    revision = MODEL_REVISION if model == MODEL else None
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model, revision=revision, vae=vae, torch_dtype=torch.float16
    ).to("cuda")
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def load_adapters(pipe, args):
    merged = {}
    for role, blocks in BLOCKS.items():
        path = getattr(args, f"{role}_LoRA")
        if path is None:
            continue
        state, _ = pipe.lora_state_dict(str(path.parent), weight_name=path.name, local_files_only=True)
        merged.update(scale_lora(filter_lora(state, blocks), getattr(args, f"{role}_alpha")))
    pipe.load_lora_into_unet(merged, None, pipe.unet)


def save_png(image, folder, stem):
    for i in itertools.count():
        path = folder / (f"{stem}_{i}.png" if i else f"{stem}.png")
        try:
            with path.open("xb") as output:
                image.save(output, format="PNG")
            return path
        except FileExistsError:
            continue


def generate(pipe, args):
    import torch

    args.output_path.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.prompt)[:72].strip("_") or "image"
    for seed in args.seeds:
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            num_images_per_prompt=1,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
        print(save_png(image, args.output_path, f"{name}_seed{seed}"))


if __name__ == "__main__":
    args = parse_args()
    pipeline = create_pipeline(args)
    load_adapters(pipeline, args)
    generate(pipeline, args)
