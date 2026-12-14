"""Block selection and scaling for native Diffusers LoRA checkpoints."""

import math

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
VAE = "madebyollin/sdxl-vae-fp16-fix"


BLOCKS = {
    "content": ["unet.up_blocks.0.attentions.0"],
    "style": ["unet.up_blocks.0.attentions.1"],
}


def is_belong_to_blocks(key, blocks):
    return any(key.startswith(block + ".") for block in blocks)


def filter_lora(state_dict, blocks_):
    """Extract complete projection pairs for the requested attention blocks."""
    selected = {k: v for k, v in state_dict.items() if is_belong_to_blocks(k, blocks_)}
    if not selected:
        raise ValueError(f"No LoRA weights found for {blocks_}")
    up = {key.removesuffix(".up.weight") for key in selected if key.endswith(".up.weight")}
    down = {key.removesuffix(".down.weight") for key in selected if key.endswith(".down.weight")}
    if not up or up != down or len(selected) != 2 * len(up):
        raise ValueError(f"Expected matched Diffusers up/down weight pairs for {blocks_}")
    return selected


def scale_lora(state_dict, alpha):
    """Apply alpha once to the update (alpha * up) @ down."""
    if not math.isfinite(alpha):
        raise ValueError("LoRA scale must be finite")
    return {k: v * alpha if k.endswith(".up.weight") else v for k, v in state_dict.items()}


def get_target_modules(unet, blocks=None):
    if not blocks:
        blocks = [b.removeprefix("unet.") for group in BLOCKS.values() for b in group]
    attns = [
        name.rsplit(".", 1)[0] for name in unet.attn_processors
        if is_belong_to_blocks(name, blocks)
    ]
    return [f"{attn}.{mat}" for attn in attns for mat in ("to_q", "to_k", "to_v", "to_out.0")]
