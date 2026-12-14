"""Check native Diffusers LoRA attachment and saving on a tiny CPU model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from diffusers.models.lora import LoRACompatibleLinear
from safetensors.torch import load_file
from torch import nn

from train import attach_adapters, save_adapter
from utils import BLOCKS, filter_lora


class AdapterTests(unittest.TestCase):
    def test_only_target_projections_train_and_round_trip(self):
        unet = nn.Module()
        block = nn.Module()
        unet.up_blocks = nn.ModuleList([block])
        block.attentions = nn.ModuleList()
        unet.attn_processors = {}
        for i in range(3):
            layer = nn.Module()
            layer.to_q = LoRACompatibleLinear(4, 4)
            layer.to_k = LoRACompatibleLinear(4, 4)
            layer.to_v = LoRACompatibleLinear(4, 4)
            layer.to_out = nn.ModuleList([LoRACompatibleLinear(4, 4)])
            block.attentions.append(layer)
            unet.attn_processors[f"up_blocks.0.attentions.{i}.processor"] = None
        unet.requires_grad_(False)
        params = attach_adapters(unet, rank=2)
        self.assertEqual(len(params), 2 * 4 * 2)
        self.assertEqual(set(params), {p for p in unet.parameters() if p.requires_grad})
        self.assertIsNone(block.attentions[2].to_q.lora_layer)
        accelerator = SimpleNamespace(is_main_process=True, unwrap_model=lambda m: m,
                                      wait_for_everyone=Mock())
        with TemporaryDirectory() as folder:
            save_adapter(accelerator, unet, folder)
            state = load_file(Path(folder) / "pytorch_lora_weights.safetensors")
        for i, role in enumerate(("content", "style")):
            selected = filter_lora(state, BLOCKS[role])
            self.assertEqual(len(selected), 8)
            key = f"unet.up_blocks.0.attentions.{i}.to_q.lora.down.weight"
            torch.testing.assert_close(selected[key], block.attentions[i].to_q.lora_layer.down.weight)
