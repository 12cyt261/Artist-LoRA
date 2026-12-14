"""CPU-only CLI and composition checks, without SDXL weights or network access."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inference import create_pipeline, generate, load_adapters, parse_args
from utils import BLOCKS, filter_lora, scale_lora


def pair(block, value=3):
    prefix = f"unet.up_blocks.0.attentions.{block}.transformer_blocks.0.attn1.to_q.lora"
    return {f"{prefix}.up.weight": value, f"{prefix}.down.weight": 2}


class InferenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "output"
        self.content = self.root / "pytorch_lora_weights.safetensors"
        self.style = self.root / "style.safetensors"
        self.content.touch()
        self.style.touch()
        self.common = ["--prompt", "A <v> robot / test", "--output_path", str(self.output)]

    def test_select_and_scale(self):
        args = parse_args(self.common + ["--content_LoRA", str(self.root), "--style_LoRA", str(self.style)])
        self.assertEqual(args.content_LoRA, self.content)
        self.assertEqual(args.style_LoRA, self.style)
        pipe = Mock()
        pipe.lora_state_dict.side_effect = [(pair(0) | pair(1, 99), None), (pair(0, 99) | pair(1), None)]
        load_adapters(pipe, args)
        pipe.load_lora_into_unet.assert_called_once_with(pair(0) | pair(1, 6), None, pipe.unet)
        pipe.lora_state_dict.assert_called_with(str(self.root), weight_name=self.style.name, local_files_only=True)
        for scale in (0, 0.5, 1, 2, 3):
            self.assertEqual(scale_lora(pair(0), scale), pair(0, 3 * scale))

    def test_reject_missing_or_incomplete_block(self):
        for state in ({}, pair(11), dict([next(iter(pair(1).items()))])):
            with self.assertRaises(ValueError):
                filter_lora(state, BLOCKS["style"])

    def test_explicit_seeds_and_single_adapter(self):
        args = parse_args(self.common + ["--style_LoRA", str(self.style), "--seeds", "606", "2603"])
        self.assertEqual(args.seeds, [606, 2603])
        pipe = Mock()
        pipe.lora_state_dict.return_value = (pair(0) | pair(1), None)
        load_adapters(pipe, args)
        pipe.load_lora_into_unet.assert_called_once_with(pair(1, 6), None, pipe.unet)

    def test_counts_and_paths(self):
        content = self.common + ["--content_LoRA", str(self.root)]
        self.assertEqual(list(parse_args(content).seeds), [0, 1, 2, 3])
        args = parse_args(content + ["--seed", "8", "--num_images_per_prompt", "2"])
        pipe = Mock()
        image = Mock()
        image.save.side_effect = lambda stream, format: stream.write(format.encode())
        pipe.return_value = SimpleNamespace(images=[image])
        torch = Mock()
        torch.Generator.return_value.manual_seed.side_effect = lambda seed: seed
        with patch.dict(sys.modules, {"torch": torch}), redirect_stdout(io.StringIO()):
            generate(pipe, args)
            self.assertEqual(len(list(self.output.glob("*.png"))), 2)
            generate(pipe, args)
        self.assertEqual(len(list(self.output.glob("*.png"))), 4)
        self.assertEqual([call.kwargs["generator"] for call in pipe.call_args_list], [8, 9, 8, 9])
        pipe.assert_called_with(prompt=args.prompt, negative_prompt="", width=1024, height=1024,
                                num_inference_steps=30, guidance_scale=5, num_images_per_prompt=1, generator=9)

    def test_local_models_and_euler(self):
        args = parse_args(self.common + ["--style_LoRA", str(self.style),
                                         "--pretrained_model_name_or_path", "local-sdxl",
                                         "--pretrained_vae_model_name_or_path", "local-vae"])
        diffusers = Mock()
        torch = Mock()
        with patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}):
            pipe = create_pipeline(args)
        diffusers.AutoencoderKL.from_pretrained.assert_called_once_with("local-vae", torch_dtype=torch.float16)
        diffusers.StableDiffusionXLPipeline.from_pretrained.assert_called_once_with(
            "local-sdxl", revision=None, vae=diffusers.AutoencoderKL.from_pretrained.return_value,
            torch_dtype=torch.float16,
        )
        self.assertIs(pipe.scheduler, diffusers.EulerDiscreteScheduler.from_config.return_value)

    def test_invalid_arguments(self):
        content = ["--content_LoRA", str(self.root)]
        for flags in ([], ["--style_LoRA", str(self.root / "missing")],
                      content + ["--num_images_per_prompt", "0"],
                      content + ["--seeds", "1", "2", "--num_images_per_prompt", "3"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(self.common + flags)
