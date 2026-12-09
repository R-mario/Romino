from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bot.config import BotConfig
from bot.image_gen import StableDiffusionCpp, prepare_image_prompt


class TestStableDiffusionCpp(unittest.IsolatedAsyncioTestCase):
    def test_prepare_image_prompt_cleans_urls_mentions_markdown_and_emojis(self) -> None:
        raw = "@romino_bot **Un gato** astronauta 🚀 en https://example.com con gafas"
        cleaned = prepare_image_prompt(raw, max_chars=200)
        self.assertNotIn("@romino_bot", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("🚀", cleaned)
        self.assertIn("Un gato astronauta", cleaned)

    def test_is_available_checks_binary_model_and_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd_bin = Path(tmp) / "sd-cli"
            model_file = Path(tmp) / "sd_turbo.gguf"
            sd_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            model_file.write_bytes(b"gguf")

            cfg = BotConfig(
                telegram_bot_token="123:abc",
                image_gen_enabled=True,
                sd_bin=str(sd_bin),
                sd_model_path=str(model_file),
            )
            gen = StableDiffusionCpp(cfg)
            self.assertTrue(gen.is_available())

            cfg.image_gen_enabled = False
            self.assertFalse(gen.is_available())

    async def test_generate_png_invokes_sd_cli_and_keepalive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd_bin = Path(tmp) / "sd-cli"
            model_file = Path(tmp) / "sd_turbo.gguf"
            taesd_file = Path(tmp) / "taesd.safetensors"
            sd_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            model_file.write_bytes(b"gguf")
            taesd_file.write_bytes(b"taesd")

            cfg = BotConfig(
                telegram_bot_token="123:abc",
                image_gen_enabled=True,
                sd_bin=str(sd_bin),
                sd_model_path=str(model_file),
                sd_taesd_path=str(taesd_file),
                sd_width=384,
                sd_height=384,
                sd_steps=3,
                sd_threads=8,
            )
            gen = StableDiffusionCpp(cfg)
            captured_cmds: list[list[str]] = []
            progress_ticks = 0

            async def on_progress() -> None:
                nonlocal progress_ticks
                progress_ticks += 1

            async def fake_run(cmd: list[str], timeout: float) -> tuple[int, str]:
                captured_cmds.append(cmd)
                await asyncio.sleep(0)
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"\x89PNG_FAKE_IMAGE")
                return (0, "")

            with patch.object(gen, "_run_process", side_effect=fake_run):
                png, seed = await gen.generate_png(
                    "a cute cat on Mars", seed=42, on_progress=on_progress
                )

            self.assertEqual(png, b"\x89PNG_FAKE_IMAGE")
            self.assertEqual(seed, 42)
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertIn("--steps", cmd)
            self.assertIn("3", cmd)
            self.assertIn("euler_a", cmd)
            self.assertIn("sgm_uniform", cmd)
            self.assertIn("--taesd", cmd)
            self.assertNotIn("--vae-tiling", cmd)
            self.assertIn("384", cmd)
            self.assertGreaterEqual(progress_ticks, 1)


if __name__ == "__main__":
    unittest.main()
