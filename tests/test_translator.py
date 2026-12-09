from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bot.config import BotConfig
from bot.translator import LocalCTranslate2Translator, SubwordBPE, resolve_argos_model_dir


class _FakeCT2:
    def __init__(self, out_tokens: list[str]) -> None:
        self.out_tokens = out_tokens
        self.seen_sources: list[list[str]] = []

    def translate_batch(self, source: list[list[str]], **kwargs) -> list[SimpleNamespace]:
        self.seen_sources.extend(source)
        return [SimpleNamespace(hypotheses=[self.out_tokens])]


class TestLocalTranslator(unittest.IsolatedAsyncioTestCase):
    def test_subword_bpe_encode_and_decode(self) -> None:
        bpe = SubwordBPE({("g", "a"): 0, ("ga", "t"): 1, ("gat", "o</w>"): 2, ("c", "a"): 3})
        self.assertEqual(bpe.encode("gato"), ["gato"])
        self.assertEqual(bpe.encode("casa!"), ["ca@@", "s@@", "a", "!"])
        self.assertEqual(
            SubwordBPE.decode(
                ["a", "red", "ap@@", "ple", ",", "honey", "@-@", "fried", "don", "&apos;t", "stop", "!"]
            ),
            "a red apple, honey-fried don't stop!",
        )

    def test_resolve_argos_model_dir_finds_nested_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "translate-es_en-1_9"
            (pkg / "model").mkdir(parents=True)
            (pkg / "model" / "model.bin").write_bytes(b"ct2")
            (pkg / "bpe.model").write_text("#version: 0.2\nd e</w>\n", encoding="utf-8")

            resolved = resolve_argos_model_dir(root)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertEqual(resolved[0], pkg / "model")
            self.assertEqual(resolved[1], pkg / "bpe.model")

    async def test_local_translator_translates_with_ct2_backend(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc")
        bpe = SubwordBPE({("g", "a"): 0, ("ga", "t"): 1, ("gat", "o</w>"): 2})
        fake_ct2 = _FakeCT2(["a", "cute", "cat", "on", "Mars", "."])
        translator = LocalCTranslate2Translator(cfg, translator_backend=fake_ct2, bpe=bpe)

        self.assertTrue(translator.is_available())
        result = await translator.translate_es_to_en("un gato")
        self.assertEqual(result, "a cute cat on Mars.")
        self.assertEqual(len(fake_ct2.seen_sources), 1)


if __name__ == "__main__":
    unittest.main()
