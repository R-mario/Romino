from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from bot.config import BotConfig

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[¿¡])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]])")
_APOSTROPHE_RE = re.compile(r"\s*'\s*([A-Za-z]+)")
_SPACES_RE = re.compile(r"\s+")


class SubwordBPE:
    """Codificador/decodificador Subword-NMT BPE (#version: 0.2) en Python puro."""

    def __init__(self, bpe_ranks: dict[tuple[str, str], int]) -> None:
        self._ranks = bpe_ranks
        self._encode_word_cached = lru_cache(maxsize=4096)(self._encode_word)

    @classmethod
    def from_file(cls, path: Path) -> SubwordBPE:
        ranks: dict[tuple[str, str], int] = {}
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) == 2:
                    ranks[(parts[0], parts[1])] = idx
        return cls(ranks)

    def _encode_word(self, word: str) -> tuple[str, ...]:
        if len(word) <= 1:
            return (word,)
        symbols = list(word[:-1]) + [word[-1] + "</w>"]
        while len(symbols) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**9
            for a, b in zip(symbols, symbols[1:]):
                r = self._ranks.get((a, b))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        if symbols[-1].endswith("</w>"):
            symbols[-1] = symbols[-1][:-4]
        out = [s + "@@" if i < len(symbols) - 1 else s for i, s in enumerate(symbols) if s]
        return tuple(out) if out else (word,)

    def encode(self, text: str) -> list[str]:
        tokens: list[str] = []
        for piece in _TOKEN_RE.findall(text):
            tokens.extend(self._encode_word_cached(piece))
        return tokens

    @staticmethod
    def decode(tokens: list[str]) -> str:
        joined = " ".join(tokens).replace("@@ ", "").replace("@@", "")
        joined = joined.replace(" @-@ ", "-").replace("@-@", "-")
        joined = html.unescape(joined)
        joined = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined)
        joined = _SPACE_AFTER_OPEN_RE.sub(r"\1", joined)
        joined = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", joined)
        joined = _APOSTROPHE_RE.sub(r"'\1", joined)
        return _SPACES_RE.sub(" ", joined).strip()


def resolve_argos_model_dir(base_dir: Path) -> tuple[Path, Path] | None:
    """Devuelve (model_dir, bpe_path) si existe un paquete Argos/CTranslate2 válido."""
    expanded = base_dir.expanduser()
    candidates = [expanded]
    if expanded.is_dir():
        candidates.extend(sorted(p for p in expanded.iterdir() if p.is_dir()))
    for cand in candidates:
        model_dir = cand / "model"
        bpe_path = cand / "bpe.model"
        if (model_dir / "model.bin").is_file() and bpe_path.is_file():
            return model_dir, bpe_path
    return None


class LocalCTranslate2Translator:
    """Traductor neuronal local ES->EN basado en CTranslate2 + modelo Argos/Opus-MT."""

    def __init__(
        self,
        config: BotConfig,
        *,
        translator_backend: Any | None = None,
        bpe: SubwordBPE | None = None,
    ) -> None:
        self.config = config
        self._translator = translator_backend
        self._bpe = bpe

    def _resolved_paths(self) -> tuple[Path, Path] | None:
        return resolve_argos_model_dir(Path(self.config.translator_model_dir))

    def is_available(self) -> bool:
        if self._translator is not None and self._bpe is not None:
            return True
        if not self.config.sd_translate_prompt:
            return False
        if self._resolved_paths() is None:
            return False
        try:
            import ctranslate2  # noqa: F401
        except Exception:
            return False
        return True

    def _ensure_loaded(self) -> tuple[Any, SubwordBPE]:
        if self._translator is not None and self._bpe is not None:
            return self._translator, self._bpe

        paths = self._resolved_paths()
        if paths is None:
            raise FileNotFoundError(
                f"Modelo CTranslate2 es->en no encontrado en {self.config.translator_model_dir}"
            )
        model_dir, bpe_path = paths

        import ctranslate2

        t0 = time.monotonic()
        self._bpe = SubwordBPE.from_file(bpe_path)
        self._translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            intra_threads=max(1, self.config.translator_threads),
            compute_type="default",
        )
        logger.info(
            "[TRANSLATE] CTranslate2 es->en cargado en %.0f ms (threads=%d, type=%s)",
            (time.monotonic() - t0) * 1000.0,
            self.config.translator_threads,
            getattr(self._translator, "compute_type", "default"),
        )
        return self._translator, self._bpe

    def _translate_sync(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""
        translator, bpe = self._ensure_loaded()
        t0 = time.monotonic()
        source_tokens = bpe.encode(cleaned)
        if not source_tokens:
            return cleaned
        results = translator.translate_batch(
            [source_tokens],
            beam_size=2,
            max_decoding_length=96,
        )
        if not results or not results[0].hypotheses:
            return cleaned
        translated = bpe.decode(list(results[0].hypotheses[0]))
        logger.info(
            "[TRANSLATE] es->en %.0f ms: %r -> %r",
            (time.monotonic() - t0) * 1000.0,
            cleaned[:80],
            translated[:100],
        )
        return translated or cleaned

    async def translate_es_to_en(self, text: str) -> str:
        return await asyncio.to_thread(self._translate_sync, text)
