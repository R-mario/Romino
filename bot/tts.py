from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Awaitable, Callable

from bot.config import BotConfig

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MD_RE = re.compile(r"[*_`~#>]+")
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
# Excluye U+266A (♪) porque existe en el vocabulario de Bark (token 1873) para modo canto
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u2669\u266b-\u27bf\ufe0f\u200d]+")
_BARK_TAG_RE = re.compile(r"\[([^\[\]]{1,30})\]")
_SPEAKER_ROLE_RE = re.compile(r"\b(man|woman|hombre|mujer)\s*:", re.IGNORECASE)
_MULTI_EXCL_RE = re.compile(r"!{2,}")
_MULTI_QUEST_RE = re.compile(r"\?{2,}")
_MULTI_DOTS_RE = re.compile(r"\.{4,}")
_PCT_NUM_RE = re.compile(r"(\d)\s*%")
_EUR_NUM_RE = re.compile(r"(\d)\s*€")
_AMP_RE = re.compile(r"\s+&\s+")
_SPACES_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

BARK_TAG_ALIASES: dict[str, str] = {
    # Etiquetas nativas de Suno Bark (normalizadas a minúsculas para BERT cased)
    "laughter": "[laughter]",
    "laughs": "[laughs]",
    "sighs": "[sighs]",
    "music": "[music]",
    "gasps": "[gasps]",
    "clears throat": "[clears throat]",
    # Alias en español e inglés coloquial
    "risa": "[laughter]",
    "risas": "[laughter]",
    "jajaja": "[laughter]",
    "jaja": "[laughter]",
    "laugh": "[laughter]",
    "rie": "[laughs]",
    "ríe": "[laughs]",
    "risita": "[laughs]",
    "suspiro": "[sighs]",
    "suspira": "[sighs]",
    "sigh": "[sighs]",
    "musica": "[music]",
    "música": "[music]",
    "jadeo": "[gasps]",
    "sorpresa": "[gasps]",
    "gasp": "[gasps]",
    "tos": "[clears throat]",
    "tose": "[clears throat]",
    "toser": "[clears throat]",
    "carraspeo": "[clears throat]",
    "carraspea": "[clears throat]",
    "cough": "[clears throat]",
    "coughs": "[clears throat]",
    "canta": "♪",
    "/canta": "♪",
    "canto": "♪",
    "/canto": "♪",
    "sing": "♪",
    "/sing": "♪",
    "hombre": "MAN:",
    "man": "MAN:",
    "mujer": "WOMAN:",
    "woman": "WOMAN:",
}

_FFMPEG_AUDIO_FILTER = (
    "highpass=f=80,"
    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB:"
    "stop_periods=-1:stop_duration=0.45:stop_threshold=-42dB,"
    "dynaudnorm=f=150:g=15:p=0.9:m=5"
)


def normalize_bark_tags(text: str) -> str:
    """Traduce alias en español/inglés a etiquetas oficiales de Suno Bark y conserva ♪."""

    def _replace_bracket(match: re.Match[str]) -> str:
        key = _SPACES_RE.sub(" ", match.group(1).strip().lower())
        return BARK_TAG_ALIASES.get(key, match.group(0))

    def _replace_role(match: re.Match[str]) -> str:
        role = match.group(1).lower()
        return "MAN:" if role in {"man", "hombre"} else "WOMAN:"

    result = text.replace("♫", "♪")
    result = _BARK_TAG_RE.sub(_replace_bracket, result)
    result = _SPEAKER_ROLE_RE.sub(_replace_role, result)
    return result


def _clean_text(text: str) -> str:
    cleaned = _URL_RE.sub("", text)
    cleaned = _MD_RE.sub("", cleaned)
    cleaned = _MENTION_RE.sub("", cleaned)
    cleaned = normalize_bark_tags(cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("—", "... ").replace("–", "... ")
    cleaned = _PCT_NUM_RE.sub(r"\1 por ciento", cleaned)
    cleaned = _EUR_NUM_RE.sub(r"\1 euros", cleaned)
    cleaned = cleaned.replace("€", " euros ").replace("%", " por ciento ")
    cleaned = _AMP_RE.sub(" y ", cleaned)
    cleaned = _MULTI_EXCL_RE.sub("!", cleaned)
    cleaned = _MULTI_QUEST_RE.sub("?", cleaned)
    cleaned = _MULTI_DOTS_RE.sub("...", cleaned)
    return _SPACES_RE.sub(" ", cleaned).strip()


def _estimate_wav_duration_seconds(wav_paths: list[Path]) -> float:
    """Estima la duración total en segundos de los WAV generados (PCM o IEEE float32 24kHz)."""
    total = 0.0
    for path in wav_paths:
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                if rate > 0:
                    total += wf.getnframes() / float(rate)
                    continue
        except Exception:
            pass
        try:
            size = path.stat().st_size
            if size > 44:
                # bark.cpp escribe IEEE float32 mono a 24000 Hz (96000 bytes/s)
                total += (size - 44) / 96000.0
        except OSError:
            pass
    return total


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    """Divide una frase larga en trozos <= max_chars sin cortar etiquetas [como estas]."""
    parts: list[str] = []
    remaining = piece.strip()
    while len(remaining) > max_chars:
        snippet = remaining[:max_chars]
        # Si el límite cae dentro de una etiqueta [clears throat], retroceder antes de '['
        last_open = snippet.rfind("[")
        last_close = snippet.rfind("]")
        if last_open > last_close and last_open >= max_chars // 3:
            snippet = snippet[:last_open]

        cut = -1
        for sep in (", ", "; ", ": ", " "):
            idx = snippet.rfind(sep)
            if idx >= max_chars // 3:
                cut = idx + (1 if sep != " " else 0)
                break
        if cut <= 0:
            cut = len(snippet) if len(snippet) >= max_chars // 3 else max_chars
        chunk = remaining[:cut].strip()
        if chunk:
            parts.append(chunk)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def prepare_tts_text(text: str, max_chars: int = 220) -> str:
    """Limpia URLs, Markdown, menciones y emojis, y acota la longitud máxima para voz."""
    cleaned = _clean_text(text)
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    snippet = cleaned[:max_chars]
    for sep in (". ", "! ", "? "):
        idx = snippet.rfind(sep)
        if idx >= max_chars // 2:
            return snippet[: idx + 1].strip()

    space_idx = snippet.rfind(" ")
    if space_idx >= max_chars // 2:
        return snippet[:space_idx].rstrip(" ,;:") + "."
    return snippet.rstrip()


def split_tts_chunks(
    text: str,
    *,
    max_chars: int = 220,
    chunk_max_chars: int = 75,
    max_chunks: int = 3,
) -> list[str]:
    """
    Divide textos largos en fragmentos cortos (~75 chars) aptos para la ventana óptima de Bark,
    evitando timeouts y alucinaciones de 14 s por fragmento.
    """
    prepared = prepare_tts_text(text, max_chars=max_chars)
    if not prepared:
        return []
    if len(prepared) <= chunk_max_chars:
        return [prepared]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(prepared) if s.strip()]
    atomic_pieces: list[str] = []
    for sent in sentences:
        if len(sent) <= chunk_max_chars:
            atomic_pieces.append(sent)
        else:
            atomic_pieces.extend(_split_long_piece(sent, chunk_max_chars))

    chunks: list[str] = []
    current = ""
    for piece in atomic_pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= chunk_max_chars:
            current = f"{current} {piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)

    return chunks[:max_chunks]


class BarkCppTTS:
    """Sintetizador de voz local bajo demanda con bark.cpp (GGML) + chunking + ffmpeg Opus."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def _bark_bin(self) -> Path:
        return Path(self.config.bark_bin).expanduser()

    def _model_path(self) -> Path:
        return Path(self.config.bark_model_path).expanduser()

    def is_available(self) -> bool:
        if not self.config.tts_enabled:
            return False
        return (
            self._bark_bin().is_file()
            and self._model_path().is_file()
            and shutil.which("ffmpeg") is not None
        )

    def _subprocess_env(self, cmd: list[str]) -> dict[str, str] | None:
        if not cmd or cmd[0] != str(self._bark_bin()):
            return None
        decode_threads = getattr(self.config, "bark_decode_threads", 0)
        if decode_threads > 0:
            env = dict(os.environ)
            env["BARK_DECODE_THREADS"] = str(decode_threads)
            return env
        return None

    async def _run_process(self, cmd: list[str], timeout: float) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._subprocess_env(cmd),
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Proceso excedió el tiempo máximo ({timeout}s): {cmd[0]}")
        return (proc.returncode or 0, stderr.decode("utf-8", errors="replace").strip())

    def _build_ffmpeg_cmd(
        self,
        *,
        wav_files: list[Path],
        tmp: Path,
        ogg_path: Path,
        use_filters: bool,
    ) -> list[str]:
        if len(wav_files) == 1:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_files[0]),
            ]
        else:
            list_file = tmp / "concat.txt"
            list_file.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in wav_files) + "\n",
                encoding="utf-8",
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
            ]
        if use_filters:
            cmd.extend(["-af", _FFMPEG_AUDIO_FILTER])
        cmd.extend(
            [
                "-c:a",
                "libopus",
                "-b:a",
                "32k",
                "-vbr",
                "on",
                "-ac",
                "1",
                "-ar",
                "48000",
                str(ogg_path),
            ]
        )
        return cmd

    async def synthesize_ogg(
        self,
        text: str,
        *,
        on_progress: Callable[[], Awaitable[None]] | None = None,
    ) -> bytes:
        """
        Genera un audio .ogg Opus listo para Telegram send_voice.
        Si el texto es largo, lo divide en fragmentos cortos y concatena los .wav en un solo .ogg.
        """
        chunks = split_tts_chunks(
            text,
            max_chars=self.config.tts_max_chars,
            chunk_max_chars=self.config.tts_chunk_max_chars,
            max_chunks=self.config.tts_max_chunks,
        )
        if not chunks:
            raise ValueError("Texto vacío tras limpiar para síntesis de voz.")
        if not self.is_available():
            raise FileNotFoundError(
                "bark.cpp, el modelo GGML o ffmpeg no están disponibles en el sistema."
            )

        seed = random.randint(1, 2_000_000_000)
        t_total_start = time.monotonic()
        total_budget = max(15.0, float(getattr(self.config, "tts_max_total_seconds", 180.0)))
        chunk_durations: list[float] = []

        keepalive_task: asyncio.Task[None] | None = None
        if on_progress is not None:
            async def _progress_loop() -> None:
                while True:
                    try:
                        await on_progress()
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass
                    await asyncio.sleep(4.5)

            keepalive_task = asyncio.create_task(_progress_loop())

        try:
            with tempfile.TemporaryDirectory(prefix="bark_tts_") as tmpdir:
                tmp = Path(tmpdir)
                wav_files: list[Path] = []

                for idx, chunk in enumerate(chunks):
                    elapsed_total = time.monotonic() - t_total_start
                    remaining_total = total_budget - elapsed_total
                    if wav_files and remaining_total < 15.0:
                        logger.warning(
                            "[TTS] presupuesto total agotado (%.1fs/%.0fs) antes de fragmento %d/%d; se envían %d previos",
                            elapsed_total,
                            total_budget,
                            idx + 1,
                            len(chunks),
                            len(wav_files),
                        )
                        break

                    chunk_timeout = min(self.config.bark_timeout_seconds, max(15.0, remaining_total))
                    wav_path = tmp / f"chunk_{idx}.wav"
                    bark_cmd = [
                        str(self._bark_bin()),
                        "-m",
                        str(self._model_path()),
                        "-p",
                        chunk,
                        "-o",
                        str(wav_path),
                        "-t",
                        str(self.config.bark_threads),
                        "-s",
                        str(seed),
                    ]
                    t_chunk_start = time.monotonic()
                    try:
                        rc, err = await self._run_process(bark_cmd, timeout=chunk_timeout)
                    except TimeoutError:
                        elapsed = time.monotonic() - t_chunk_start
                        if wav_files:
                            logger.warning(
                                "[TTS] timeout fragmento %d/%d (chars=%d, %.1fs); se envían %d previos",
                                idx + 1,
                                len(chunks),
                                len(chunk),
                                elapsed,
                                len(wav_files),
                            )
                            break
                        raise

                    elapsed = time.monotonic() - t_chunk_start
                    if rc != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
                        if wav_files:
                            logger.warning(
                                "[TTS] error fragmento %d/%d (rc=%d, chars=%d, %.1fs); se envían %d previos",
                                idx + 1,
                                len(chunks),
                                rc,
                                len(chunk),
                                elapsed,
                                len(wav_files),
                            )
                            break
                        raise RuntimeError(
                            f"bark.cpp falló (rc={rc}, chars={len(chunk)}): {err[-300:]}"
                        )

                    chunk_durations.append(elapsed)
                    wav_files.append(wav_path)

                ogg_path = tmp / "out.ogg"
                use_filters = bool(getattr(self.config, "tts_audio_filters", True))
                ffmpeg_cmd = self._build_ffmpeg_cmd(
                    wav_files=wav_files,
                    tmp=tmp,
                    ogg_path=ogg_path,
                    use_filters=use_filters,
                )
                rc_ff, err_ff = await self._run_process(ffmpeg_cmd, timeout=30.0)
                if (rc_ff != 0 or not ogg_path.exists() or ogg_path.stat().st_size == 0) and use_filters:
                    logger.warning(
                        "[TTS] ffmpeg con filtros falló (rc=%d), reintentando sin filtros: %s",
                        rc_ff,
                        err_ff[-150:],
                    )
                    ffmpeg_cmd = self._build_ffmpeg_cmd(
                        wav_files=wav_files,
                        tmp=tmp,
                        ogg_path=ogg_path,
                        use_filters=False,
                    )
                    rc_ff, err_ff = await self._run_process(ffmpeg_cmd, timeout=30.0)

                if rc_ff != 0 or not ogg_path.exists() or ogg_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"ffmpeg falló al codificar Opus (rc={rc_ff}): {err_ff[-300:]}"
                    )

                ogg_bytes = ogg_path.read_bytes()
                total_s = time.monotonic() - t_total_start
                audio_s = _estimate_wav_duration_seconds(wav_files)
                times_str = ",".join(f"{d:.1f}s" for d in chunk_durations)
                logger.info(
                    "[TTS] ok chunks=%d/%d chars=%d total=%.1fs audio=%.1fs times=[%s] ogg=%.1fKB seed=%d",
                    len(wav_files),
                    len(chunks),
                    sum(len(c) for c in chunks[: len(wav_files)]),
                    total_s,
                    audio_s,
                    times_str,
                    len(ogg_bytes) / 1024.0,
                    seed,
                )
                return ogg_bytes
        finally:
            if keepalive_task is not None:
                keepalive_task.cancel()
                try:
                    await keepalive_task
                except asyncio.CancelledError:
                    pass
