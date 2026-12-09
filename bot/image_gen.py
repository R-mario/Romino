from __future__ import annotations

import asyncio
import logging
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Awaitable, Callable

from bot.config import BotConfig

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MD_RE = re.compile(r"[*_`~#>]+")
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f\u200d]+")
_SPACES_RE = re.compile(r"\s+")


def prepare_image_prompt(text: str, max_chars: int = 300) -> str:
    """Limpia URLs, menciones, Markdown y emojis para el prompt de Stable Diffusion."""
    cleaned = _URL_RE.sub("", text)
    cleaned = _MD_RE.sub("", cleaned)
    cleaned = _MENTION_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _SPACES_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    snippet = cleaned[:max_chars]
    space_idx = snippet.rfind(" ")
    if space_idx >= max_chars // 2:
        return snippet[:space_idx].rstrip(" ,;:")
    return snippet.rstrip()


class StableDiffusionCpp:
    """Generador de imágenes local bajo demanda con stable-diffusion.cpp (SD-Turbo GGUF)."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def _sd_bin(self) -> Path:
        return Path(self.config.sd_bin).expanduser()

    def _model_path(self) -> Path:
        return Path(self.config.sd_model_path).expanduser()

    def _taesd_path(self) -> Path:
        return Path(self.config.sd_taesd_path).expanduser()

    def is_available(self) -> bool:
        if not self.config.image_gen_enabled:
            return False
        return self._sd_bin().is_file() and self._model_path().is_file()

    async def _run_process(self, cmd: list[str], timeout: float) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Proceso excedió el tiempo máximo ({timeout}s): {cmd[0]}")
        return (proc.returncode or 0, stderr.decode("utf-8", errors="replace").strip())

    async def generate_png(
        self,
        prompt: str,
        *,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        on_progress: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[bytes, int]:
        """Genera una imagen PNG lista para Telegram send_photo y devuelve (png_bytes, seed)."""
        cleaned = prepare_image_prompt(prompt)
        if not cleaned:
            raise ValueError("Prompt vacío tras limpiar para generación de imagen.")
        if not self.is_available():
            raise FileNotFoundError(
                "sd-cli o el modelo GGUF de Stable Diffusion no están disponibles en el sistema."
            )

        out_w = width if width is not None else self.config.sd_width
        out_h = height if height is not None else self.config.sd_height
        out_steps = steps if steps is not None else self.config.sd_steps
        used_seed = seed if seed is not None else random.randint(1, 2_000_000_000)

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

        t_start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="sd_img_") as tmpdir:
                out_path = Path(tmpdir) / "out.png"
                cmd = [
                    str(self._sd_bin()),
                    "-m",
                    str(self._model_path()),
                    "-p",
                    cleaned,
                    "--steps",
                    str(out_steps),
                    "--cfg-scale",
                    f"{self.config.sd_cfg_scale:.2f}",
                    "--sampling-method",
                    "euler_a",
                    "--scheduler",
                    "sgm_uniform",
                    "-W",
                    str(out_w),
                    "-H",
                    str(out_h),
                    "-t",
                    str(self.config.sd_threads),
                    "-s",
                    str(used_seed),
                ]
                taesd = self._taesd_path()
                if taesd.is_file():
                    cmd.extend(["--taesd", str(taesd)])
                elif out_w > 512 or out_h > 512:
                    cmd.append("--vae-tiling")
                cmd.extend(["-o", str(out_path)])
                rc, err = await self._run_process(cmd, timeout=self.config.sd_timeout_seconds)
                if rc != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"sd-cli falló (rc={rc}, {out_w}x{out_h}, steps={out_steps}): {err[-300:]}"
                    )

                png_bytes = out_path.read_bytes()
                elapsed = time.monotonic() - t_start
                logger.info(
                    "[IMG] ok size=%dx%d steps=%d total=%.1fs png=%.1fKB seed=%d",
                    out_w,
                    out_h,
                    out_steps,
                    elapsed,
                    len(png_bytes) / 1024.0,
                    used_seed,
                )
                return png_bytes, used_seed
        finally:
            if keepalive_task is not None:
                keepalive_task.cancel()
                try:
                    await keepalive_task
                except asyncio.CancelledError:
                    pass
