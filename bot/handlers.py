from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from typing import Any

from bot.config import (
    BotConfig,
    load_runtime_overrides,
    parse_env_file,
    save_runtime_overrides,
)
from bot.context import GroupContextStore, StoredMessage
from bot.image_gen import StableDiffusionCpp
from bot.llm_client import LlamaClient
from bot.translator import LocalCTranslate2Translator
from bot.triggers import (
    InterventionType,
    decide_live_intervention,
    is_chat_allowed,
    select_delayed_intervention,
)
from bot.tts import BarkCppTTS

logger = logging.getLogger(__name__)

# Reacciones al azar (solo emojis que Telegram permite como reacción estándar)
REACTION_EMOJIS = ("🤡", "💩", "🗿", "🤣", "👀", "🔥", "🤨", "🥴", "🙈", "😐", "🖕", "🍌", "🤓", "💅", "😴", "🤮")

# Estilos absurdos que se añaden a las imágenes espontáneas (no a /romino_img)
ABSURD_IMAGE_STYLES = (
    "renaissance oil painting",
    "security camera footage",
    "crayon drawing by a 5 year old child",
    "dramatic soap opera poster",
    "blurry 2000s webcam photo",
    "medieval manuscript illustration",
    "ugly clay sculpture",
    "epic action movie poster",
    "paparazzi tabloid photo",
    "MS Paint drawing",
    "old black and white newspaper photo",
    "kitsch religious painting with golden halo",
)


def _extract_command_prompt(msg: Any, context: Any, command_name: str) -> tuple[str, str]:
    """Extrae (texto_directo, texto_citado) soportando args, msg.text/caption y reply.caption."""
    args = getattr(context, "args", None) or []
    direct = " ".join(str(a) for a in args).strip()
    if not direct:
        raw_msg = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
        pattern = rf"^/{re.escape(command_name)}(?:@[A-Za-z0-9_]+)?(?:\s+|[:,-]\s*)(.+)$"
        m = re.match(pattern, raw_msg, flags=re.IGNORECASE | re.DOTALL)
        if m:
            direct = m.group(1).strip()

    reply_to = getattr(msg, "reply_to_message", None)
    quoted = ""
    if reply_to is not None:
        quoted = (
            getattr(reply_to, "text", None)
            or getattr(reply_to, "caption", None)
            or ""
        ).strip()
    return direct, quoted


def _parse_bool_arg(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "on", "si", "sí", "yes"}:
        return True
    if normalized in {"0", "false", "off", "no"}:
        return False
    raise ValueError(f"Se esperaba true/false (recibido: {raw!r})")


_RUNTIME_FIELD_MAP: dict[str, tuple[str, Any]] = {
    "direct": ("direct_reply_enabled", _parse_bool_arg),
    "mention_prob": ("mention_probability", float),
    "reply_prob": ("reply_to_bot_probability", float),
    "random": ("random_reply_probability", float),
    "summary": ("summary_intervention_ratio", float),
    "cooldown": ("group_cooldown_seconds", int),
    "delayed": ("delayed_reply_enabled", _parse_bool_arg),
    "delayed_prob": ("delayed_reply_probability", float),
    "delayed_interval": ("delayed_reply_check_interval_seconds", int),
    "delayed_min_age": ("delayed_reply_min_age_seconds", int),
    "delayed_max_age": ("delayed_reply_max_age_seconds", int),
    "delayed_cooldown": ("delayed_reply_cooldown_seconds", int),
    "delayed_summary": ("delayed_summary_ratio", float),
    "max_tokens": ("max_tokens", int),
    "reply_sentences": ("reply_max_sentences", int),
    "reply_chars": ("reply_max_chars", int),
    "llm_timeout": ("llm_timeout_seconds", float),
    "temp": ("temperature", float),
    "top_p": ("top_p", float),
    "min_p": ("min_p", float),
    "repeat_penalty": ("repeat_penalty", float),
    "insult": ("insult_probability", float),
    "reaction": ("reaction_probability", float),
    "busy_msg": ("notify_when_busy", _parse_bool_arg),
    "tts": ("tts_enabled", _parse_bool_arg),
    "voice": ("voice_reply_probability", float),
    "delayed_voice": ("delayed_voice_probability", float),
    "tts_max_chars": ("tts_max_chars", int),
    "tts_chunk_chars": ("tts_chunk_max_chars", int),
    "tts_max_chunks": ("tts_max_chunks", int),
    "bark_timeout": ("bark_timeout_seconds", float),
    "bark_decode_threads": ("bark_decode_threads", int),
    "tts_total_timeout": ("tts_max_total_seconds", float),
    "tts_filters": ("tts_audio_filters", _parse_bool_arg),
    "tts_caption": ("tts_send_text_caption", _parse_bool_arg),
    "img": ("image_gen_enabled", _parse_bool_arg),
    "img_prob": ("image_reply_probability", float),
    "delayed_img": ("delayed_image_probability", float),
    "img_caption": ("image_send_text_caption", _parse_bool_arg),
    "img_steps": ("sd_steps", int),
    "img_width": ("sd_width", int),
    "img_height": ("sd_height", int),
    "img_translate": ("sd_translate_prompt", _parse_bool_arg),
    "sd_timeout": ("sd_timeout_seconds", float),
    "memory": ("memory_enabled", _parse_bool_arg),
    "memory_every": ("memory_update_every_messages", int),
    "memory_max_chars": ("memory_max_chars", int),
}


def apply_runtime_config(config: BotConfig, key: str, raw_value: str) -> str:
    """Ajusta parámetros en caliente con validación atómica y persistencia en JSON."""
    normalized = key.strip().lower()
    if normalized not in _RUNTIME_FIELD_MAP:
        valid = ", ".join(sorted(_RUNTIME_FIELD_MAP.keys()))
        raise ValueError(f"Parámetro desconocido: {key!r}. Válidos: {valid}")

    attr_name, parser = _RUNTIME_FIELD_MAP[normalized]
    previous_value = getattr(config, attr_name)
    new_value = parser(raw_value)
    setattr(config, attr_name, new_value)
    try:
        config.validate()
    except Exception:
        setattr(config, attr_name, previous_value)
        raise

    persisted_note = ""
    if config.overrides_path is not None:
        overrides = load_runtime_overrides(config.overrides_path)
        overrides[attr_name] = new_value
        save_runtime_overrides(config.overrides_path, overrides)
        persisted_note = " (guardado para futuros reinicios)"

    return f"Parámetro `{normalized}` actualizado: `{previous_value}` -> `{new_value}`{persisted_note}"


def reset_runtime_config(config: BotConfig) -> str:
    """Elimina overrides persistidos y restaura valores base desde .env."""
    if config.overrides_path is not None and config.overrides_path.exists():
        config.overrides_path.unlink()

    if config.env_path is not None:
        env_values = parse_env_file(config.env_path)
        merged = dict(env_values)
        merged.setdefault("TELEGRAM_BOT_TOKEN", config.telegram_bot_token)
        fresh = BotConfig.from_mapping(
            merged,
            overrides_path=config.overrides_path,
            env_path=config.env_path,
        )
        for attr_name, _ in _RUNTIME_FIELD_MAP.values():
            setattr(config, attr_name, getattr(fresh, attr_name))

    return "Overrides en caliente eliminados; configuración restaurada desde .env."


def format_runtime_config(config: BotConfig) -> str:
    return (
        "Configuración activa:\n"
        f"- direct: {config.direct_reply_enabled}\n"
        f"- mention_prob: {config.mention_probability}\n"
        f"- reply_prob: {config.reply_to_bot_probability}\n"
        f"- random: {config.random_reply_probability}\n"
        f"- summary: {config.summary_intervention_ratio}\n"
        f"- cooldown: {config.group_cooldown_seconds}s\n"
        f"- delayed: {config.delayed_reply_enabled}\n"
        f"- delayed_prob: {config.delayed_reply_probability}\n"
        f"- delayed_interval: {config.delayed_reply_check_interval_seconds}s\n"
        f"- delayed_min_age: {config.delayed_reply_min_age_seconds}s\n"
        f"- delayed_max_age: {config.delayed_reply_max_age_seconds}s\n"
        f"- delayed_cooldown: {config.delayed_reply_cooldown_seconds}s\n"
        f"- delayed_summary: {config.delayed_summary_ratio}\n"
        f"- tts: {config.tts_enabled}\n"
        f"- voice: {config.voice_reply_probability}\n"
        f"- delayed_voice: {config.delayed_voice_probability}\n"
        f"- tts_max_chars: {config.tts_max_chars} (chunks: {config.tts_chunk_max_chars}x{config.tts_max_chunks}, timeout: {config.bark_timeout_seconds:.0f}s, total: {config.tts_max_total_seconds:.0f}s)\n"
        f"- tts_filters: {config.tts_audio_filters} (threads: {config.bark_threads}, decode: {config.bark_decode_threads})\n"
        f"- tts_caption: {config.tts_send_text_caption}\n"
        f"- img: {config.image_gen_enabled} (prob: {config.image_reply_probability}, diferida: {config.delayed_image_probability}, {config.sd_width}x{config.sd_height}, {config.sd_steps} pasos, translate: {config.sd_translate_prompt}, caption: {config.image_send_text_caption}, timeout: {config.sd_timeout_seconds:.0f}s)\n"
        f"- memory: {config.memory_enabled} (cada {config.memory_update_every_messages} msgs, max {config.memory_max_chars} chars)\n"
        f"- max_tokens: {config.max_tokens}\n"
        f"- reply_sentences: {config.reply_max_sentences} | reply_chars: {config.reply_max_chars} (0 = sin límite)\n"
        f"- temp: {config.temperature} | top_p: {config.top_p} | min_p: {config.min_p} | repeat_penalty: {config.repeat_penalty}\n"
        f"- insult: {config.insult_probability} | reaction: {config.reaction_probability} | busy_msg: {config.notify_when_busy}\n\n"
        "Uso: /romino_config <parametro> <valor> | /romino_config reset"
    )


_NON_LLM_GGUF_PREFIXES = ("sd_", "sd-", "sdxl", "flux", "taesd", "vae")
_RUN_SCRIPT_MODEL_RE = re.compile(r'(-m\s+)(?:"([^"]+)"|\'([^\']+)\'|(\S+))')


def list_llm_models(models_dir: Path) -> list[Path]:
    """Lista archivos .gguf de modelos LLM en models_dir (excluyendo modelos de difusión)."""
    expanded = models_dir.expanduser()
    if not expanded.is_dir():
        return []
    result: list[Path] = []
    for path in sorted(expanded.glob("*.gguf")):
        name_low = path.name.lower()
        if any(name_low.startswith(pref) for pref in _NON_LLM_GGUF_PREFIXES):
            continue
        if path.is_file():
            result.append(path)
    return result


def read_active_llama_model(run_script: Path) -> str | None:
    """Lee la ruta del modelo activo (-m ...) en el script runit de llama-server."""
    if not run_script.is_file():
        return None
    content = run_script.read_text(encoding="utf-8", errors="replace")
    m = _RUN_SCRIPT_MODEL_RE.search(content)
    if not m:
        return None
    return m.group(2) or m.group(3) or m.group(4)


def update_llama_service_model(run_script: Path, new_model_path: Path) -> None:
    """Actualiza el argumento -m del script runit de llama-server de forma atómica."""
    content = run_script.read_text(encoding="utf-8")
    if not _RUN_SCRIPT_MODEL_RE.search(content):
        raise ValueError(f"No se encontró flag '-m' en {run_script}")
    updated = _RUN_SCRIPT_MODEL_RE.sub(
        lambda match: f'{match.group(1)}"{new_model_path}"',
        content,
        count=1,
    )
    tmp_path = run_script.with_suffix(".tmp")
    tmp_path.write_text(updated, encoding="utf-8")
    os.chmod(tmp_path, 0o755)
    tmp_path.replace(run_script)


def resolve_llm_model_query(query: str, models: list[Path]) -> Path | None:
    """Resuelve un alias o subcadena (ej: '1.5b', '3b', '0.5b' o nombre de archivo) a un modelo."""
    q = query.strip().lower()
    if not q:
        return None
    for path in models:
        if path.name.lower() == q or path.stem.lower() == q:
            return path
    matches = [p for p in models if q in p.name.lower()]
    if len(matches) == 1:
        return matches[0]
    return None


def read_termux_battery() -> str | None:
    """Consulta termux-battery-status si está instalado en Android/Termux."""
    if not shutil.which("termux-battery-status"):
        return None
    try:
        proc = subprocess.run(
            ["termux-battery-status"],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
        )
        data = json.loads(proc.stdout)
        pct = data.get("percentage", "?")
        temp = data.get("temperature", "?")
        status = data.get("status", "?")
        return f"{pct}% | {temp}°C | {status}"
    except Exception:
        return None


class BotController:
    """Orquesta comandos, mensajes entrantes, voz (bark.cpp) y el ciclo diferido."""

    def __init__(
        self,
        config: BotConfig,
        store: GroupContextStore,
        llm_client: LlamaClient,
        tts_client: BarkCppTTS | None = None,
        image_client: StableDiffusionCpp | None = None,
        translator_client: LocalCTranslate2Translator | None = None,
        rng: random.Random | None = None,
        log_file_path: Path | None = None,
        llama_run_script_path: Path | None = None,
        flavor_rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.llm = llm_client
        self.tts = tts_client
        self.image_gen = image_client
        self.translator = translator_client
        self.rng = rng or random.Random()
        # Azar "decorativo" (insultos, reacciones, estilos de imagen) separado del que decide
        # si se interviene, para no alterar esas decisiones.
        self.flavor_rng = flavor_rng or random.Random()
        self.log_file_path = log_file_path or (Path.home() / "logs" / "telegram-bot" / "current")
        prefix = Path(os.environ.get("PREFIX", "/data/data/com.termux/files/usr"))
        self.llama_run_script_path = llama_run_script_path or (
            prefix / "var" / "service" / "llama-server" / "run"
        )
        self.busy_semaphore = asyncio.Semaphore(1)

    def _roll(self, probability: float) -> bool:
        return probability > 0.0 and self.flavor_rng.random() < probability

    @staticmethod
    def _bot_name(bot: Any) -> str:
        return getattr(bot, "first_name", None) or "Bot"

    def _quoted_message(self, chat_id: int, msg: Any, bot: Any) -> StoredMessage | None:
        """Devuelve el mensaje al que se está respondiendo (reply), si tiene texto."""
        reply_to = getattr(msg, "reply_to_message", None)
        if reply_to is None:
            return None
        quoted_id = getattr(reply_to, "message_id", None)
        for stored in self.store.get_recent_messages(chat_id, self.config.max_context_messages):
            if stored.message_id == quoted_id:
                return stored
        text = (getattr(reply_to, "text", None) or getattr(reply_to, "caption", None) or "").strip()
        if not text or not isinstance(quoted_id, int):
            return None
        author = getattr(reply_to, "from_user", None)
        is_bot = bool(author is not None and author.id == getattr(bot, "id", None))
        name = self._bot_name(bot) if is_bot else (getattr(author, "first_name", None) or "Usuario")
        return StoredMessage(
            message_id=quoted_id,
            chat_id=chat_id,
            user_name=name,
            text=text[: self.config.max_message_chars],
            timestamp=0.0,
            is_bot=is_bot,
        )

    async def _maybe_react(self, bot: Any, chat_id: int, message_id: int) -> None:
        """Reacciona con un emoji al azar, sin mirar el contenido del mensaje."""
        if not self._roll(self.config.reaction_probability):
            return
        emoji = self.flavor_rng.choice(REACTION_EMOJIS)
        try:
            await bot.set_message_reaction(chat_id=chat_id, message_id=message_id, reaction=emoji)
            logger.info("[REACTION] chat=%s msg=%s emoji=%s", chat_id, message_id, emoji)
        except Exception as exc:
            logger.info("[REACTION] no se pudo reaccionar en chat=%s: %s", chat_id, exc)

    def _is_admin(self, user_id: int | None) -> bool:
        if self.config.admin_user_id is None:
            return True
        return user_id == self.config.admin_user_id

    def _should_use_voice(self, intervention: InterventionType) -> bool:
        if self.tts is None or not self.tts.is_available():
            return False
        if intervention in (
            InterventionType.DELAYED_PAST_REPLY,
            InterventionType.DELAYED_GROUP_SUMMARY,
        ):
            prob = self.config.delayed_voice_probability
        else:
            prob = self.config.voice_reply_probability
        if prob <= 0.0:
            return False
        return self.rng.random() < prob

    def _should_use_image(self, intervention: InterventionType) -> bool:
        if self.image_gen is None or not self.image_gen.is_available():
            return False
        if intervention in (
            InterventionType.DELAYED_PAST_REPLY,
            InterventionType.DELAYED_GROUP_SUMMARY,
        ):
            prob = self.config.delayed_image_probability
        else:
            prob = self.config.image_reply_probability
        if prob <= 0.0:
            return False
        return self.rng.random() < prob

    async def _translate_prompt_to_english(self, raw_prompt: str) -> str:
        """Traduce ES->EN usando CTranslate2 neuronal si está disponible, con fallback al LLM."""
        if not self.config.sd_translate_prompt:
            return raw_prompt
        if self.translator is not None and self.translator.is_available():
            try:
                translated = await self.translator.translate_es_to_en(raw_prompt)
                if translated:
                    return translated
            except Exception as exc:
                logger.warning("[TRANSLATE] error CTranslate2 (fallback a LLM): %s", exc)
        if hasattr(self.llm, "translate_image_prompt"):
            try:
                translated = await self.llm.translate_image_prompt(raw_prompt)
                if translated:
                    return translated
            except Exception as exc:
                logger.warning("[TRANSLATE] error LLM (usando prompt original): %s", exc)
        return raw_prompt

    async def _try_send_contextual_image(
        self,
        *,
        bot: Any,
        chat_id: int,
        context_messages: list[Any],
        target_message: Any | None,
        group_memory: str,
        reply_to_message_id: int | None,
        tag: str,
    ) -> tuple[Any, str] | None:
        """Intenta ilustrar el mensaje objetivo o contexto del grupo con sd.cpp; devuelve (sent, prompt) o None."""
        if self.image_gen is None:
            return None
        try:
            await bot.send_chat_action(chat_id=chat_id, action="typing")
            has_ct2 = self.translator is not None and self.translator.is_available()
            img_prompt = ""
            if hasattr(self.llm, "generate_image_prompt"):
                img_prompt = await self.llm.generate_image_prompt(
                    context_messages=context_messages,
                    target_message=target_message,
                    group_memory=group_memory,
                    output_spanish=has_ct2,
                )
            if not img_prompt and target_message is not None:
                img_prompt = getattr(target_message, "text", "").strip()
            if not img_prompt:
                return None

            if has_ct2 or not hasattr(self.llm, "generate_image_prompt"):
                img_prompt = await self._translate_prompt_to_english(img_prompt)
            img_prompt = f"{img_prompt.rstrip(' .,')}, {self.flavor_rng.choice(ABSURD_IMAGE_STYLES)}"

            logger.info(
                "[%s] auto-image chat=%s prompt=%r",
                tag,
                chat_id,
                img_prompt[:120],
            )

            async def _keep_uploading() -> None:
                await bot.send_chat_action(chat_id=chat_id, action="upload_photo")

            await _keep_uploading()
            png_bytes, seed = await self.image_gen.generate_png(
                img_prompt, on_progress=_keep_uploading
            )
            caption = (
                f"🎨 {img_prompt[:180]} (seed {seed})"
                if self.config.image_send_text_caption
                else None
            )
            sent = await bot.send_photo(
                chat_id=chat_id,
                photo=png_bytes,
                reply_to_message_id=reply_to_message_id,
                caption=caption,
            )
            return sent, img_prompt
        except Exception as exc:
            logger.warning("Fallo en sd.cpp imagen espontánea (fallback a texto): %s", exc)
            return None

    async def _deliver_response(
        self,
        *,
        bot: Any,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None,
        use_voice: bool,
        msg_obj: Any | None = None,
    ) -> Any:
        if use_voice and self.tts is not None:
            try:
                async def _keep_recording() -> None:
                    await bot.send_chat_action(chat_id=chat_id, action="record_voice")

                await _keep_recording()
                ogg_bytes = await self.tts.synthesize_ogg(text, on_progress=_keep_recording)
                caption = text[:1000] if self.config.tts_send_text_caption else None
                return await bot.send_voice(
                    chat_id=chat_id,
                    voice=ogg_bytes,
                    reply_to_message_id=reply_to_message_id,
                    caption=caption,
                )
            except Exception as exc:
                logger.warning("Fallo en bark.cpp TTS (fallback a texto): %s", exc)

        if reply_to_message_id is not None and msg_obj is not None:
            return await msg_obj.reply_text(text)
        if reply_to_message_id is not None:
            return await bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_to_message_id=reply_to_message_id,
            )
        return await bot.send_message(chat_id=chat_id, text=text)

    async def cmd_start(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        chat = update.effective_chat
        if not msg or not chat:
            return
        if not is_chat_allowed(chat.id, self.config.allowed_chat_ids):
            return
        await msg.reply_text("Yo soy Romino Empeños")

    async def cmd_id(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if not msg or not chat:
            return
        user_part = f"\nTu user_id: {user.id}" if user else ""
        await msg.reply_text(f"ID de este chat: {chat.id}{user_part}")

    async def cmd_reset(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        chat = update.effective_chat
        if not msg or not chat:
            return
        if not is_chat_allowed(chat.id, self.config.allowed_chat_ids):
            return
        self.store.reset_chat(chat.id)
        await msg.reply_text("Memoria de contexto de este chat reiniciada.")

    async def cmd_status(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        user = update.effective_user
        if not msg or not self._is_admin(user.id if user else None):
            return
        ok, latency_ms = await self.llm.check_health()
        active_model = read_active_llama_model(self.llama_run_script_path)
        model_suffix = f" [{Path(active_model).name}]" if active_model else ""
        llm_state = f"OK ({latency_ms:.0f} ms){model_suffix}" if ok else f"NO DISPONIBLE{model_suffix}"
        tts_state = (
            "OK (bark.cpp)"
            if (self.tts is not None and self.tts.is_available())
            else "NO DISPONIBLE / DESACTIVADO"
        )
        img_state = (
            f"OK (sd.cpp {self.config.sd_width}x{self.config.sd_height}, {self.config.sd_steps} pasos)"
            if (self.image_gen is not None and self.image_gen.is_available())
            else "NO DISPONIBLE / DESACTIVADO"
        )
        tr_state = (
            "OK (CTranslate2 es→en)"
            if (self.translator is not None and self.translator.is_available())
            else "Fallback LLM"
        )
        battery = read_termux_battery() or "No disponible (fuera de Termux:API)"
        text = (
            f"Estado del servicio:\n"
            f"- llama-server: {llm_state}\n"
            f"- Voz (bark.cpp): {tts_state}\n"
            f"- Imágenes (sd.cpp): {img_state}\n"
            f"- Traductor: {tr_state}\n"
            f"- Motor ocupado: {'Sí' if self.busy_semaphore.locked() else 'No'}\n"
            f"- Chats en memoria: {len(self.store.active_chat_ids())} "
            f"(grupos: {len(self.store.group_chat_ids())})\n"
            f"- Batería/Temp: {battery}\n"
            f"- Prob. aleatoria: {self.config.random_reply_probability} "
            f"(resumen: {self.config.summary_intervention_ratio})\n"
            f"- Diferido activo: {self.config.delayed_reply_enabled} "
            f"(prob: {self.config.delayed_reply_probability})\n"
            f"- Prob. voz: {self.config.voice_reply_probability} "
            f"(diferida: {self.config.delayed_voice_probability})\n"
            f"- Prob. imagen: {self.config.image_reply_probability} "
            f"(diferida: {self.config.delayed_image_probability})"
        )
        await msg.reply_text(text)

    async def cmd_config(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        user = update.effective_user
        if not msg or not self._is_admin(user.id if user else None):
            return
        args = getattr(context, "args", None) or []
        if not args:
            await msg.reply_text(format_runtime_config(self.config))
            return
        if len(args) == 1 and args[0].strip().lower() == "reset":
            await msg.reply_text(reset_runtime_config(self.config))
            return
        if len(args) != 2:
            await msg.reply_text("Uso correcto: /romino_config <parametro> <valor> o /romino_config reset")
            return
        try:
            summary = apply_runtime_config(self.config, args[0], args[1])
            await msg.reply_text(summary)
        except Exception as exc:
            await msg.reply_text(f"Error de configuración: {exc}")

    async def _restart_llama_service(self) -> tuple[int, str]:
        """Reinicia el servicio runit llama-server en Termux."""
        prefix = os.environ.get("PREFIX", "/data/data/com.termux/files/usr")
        env = dict(os.environ)
        env.setdefault("SVDIR", f"{prefix}/var/service")
        sv_bin = shutil.which("sv") or f"{prefix}/bin/sv"
        proc = await asyncio.create_subprocess_exec(
            sv_bin,
            "restart",
            "llama-server",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        combined = (stdout + stderr).decode("utf-8", errors="replace").strip()
        return (proc.returncode or 0, combined)

    async def cmd_modelo(self, update: Any, context: Any) -> None:
        """Lista o cambia el modelo LLM activo en llama-server (solo administrador)."""
        msg = update.effective_message
        user = update.effective_user
        if not msg or not self._is_admin(user.id if user else None):
            return

        models = list_llm_models(Path(self.config.llama_models_dir))
        active_raw = read_active_llama_model(self.llama_run_script_path)
        active_name = Path(active_raw).name if active_raw else "(desconocido)"

        args = getattr(context, "args", None) or []
        if not args:
            if not models:
                await msg.reply_text(
                    f"Modelo activo: {active_name}\n"
                    f"No se encontraron archivos .gguf de LLM en {self.config.llama_models_dir}."
                )
                return
            lines = [f"Modelo LLM activo: {active_name}", "", "Modelos disponibles:"]
            for p in models:
                size_gb = p.stat().st_size / (1024.0**3)
                size_str = f"{size_gb:.2f} GB" if size_gb >= 0.9 else f"{p.stat().st_size / (1024.0**2):.0f} MB"
                marker = " (activo)" if p.name == active_name else ""
                lines.append(f"- {p.name} [{size_str}]{marker}")
            lines.append("")
            lines.append("Uso: /romino_modelo <alias|nombre> (ej: /romino_modelo 1.5b | 3b | 0.5b)")
            await msg.reply_text("\n".join(lines))
            return

        query = " ".join(str(a) for a in args).strip()
        target = resolve_llm_model_query(query, models)
        if target is None:
            names = ", ".join(p.name for p in models) or "(ninguno)"
            await msg.reply_text(
                f"No se encontró un modelo único para '{query}'.\nDisponibles: {names}"
            )
            return

        if not self.llama_run_script_path.is_file():
            await msg.reply_text(
                f"No se encontró el script del servicio llama-server en {self.llama_run_script_path}."
            )
            return

        if target.name == active_name:
            await msg.reply_text(f"El modelo {target.name} ya es el activo.")
            return

        if self.busy_semaphore.locked():
            await msg.reply_text("Motor ocupado, inténtalo en unos segundos.")
            return

        async with self.busy_semaphore:
            await msg.reply_text(f"Cambiando llama-server a {target.name} y reiniciando...")
            t0 = time.monotonic()
            try:
                update_llama_service_model(self.llama_run_script_path, target)
                rc, out = await self._restart_llama_service()
                if rc != 0:
                    await msg.reply_text(f"Error reiniciando llama-server (rc={rc}): {out[-200:]}")
                    return
            except Exception as exc:
                logger.warning("[MODEL] error cambiando a %s: %s", target.name, exc)
                await msg.reply_text(f"No se pudo cambiar el modelo: {exc}")
                return

            ready = False
            latency_ms = 0.0
            for _ in range(30):
                await asyncio.sleep(1.0)
                ok, latency_ms = await self.llm.check_health()
                if ok:
                    ready = True
                    break

            elapsed = time.monotonic() - t0
            if ready:
                logger.info("[MODEL] switched to %s in %.1fs", target.name, elapsed)
                extra = ""
                if "3b" in target.name.lower() and self.config.llm_timeout_seconds < 90:
                    extra = "\nConsejo: con 3B puedes subir timeout si hace falta (/romino_config llm_timeout 90)."
                await msg.reply_text(
                    f"Modelo cambiado a {target.name} y listo ({elapsed:.1f} s, health {latency_ms:.0f} ms).{extra}"
                )
            else:
                await msg.reply_text(
                    f"Se actualizó a {target.name}, pero llama-server aún no responde /health tras {elapsed:.0f} s. Revisa /romino_status."
                )

    async def refresh_chat_memory(self, chat_id: int, *, force: bool = False) -> str | None:
        """Actualiza la memoria resumida de un chat con el LLM si el motor está libre."""
        if not force and not self.config.memory_enabled:
            return None
        if not force and not self.store.needs_memory_refresh(
            chat_id, self.config.memory_update_every_messages
        ):
            return None
        recent = self.store.get_recent_messages(chat_id, self.config.max_context_messages)
        if not recent:
            return None
        if self.busy_semaphore.locked():
            return None

        async with self.busy_semaphore:
            existing = self.store.get_memory(chat_id)
            t0 = time.monotonic()
            try:
                updated = await self.llm.summarize_memory(
                    existing_memory=existing,
                    recent_messages=recent,
                )
            except Exception as exc:
                logger.warning("[MEMORY] error chat=%s: %s", chat_id, exc)
                return None
            if not updated:
                return None
            saved = self.store.set_memory(
                chat_id, updated, max_chars=self.config.memory_max_chars
            )
            logger.info(
                "[MEMORY] chat=%s updated chars=%d ms=%.0f",
                chat_id,
                len(saved),
                (time.monotonic() - t0) * 1000.0,
            )
            return saved

    async def run_memory_maintenance(self) -> int:
        """Refresca en segundo plano hasta 1 chat que supere el umbral de mensajes nuevos."""
        if not self.config.memory_enabled or self.busy_semaphore.locked():
            return 0
        pending = [
            cid
            for cid in self.store.chats_needing_memory_refresh(
                self.config.memory_update_every_messages
            )
            if is_chat_allowed(cid, self.config.allowed_chat_ids)
        ]
        if not pending:
            return 0
        res = await self.refresh_chat_memory(pending[0], force=False)
        return 1 if res is not None else 0

    async def cmd_memoria(self, update: Any, context: Any) -> None:
        """Consulta o edita la memoria evolutiva de este chat (solo administrador)."""
        msg = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if not msg or not chat or not self._is_admin(user.id if user else None):
            return

        args = getattr(context, "args", None) or []
        if not args:
            current = self.store.get_memory(chat.id) or "(vacía todavía)"
            count = self.store.messages_since_memory(chat.id)
            await msg.reply_text(
                f"Memoria actual de este chat ({count}/{self.config.memory_update_every_messages} msgs para auto-resumen):\n"
                f"{current}\n\n"
                "Uso: /romino_memoria [set <texto> | add <nota> | refresh | clear]"
            )
            return

        sub = args[0].strip().lower()
        rest = " ".join(args[1:]).strip()

        if sub == "clear":
            self.store.clear_memory(chat.id)
            await msg.reply_text("Memoria a largo plazo de este chat borrada.")
        elif sub == "set" and rest:
            saved = self.store.set_memory(chat.id, rest, max_chars=self.config.memory_max_chars)
            await msg.reply_text(f"Memoria actualizada:\n{saved}")
        elif sub == "add" and rest:
            saved = self.store.append_memory_note(
                chat.id, rest, max_chars=self.config.memory_max_chars
            )
            await msg.reply_text(f"Nota añadida a la memoria:\n{saved}")
        elif sub == "refresh":
            if self.busy_semaphore.locked():
                await msg.reply_text("Motor ocupado, inténtalo en unos segundos.")
                return
            await context.bot.send_chat_action(chat_id=chat.id, action="typing")
            saved = await self.refresh_chat_memory(chat.id, force=True)
            if saved:
                await msg.reply_text(f"Memoria regenerada:\n{saved}")
            else:
                await msg.reply_text("No hay mensajes suficientes o falló el resumen.")
        else:
            await msg.reply_text("Uso: /romino_memoria [set <texto> | add <nota> | refresh | clear]")

    async def cmd_logs(self, update: Any, context: Any) -> None:
        """Muestra las últimas líneas del log del bot (solo administrador)."""
        msg = update.effective_message
        user = update.effective_user
        if not msg or not self._is_admin(user.id if user else None):
            return

        args = getattr(context, "args", None) or []
        lines_n = 15
        if args:
            try:
                lines_n = max(1, min(40, int(args[0])))
            except ValueError:
                await msg.reply_text("Uso: /romino_logs [num_lineas 1..40]")
                return

        if not self.log_file_path.exists():
            await msg.reply_text(f"Archivo de log no encontrado en {self.log_file_path}.")
            return

        try:
            with self.log_file_path.open("r", encoding="utf-8", errors="replace") as fh:
                tail = list(deque(fh, maxlen=lines_n))
        except Exception as exc:
            await msg.reply_text(f"No se pudo leer el log: {exc}")
            return

        content = "".join(tail).strip() or "(log vacío)"
        if len(content) > 3800:
            content = "…\n" + content[-3800:]
        await msg.reply_text(f"Últimas {len(tail)} líneas de log:\n\n{content}")

    async def cmd_voz(self, update: Any, context: Any) -> None:
        """Sintetiza un texto directo (/voz hola) o responde por voz al mensaje citado."""
        msg = update.effective_message
        chat = update.effective_chat
        if not msg or not chat:
            return
        if not is_chat_allowed(chat.id, self.config.allowed_chat_ids):
            return
        if self.tts is None or not self.tts.is_available():
            await msg.reply_text("Síntesis de voz (bark.cpp) no disponible o desactivada.")
            return

        direct_text, quoted_text = _extract_command_prompt(msg, context, "romino_voz")

        if not direct_text and not quoted_text:
            await msg.reply_text(
                "Uso: /romino_voz <texto> o responde a un mensaje con /romino_voz\n\n"
                "Sonidos y expresividad (Suno Bark):\n"
                "- [risa] / [laughter], [rie] / [laughs]\n"
                "- [tos] / [carraspeo] / [cough] / [clears throat]\n"
                "- [suspiro] / [sighs], [jadeo] / [gasps]\n"
                "- [musica] / [music], ♪ letra cantada ♪ (o [canta] ... [/canta])\n"
                "- [hombre] / MAN:, [mujer] / WOMAN:, MAYÚSCULAS (énfasis), ... (pausa)\n\n"
                "Ejemplo: /romino_voz [tos] Hola grupo [risa] qué tal todo..."
            )
            return

        if self.busy_semaphore.locked():
            logger.info("[BUSY] chat=%s dropped cmd=romino_voz", chat.id)
            if self.config.notify_when_busy:
                await msg.reply_text(self.config.busy_reply)
            return

        async with self.busy_semaphore:
            source = "direct" if direct_text else "quoted_llm"
            if direct_text:
                text_to_speak = direct_text
            else:
                await context.bot.send_chat_action(chat_id=chat.id, action="typing")
                recent = self.store.get_recent_messages(chat.id, self.config.prompt_context_messages)
                try:
                    text_to_speak = await self.llm.generate(
                        intervention=InterventionType.DIRECT_REPLY,
                        context_messages=recent,
                        group_memory=self.store.get_memory(chat.id) if self.config.memory_enabled else "",
                        bot_name=self._bot_name(context.bot),
                        quoted_message=self._quoted_message(chat.id, msg, context.bot),
                    )
                except Exception as exc:
                    logger.warning("[VOZ] error LLM chat=%s: %s", chat.id, exc)
                    return

            if not text_to_speak:
                return

            logger.info("[VOZ] chat=%s source=%s chars=%d", chat.id, source, len(text_to_speak))
            try:
                async def _keep_recording() -> None:
                    await context.bot.send_chat_action(chat_id=chat.id, action="record_voice")

                await _keep_recording()
                ogg_bytes = await self.tts.synthesize_ogg(
                    text_to_speak, on_progress=_keep_recording
                )
                caption = text_to_speak[:1000] if self.config.tts_send_text_caption else None
                await context.bot.send_voice(
                    chat_id=chat.id,
                    voice=ogg_bytes,
                    reply_to_message_id=msg.message_id,
                    caption=caption,
                )
            except Exception as exc:
                logger.warning(
                    "[VOZ] error chat=%s chars=%d: %s", chat.id, len(text_to_speak), exc
                )
                await msg.reply_text("No se pudo generar el audio en este momento.")

    async def cmd_img(self, update: Any, context: Any) -> None:
        """Genera una imagen local con stable-diffusion.cpp (SD-Turbo GGUF)."""
        msg = update.effective_message
        chat = update.effective_chat
        if not msg or not chat:
            return
        if not is_chat_allowed(chat.id, self.config.allowed_chat_ids):
            return
        if self.image_gen is None or not self.image_gen.is_available():
            await msg.reply_text("Generación de imágenes (sd.cpp) no disponible o desactivada.")
            return

        direct_prompt, quoted_prompt = _extract_command_prompt(msg, context, "romino_img")
        raw_prompt = direct_prompt or quoted_prompt

        if not raw_prompt:
            logger.info(
                "[IMG] empty prompt chat=%s raw=%r",
                chat.id,
                getattr(msg, "text", None) or getattr(msg, "caption", None),
            )
            await msg.reply_text(
                "Uso: /romino_img <descripción> o responde a un mensaje con /romino_img\n\n"
                f"Config actual: {self.config.sd_width}x{self.config.sd_height}, "
                f"{self.config.sd_steps} pasos (SD-Turbo local).\n"
                "Ejemplo: /romino_img un gato astronauta bebiendo café en Marte"
            )
            return

        if self.busy_semaphore.locked():
            logger.info("[BUSY] chat=%s dropped cmd=romino_img", chat.id)
            if self.config.notify_when_busy:
                await msg.reply_text(self.config.busy_reply)
            return

        async with self.busy_semaphore:
            if self.config.sd_translate_prompt:
                await context.bot.send_chat_action(chat_id=chat.id, action="typing")
            sd_prompt = await self._translate_prompt_to_english(raw_prompt)

            logger.info(
                "[IMG] chat=%s chars=%d translated=%s prompt=%r",
                chat.id,
                len(sd_prompt),
                sd_prompt != raw_prompt,
                sd_prompt[:120],
            )
            try:
                async def _keep_uploading() -> None:
                    await context.bot.send_chat_action(chat_id=chat.id, action="upload_photo")

                await _keep_uploading()
                png_bytes, seed = await self.image_gen.generate_png(
                    sd_prompt, on_progress=_keep_uploading
                )
                await context.bot.send_photo(
                    chat_id=chat.id,
                    photo=png_bytes,
                    reply_to_message_id=msg.message_id,
                    caption=f"🎨 {raw_prompt[:200]} (seed {seed})",
                )
            except Exception as exc:
                logger.warning("[IMG] error chat=%s: %s", chat.id, exc)
                await msg.reply_text("No se pudo generar la imagen en este momento.")

    async def handle_message(self, update: Any, context: Any) -> None:
        msg = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if not msg or not chat or not msg.text:
            return
        if user and getattr(user, "is_bot", False):
            return

        chat_id = chat.id
        if not is_chat_allowed(chat_id, self.config.allowed_chat_ids):
            return

        user_name = (getattr(user, "first_name", None) or "Usuario") if user else "Usuario"
        text = msg.text.strip()
        if not text:
            return

        quoted = self._quoted_message(chat_id, msg, context.bot)
        stored = self.store.add_message(
            chat_id=chat_id,
            message_id=msg.message_id,
            user_name=user_name,
            text=text,
            is_bot=False,
        )
        await self._maybe_react(context.bot, chat_id, msg.message_id)

        is_private = getattr(chat, "type", "") == "private"
        bot_username = getattr(context.bot, "username", None)
        is_mentioned = bool(bot_username and f"@{bot_username.lower()}" in text.lower())
        reply_to = getattr(msg, "reply_to_message", None)
        reply_from = getattr(reply_to, "from_user", None) if reply_to else None
        is_reply_to_bot = bool(reply_from and reply_from.id == context.bot.id)

        intervention = decide_live_intervention(
            config=self.config,
            store=self.store,
            chat_id=chat_id,
            text=text,
            is_private=is_private,
            is_mentioned=is_mentioned,
            is_reply_to_bot=is_reply_to_bot,
            rng=self.rng,
        )
        if intervention == InterventionType.NONE:
            if self.config.memory_enabled and self.store.needs_memory_refresh(
                chat_id, self.config.memory_update_every_messages
            ):
                asyncio.create_task(self.refresh_chat_memory(chat_id, force=False))
            return

        if self.busy_semaphore.locked():
            logger.info("[BUSY] chat=%s dropped mode=%s", chat_id, intervention.value)
            if intervention == InterventionType.DIRECT_REPLY and self.config.notify_when_busy:
                await msg.reply_text(self.config.busy_reply)
            return

        async with self.busy_semaphore:
            recent = self.store.get_recent_messages(chat_id, self.config.prompt_context_messages)
            group_memory = self.store.get_memory(chat_id) if self.config.memory_enabled else ""
            is_summary = intervention == InterventionType.RANDOM_GROUP_SUMMARY
            reply_to_id = None if is_summary else msg.message_id

            if self._should_use_image(intervention):
                img_result = await self._try_send_contextual_image(
                    bot=context.bot,
                    chat_id=chat_id,
                    context_messages=recent,
                    target_message=None if is_summary else stored,
                    group_memory=group_memory,
                    reply_to_message_id=reply_to_id,
                    tag="REPLY",
                )
                if img_result is not None:
                    sent, img_prompt = img_result
                    if not is_summary:
                        self.store.mark_replied(chat_id, stored.message_id)
                    self.store.record_intervention(chat_id)
                    sent_id = getattr(sent, "message_id", 0)
                    self.store.add_message(
                        chat_id=chat_id,
                        message_id=sent_id,
                        user_name=self._bot_name(context.bot),
                        text=img_prompt,
                        is_bot=True,
                    )
                    return

            await context.bot.send_chat_action(chat_id=chat_id, action="typing")
            t0 = time.monotonic()
            try:
                reply = await self.llm.generate(
                    intervention=intervention,
                    context_messages=recent,
                    group_memory=group_memory,
                    bot_name=self._bot_name(context.bot),
                    quoted_message=quoted,
                    insult=self._roll(self.config.insult_probability),
                )
            except Exception as exc:
                logger.warning("[LLM] error chat=%s mode=%s: %s", chat_id, intervention.value, exc)
                if intervention == InterventionType.DIRECT_REPLY and is_private:
                    await msg.reply_text("Error consultando el motor LLM local.")
                return

            llm_ms = (time.monotonic() - t0) * 1000.0
            if not reply:
                # Respuesta descartada (fuga del prompt, loro...): si le hablaban directamente,
                # contesta con la frase fija en vez de quedarse callado.
                if intervention != InterventionType.DIRECT_REPLY or not self.config.fallback_reply.strip():
                    return
                reply = self.config.fallback_reply.strip()

            use_voice = self._should_use_voice(intervention)
            logger.info(
                "[REPLY] chat=%s mode=%s llm_ms=%.0f chars=%d voice=%s",
                chat_id,
                intervention.value,
                llm_ms,
                len(reply),
                use_voice,
            )
            sent = await self._deliver_response(
                bot=context.bot,
                chat_id=chat_id,
                text=reply,
                reply_to_message_id=reply_to_id,
                use_voice=use_voice,
                msg_obj=None if is_summary else msg,
            )
            if not is_summary:
                self.store.mark_replied(chat_id, stored.message_id)

            self.store.record_intervention(chat_id)
            sent_id = getattr(sent, "message_id", 0)
            self.store.add_message(
                chat_id=chat_id,
                message_id=sent_id,
                user_name=self._bot_name(context.bot),
                text=reply,
                is_bot=True,
            )

    async def run_delayed_cycle(self, bot: Any, now: float | None = None) -> bool:
        """Ejecuta una iteración del selector diferido. Devuelve True si publicó un mensaje."""
        if self.busy_semaphore.locked():
            return False

        selected = select_delayed_intervention(
            config=self.config,
            store=self.store,
            now=now,
            rng=self.rng,
        )
        if selected is None:
            return False

        chat_id, intervention, target_msg = selected

        async with self.busy_semaphore:
            if intervention == InterventionType.DELAYED_PAST_REPLY and target_msg is not None:
                ctx_messages = self.store.get_context_around_message(
                    chat_id, target_msg.message_id, self.config.prompt_context_messages
                )
            else:
                ctx_messages = self.store.get_recent_messages(
                    chat_id, self.config.prompt_context_messages
                )

            group_memory = self.store.get_memory(chat_id) if self.config.memory_enabled else ""
            reply_to_id = (
                target_msg.message_id
                if (intervention == InterventionType.DELAYED_PAST_REPLY and target_msg is not None)
                else None
            )

            if self._should_use_image(intervention):
                img_result = await self._try_send_contextual_image(
                    bot=bot,
                    chat_id=chat_id,
                    context_messages=ctx_messages,
                    target_message=target_msg if reply_to_id is not None else None,
                    group_memory=group_memory,
                    reply_to_message_id=reply_to_id,
                    tag="DELAYED",
                )
                if img_result is not None:
                    sent, img_prompt = img_result
                    if reply_to_id is not None:
                        self.store.mark_replied(chat_id, reply_to_id)
                    self.store.record_delayed_reply(chat_id, timestamp=now)
                    sent_id = getattr(sent, "message_id", 0)
                    self.store.add_message(
                        chat_id=chat_id,
                        message_id=sent_id,
                        user_name=self._bot_name(bot),
                        text=img_prompt,
                        timestamp=now,
                        is_bot=True,
                    )
                    return True

            t0 = time.monotonic()
            try:
                await bot.send_chat_action(chat_id=chat_id, action="typing")
                reply = await self.llm.generate(
                    intervention=intervention,
                    context_messages=ctx_messages,
                    target_message=target_msg,
                    group_memory=group_memory,
                    bot_name=self._bot_name(bot),
                    insult=self._roll(self.config.insult_probability),
                )
            except Exception as exc:
                logger.warning("[DELAYED] error LLM chat=%s: %s", chat_id, exc)
                return False

            llm_ms = (time.monotonic() - t0) * 1000.0
            if not reply:
                return False

            use_voice = self._should_use_voice(intervention)
            logger.info(
                "[DELAYED] chat=%s mode=%s target_msg=%s llm_ms=%.0f chars=%d voice=%s",
                chat_id,
                intervention.value,
                reply_to_id,
                llm_ms,
                len(reply),
                use_voice,
            )

            try:
                sent = await self._deliver_response(
                    bot=bot,
                    chat_id=chat_id,
                    text=reply,
                    reply_to_message_id=reply_to_id,
                    use_voice=use_voice,
                )
                if reply_to_id is not None:
                    self.store.mark_replied(chat_id, reply_to_id)
            except Exception as exc:
                logger.warning("No se pudo enviar respuesta diferida en chat %s: %s", chat_id, exc)
                return False

            self.store.record_delayed_reply(chat_id, timestamp=now)
            sent_id = getattr(sent, "message_id", 0)
            self.store.add_message(
                chat_id=chat_id,
                message_id=sent_id,
                user_name=self._bot_name(bot),
                text=reply,
                timestamp=now,
                is_bot=True,
            )
            return True

    async def delayed_loop(self, bot: Any) -> None:
        """Loop asíncrono en segundo plano para respuestas diferidas a mensajes pasados."""
        logger.info("Loop de intervenciones diferidas iniciado.")
        while True:
            interval = max(10, self.config.delayed_reply_check_interval_seconds)
            await asyncio.sleep(interval)
            try:
                await self.run_memory_maintenance()
                await self.run_delayed_cycle(bot)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Fallo no esperado en delayed_loop: %s", exc)
