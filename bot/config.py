from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def parse_env_file(path: Path) -> dict[str, str]:
    """Lee un archivo .env sencillo sin dependencias externas."""
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def load_runtime_overrides(path: Path) -> dict[str, Any]:
    """Carga ajustes persistidos por /config si existe runtime_overrides.json."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_runtime_overrides(path: Path, overrides: Mapping[str, Any]) -> None:
    """Guarda ajustes en caliente de forma atómica para sobrevivir reinicios."""
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(dict(overrides), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _parse_bool(raw: str, default: bool) -> bool:
    if not raw:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "si", "sí", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Valor booleano inválido: {raw!r}")


def _parse_int_set(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    result: set[int] = set()
    for item in raw.split(","):
        cleaned = item.strip()
        if cleaned:
            result.add(int(cleaned))
    return result


def _parse_keywords(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    return tuple(k.strip().lower() for k in raw.split(",") if k.strip())


def _validate_probability(name: str, value: float) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} debe estar entre 0.0 y 1.0 (recibido: {value})")
    return value


def _validate_non_negative(name: str, value: int | float) -> None:
    if value < 0:
        raise ValueError(f"{name} no puede ser negativo (recibido: {value})")


@dataclass
class BotConfig:
    telegram_bot_token: str
    allowed_chat_ids: set[int] = field(default_factory=set)
    admin_user_id: int | None = None

    # Motor LLM
    llama_base_url: str = "http://127.0.0.1:8080"
    llama_models_dir: str = "~/models"
    llm_timeout_seconds: float = 45.0
    max_tokens: int = 60
    temperature: float = 0.95
    top_p: float = 1.0
    min_p: float = 0.08
    repeat_penalty: float = 1.05

    # Prompts (todo va en el mensaje de sistema; el mensaje de usuario es solo la conversación)
    system_prompt: str = (
        "Eres Romino, un integrante de un grupo de amigos de Telegram. "
        "Hablas en español de España, como en un chat: frases cortas, sin listas ni explicaciones. "
        "Eres bastante estúpido."
    )
    summary_intervention_instruction: str = (
        "Suelta un comentario sobre lo que se está hablando en el grupo."
    )
    delayed_reply_instruction: str = "Contesta al último mensaje."
    insult_instruction: str = "Esta vez mete un insulto bruto en tu respuesta."
    insult_probability: float = 0.15
    # Frases fijas: cuando el motor está ocupado y cuando la respuesta generada no es válida
    busy_reply: str = "os quereis callar fillos de puta"
    fallback_reply: str = "Yo soy Romino Empeños."

    # Recorte duro de las respuestas generadas (0 = sin límite)
    reply_max_sentences: int = 2
    reply_max_chars: int = 160

    # Contexto
    max_context_messages: int = 15
    prompt_context_messages: int = 6
    max_message_chars: int = 280

    # Triggers e intervenciones
    direct_reply_enabled: bool = True
    mention_probability: float = 1.0
    reply_to_bot_probability: float = 1.0
    keywords: tuple[str, ...] = ()
    group_cooldown_seconds: int = 15
    random_reply_probability: float = 0.05
    summary_intervention_ratio: float = 0.40

    # Intervenciones diferidas
    delayed_reply_enabled: bool = True
    delayed_reply_check_interval_seconds: int = 300
    delayed_reply_probability: float = 0.15
    delayed_reply_min_age_seconds: int = 300
    delayed_reply_max_age_seconds: int = 7200
    delayed_reply_cooldown_seconds: int = 1800
    delayed_summary_ratio: float = 0.25

    # Reacciones con emoji al azar (sin LLM ni contexto)
    reaction_probability: float = 0.03

    # Concurrencia
    notify_when_busy: bool = True

    # Síntesis de voz local (bark.cpp GGML bajo demanda)
    tts_enabled: bool = True
    bark_bin: str = "~/bin/bark-main"
    bark_model_path: str = "~/models/bark-small_weights-q4_0.bin"
    bark_threads: int = 8
    bark_decode_threads: int = 0
    bark_timeout_seconds: float = 240.0
    tts_max_total_seconds: float = 180.0
    tts_audio_filters: bool = True
    voice_reply_probability: float = 0.10
    delayed_voice_probability: float = 0.35
    tts_max_chars: int = 220
    tts_chunk_max_chars: int = 75
    tts_max_chunks: int = 3
    tts_send_text_caption: bool = False

    # Generación de imágenes local (stable-diffusion.cpp SD-Turbo GGUF bajo demanda)
    image_gen_enabled: bool = True
    sd_bin: str = "~/bin/sd-cli"
    sd_model_path: str = "~/models/sd_turbo-q4_0.gguf"
    sd_taesd_path: str = "~/models/taesd.safetensors"
    sd_threads: int = 8
    sd_timeout_seconds: float = 240.0
    sd_width: int = 384
    sd_height: int = 384
    sd_steps: int = 3
    sd_cfg_scale: float = 1.0
    sd_translate_prompt: bool = True
    translator_model_dir: str = "~/models/translate-es_en"
    translator_threads: int = 4
    image_reply_probability: float = 0.03
    delayed_image_probability: float = 0.10
    image_send_text_caption: bool = False

    # Persistencia de estado, historial y ajustes en caliente (/config)
    memory_enabled: bool = True
    memory_update_every_messages: int = 20
    memory_max_chars: int = 450
    archive_chats_jsonl: bool = True
    overrides_path: Path | None = None
    env_path: Path | None = None
    context_state_path: Path | None = None
    archive_dir: Path | None = None

    def validate(self) -> None:
        if not self.telegram_bot_token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN es obligatorio.")
        if self.max_tokens <= 0:
            raise ValueError("MAX_TOKENS debe ser mayor que 0.")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS debe ser mayor que 0.")
        if self.max_context_messages <= 0:
            raise ValueError("MAX_CONTEXT_MESSAGES debe ser mayor que 0.")
        if self.prompt_context_messages <= 0:
            raise ValueError("PROMPT_CONTEXT_MESSAGES debe ser mayor que 0.")
        if self.prompt_context_messages > self.max_context_messages:
            raise ValueError("PROMPT_CONTEXT_MESSAGES no puede superar MAX_CONTEXT_MESSAGES.")
        if self.max_message_chars < 20:
            raise ValueError("MAX_MESSAGE_CHARS debe ser al menos 20.")
        if self.temperature <= 0:
            raise ValueError("TEMPERATURE debe ser mayor que 0.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("TOP_P debe estar entre 0 (excluido) y 1.0.")
        _validate_probability("MIN_P", self.min_p)
        if self.repeat_penalty <= 0:
            raise ValueError("REPEAT_PENALTY debe ser mayor que 0.")
        if self.reply_max_sentences < 0:
            raise ValueError("REPLY_MAX_SENTENCES no puede ser negativo (0 = sin límite).")
        if self.reply_max_chars != 0 and self.reply_max_chars < 20:
            raise ValueError("REPLY_MAX_CHARS debe ser 0 (sin límite) o al menos 20.")

        _validate_probability("MENTION_PROBABILITY", self.mention_probability)
        _validate_probability("REPLY_TO_BOT_PROBABILITY", self.reply_to_bot_probability)
        _validate_probability("RANDOM_REPLY_PROBABILITY", self.random_reply_probability)
        _validate_probability("SUMMARY_INTERVENTION_RATIO", self.summary_intervention_ratio)
        _validate_probability("DELAYED_REPLY_PROBABILITY", self.delayed_reply_probability)
        _validate_probability("DELAYED_SUMMARY_RATIO", self.delayed_summary_ratio)
        _validate_probability("VOICE_REPLY_PROBABILITY", self.voice_reply_probability)
        _validate_probability("DELAYED_VOICE_PROBABILITY", self.delayed_voice_probability)
        _validate_probability("IMAGE_REPLY_PROBABILITY", self.image_reply_probability)
        _validate_probability("DELAYED_IMAGE_PROBABILITY", self.delayed_image_probability)
        _validate_probability("INSULT_PROBABILITY", self.insult_probability)
        _validate_probability("REACTION_PROBABILITY", self.reaction_probability)

        if self.bark_threads <= 0:
            raise ValueError("BARK_THREADS debe ser mayor que 0.")
        if self.bark_decode_threads < 0:
            raise ValueError("BARK_DECODE_THREADS no puede ser negativo.")
        if self.bark_timeout_seconds <= 0:
            raise ValueError("BARK_TIMEOUT_SECONDS debe ser mayor que 0.")
        if self.tts_max_total_seconds <= 0:
            raise ValueError("TTS_MAX_TOTAL_SECONDS debe ser mayor que 0.")
        if self.tts_max_chars < 20:
            raise ValueError("TTS_MAX_CHARS debe ser al menos 20.")
        if self.tts_chunk_max_chars < 20:
            raise ValueError("TTS_CHUNK_MAX_CHARS debe ser al menos 20.")
        if self.tts_max_chunks < 1:
            raise ValueError("TTS_MAX_CHUNKS debe ser al menos 1.")
        if self.sd_threads <= 0:
            raise ValueError("SD_THREADS debe ser mayor que 0.")
        if self.sd_timeout_seconds <= 0:
            raise ValueError("SD_TIMEOUT_SECONDS debe ser mayor que 0.")
        if self.sd_width < 256 or self.sd_width > 768 or self.sd_width % 64 != 0:
            raise ValueError("SD_WIDTH debe ser múltiplo de 64 entre 256 y 768.")
        if self.sd_height < 256 or self.sd_height > 768 or self.sd_height % 64 != 0:
            raise ValueError("SD_HEIGHT debe ser múltiplo de 64 entre 256 y 768.")
        if self.sd_steps < 1 or self.sd_steps > 20:
            raise ValueError("SD_STEPS debe estar entre 1 y 20.")
        if self.sd_cfg_scale < 1.0:
            raise ValueError("SD_CFG_SCALE debe ser al menos 1.0.")
        if self.translator_threads <= 0:
            raise ValueError("TRANSLATOR_THREADS debe ser mayor que 0.")
        if self.memory_update_every_messages < 2:
            raise ValueError("MEMORY_UPDATE_EVERY_MESSAGES debe ser al menos 2.")
        if self.memory_max_chars < 80:
            raise ValueError("MEMORY_MAX_CHARS debe ser al menos 80.")

        _validate_non_negative("GROUP_COOLDOWN_SECONDS", self.group_cooldown_seconds)
        _validate_non_negative("DELAYED_REPLY_MIN_AGE_SECONDS", self.delayed_reply_min_age_seconds)
        _validate_non_negative("DELAYED_REPLY_MAX_AGE_SECONDS", self.delayed_reply_max_age_seconds)
        _validate_non_negative("DELAYED_REPLY_COOLDOWN_SECONDS", self.delayed_reply_cooldown_seconds)

        if self.delayed_reply_check_interval_seconds <= 0:
            raise ValueError("DELAYED_REPLY_CHECK_INTERVAL_SECONDS debe ser mayor que 0.")
        if self.delayed_reply_min_age_seconds > self.delayed_reply_max_age_seconds:
            raise ValueError(
                "DELAYED_REPLY_MIN_AGE_SECONDS no puede ser mayor que DELAYED_REPLY_MAX_AGE_SECONDS."
            )

    def apply_overrides_dict(self, overrides: Mapping[str, Any]) -> None:
        """Aplica overrides persistidos previamente tras validar su coherencia."""
        backup: dict[str, Any] = {}
        protected = {"telegram_bot_token", "overrides_path", "env_path", "context_state_path", "archive_dir"}
        for attr, val in overrides.items():
            if hasattr(self, attr) and attr not in protected:
                backup[attr] = getattr(self, attr)
                setattr(self, attr, val)
        try:
            self.validate()
        except Exception:
            for attr, old_val in backup.items():
                setattr(self, attr, old_val)
            raise

    @classmethod
    def from_mapping(
        cls,
        env: Mapping[str, str],
        *,
        overrides_path: Path | None = None,
        env_path: Path | None = None,
        context_state_path: Path | None = None,
        archive_dir: Path | None = None,
    ) -> BotConfig:
        def get(key: str, default: str = "") -> str:
            return env.get(key, default).strip()

        admin_raw = get("ADMIN_USER_ID")
        cfg = cls(
            telegram_bot_token=get("TELEGRAM_BOT_TOKEN"),
            allowed_chat_ids=_parse_int_set(get("ALLOWED_CHAT_IDS")),
            admin_user_id=int(admin_raw) if admin_raw else None,
            llama_base_url=get("LLAMA_BASE_URL", "http://127.0.0.1:8080").rstrip("/"),
            llama_models_dir=get("LLAMA_MODELS_DIR") or cls.llama_models_dir,
            llm_timeout_seconds=float(get("LLM_TIMEOUT_SECONDS", "45")),
            max_tokens=int(get("MAX_TOKENS", "60")),
            temperature=float(get("TEMPERATURE", "0.95")),
            top_p=float(get("TOP_P", "1.0")),
            min_p=float(get("MIN_P", "0.08")),
            repeat_penalty=float(get("REPEAT_PENALTY", "1.05")),
            system_prompt=get("SYSTEM_PROMPT") or cls.system_prompt,
            summary_intervention_instruction=(
                get("SUMMARY_INTERVENTION_INSTRUCTION") or cls.summary_intervention_instruction
            ),
            delayed_reply_instruction=(
                get("DELAYED_REPLY_INSTRUCTION") or cls.delayed_reply_instruction
            ),
            insult_instruction=get("INSULT_INSTRUCTION") or cls.insult_instruction,
            insult_probability=float(get("INSULT_PROBABILITY", "0.15")),
            busy_reply=get("BUSY_REPLY") or cls.busy_reply,
            fallback_reply=get("FALLBACK_REPLY") or cls.fallback_reply,
            reply_max_sentences=int(get("REPLY_MAX_SENTENCES", "2")),
            reply_max_chars=int(get("REPLY_MAX_CHARS", "160")),
            max_context_messages=int(get("MAX_CONTEXT_MESSAGES", "15")),
            prompt_context_messages=int(get("PROMPT_CONTEXT_MESSAGES", "6")),
            max_message_chars=int(get("MAX_MESSAGE_CHARS", "280")),
            direct_reply_enabled=_parse_bool(get("DIRECT_REPLY_ENABLED"), True),
            mention_probability=float(get("MENTION_PROBABILITY", "1.0")),
            reply_to_bot_probability=float(get("REPLY_TO_BOT_PROBABILITY", "1.0")),
            keywords=_parse_keywords(get("KEYWORDS")),
            group_cooldown_seconds=int(get("GROUP_COOLDOWN_SECONDS", "15")),
            random_reply_probability=float(get("RANDOM_REPLY_PROBABILITY", "0.05")),
            summary_intervention_ratio=float(get("SUMMARY_INTERVENTION_RATIO", "0.40")),
            delayed_reply_enabled=_parse_bool(get("DELAYED_REPLY_ENABLED"), True),
            delayed_reply_check_interval_seconds=int(
                get("DELAYED_REPLY_CHECK_INTERVAL_SECONDS", "300")
            ),
            delayed_reply_probability=float(get("DELAYED_REPLY_PROBABILITY", "0.15")),
            delayed_reply_min_age_seconds=int(get("DELAYED_REPLY_MIN_AGE_SECONDS", "300")),
            delayed_reply_max_age_seconds=int(get("DELAYED_REPLY_MAX_AGE_SECONDS", "7200")),
            delayed_reply_cooldown_seconds=int(get("DELAYED_REPLY_COOLDOWN_SECONDS", "1800")),
            delayed_summary_ratio=float(get("DELAYED_SUMMARY_RATIO", "0.25")),
            reaction_probability=float(get("REACTION_PROBABILITY", "0.03")),
            notify_when_busy=_parse_bool(get("NOTIFY_WHEN_BUSY"), True),
            tts_enabled=_parse_bool(get("TTS_ENABLED"), True),
            bark_bin=get("BARK_BIN") or cls.bark_bin,
            bark_model_path=get("BARK_MODEL_PATH") or cls.bark_model_path,
            bark_threads=int(get("BARK_THREADS", "8")),
            bark_decode_threads=int(get("BARK_DECODE_THREADS", "0")),
            bark_timeout_seconds=float(get("BARK_TIMEOUT_SECONDS", "240")),
            tts_max_total_seconds=float(get("TTS_MAX_TOTAL_SECONDS", "180")),
            tts_audio_filters=_parse_bool(get("TTS_AUDIO_FILTERS"), True),
            voice_reply_probability=float(get("VOICE_REPLY_PROBABILITY", "0.10")),
            delayed_voice_probability=float(get("DELAYED_VOICE_PROBABILITY", "0.35")),
            tts_max_chars=int(get("TTS_MAX_CHARS", "220")),
            tts_chunk_max_chars=int(get("TTS_CHUNK_MAX_CHARS", "75")),
            tts_max_chunks=int(get("TTS_MAX_CHUNKS", "3")),
            tts_send_text_caption=_parse_bool(get("TTS_SEND_TEXT_CAPTION"), False),
            image_gen_enabled=_parse_bool(get("IMAGE_GEN_ENABLED"), True),
            sd_bin=get("SD_BIN") or cls.sd_bin,
            sd_model_path=get("SD_MODEL_PATH") or cls.sd_model_path,
            sd_taesd_path=get("SD_TAESD_PATH") or cls.sd_taesd_path,
            sd_threads=int(get("SD_THREADS", "8")),
            sd_timeout_seconds=float(get("SD_TIMEOUT_SECONDS", "240")),
            sd_width=int(get("SD_WIDTH", "384")),
            sd_height=int(get("SD_HEIGHT", "384")),
            sd_steps=int(get("SD_STEPS", "3")),
            sd_cfg_scale=float(get("SD_CFG_SCALE", "1.0")),
            sd_translate_prompt=_parse_bool(get("SD_TRANSLATE_PROMPT"), True),
            translator_model_dir=get("TRANSLATOR_MODEL_DIR") or cls.translator_model_dir,
            translator_threads=int(get("TRANSLATOR_THREADS", "4")),
            image_reply_probability=float(get("IMAGE_REPLY_PROBABILITY", "0.03")),
            delayed_image_probability=float(get("DELAYED_IMAGE_PROBABILITY", "0.10")),
            image_send_text_caption=_parse_bool(get("IMAGE_SEND_TEXT_CAPTION"), False),
            memory_enabled=_parse_bool(get("MEMORY_ENABLED"), True),
            memory_update_every_messages=int(get("MEMORY_UPDATE_EVERY_MESSAGES", "20")),
            memory_max_chars=int(get("MEMORY_MAX_CHARS", "450")),
            archive_chats_jsonl=_parse_bool(get("ARCHIVE_CHATS_JSONL"), True),
            overrides_path=overrides_path,
            env_path=env_path,
            context_state_path=context_state_path,
            archive_dir=archive_dir,
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(
        cls,
        env_path: Path | None = None,
        overrides_path: Path | None = None,
        context_state_path: Path | None = None,
        archive_dir: Path | None = None,
    ) -> BotConfig:
        target_env = env_path or Path(".env")
        target_overrides = overrides_path or (target_env.parent / "runtime_overrides.json")
        target_state = context_state_path or (target_env.parent / "context_state.json")
        target_archive = archive_dir or (target_env.parent / "history")
        merged: dict[str, str] = {}
        merged.update(parse_env_file(target_env))
        merged.update(os.environ)
        cfg = cls.from_mapping(
            merged,
            overrides_path=target_overrides,
            env_path=target_env,
            context_state_path=target_state,
            archive_dir=target_archive,
        )
        persisted = load_runtime_overrides(target_overrides)
        if persisted:
            cfg.apply_overrides_dict(persisted)
        return cfg
