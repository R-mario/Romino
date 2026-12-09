from __future__ import annotations

from dataclasses import replace
import logging
import re
import time
from typing import Any, Sequence

from bot.config import BotConfig
from bot.context import StoredMessage
from bot.triggers import InterventionType

logger = logging.getLogger(__name__)

_LEADING_LABEL_RE = re.compile(r"^(?:bot|asistente|assistant|respuesta)\s*:\s*", re.IGNORECASE)
_GENERIC_SPEAKERS = ("bot", "asistente", "assistant", "respuesta", "usuario", "user")

# Fragmentos que delatan que el modelo está repitiendo el prompt, imitando el formato de
# la conversación o hablando como asistente. Si aparecen, la respuesta se descarta.
_LEAK_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"instrucci[oó]n",
        r"conversaci[oó]n reciente",
        r"memoria del grupo",
        r"contexto previo",
        r"lo que sabes del grupo",
        r"mensaje anterior al que",
        r"m[aá]ximo \d+ palabras",
        r"las l[ií]neas que empiezan",
        r"\[imagen",
        r"\bcomo (?:una )?ia\b",
        r"\bsoy (?:una )?ia\b",
        r"modelo de lenguaje",
        r"asistente virtual",
        r"\bcomo asistente\b",
        r"en qu[eé] puedo ayudar",
        r"lo siento,? (?:pero )?no puedo",
        r"no puedo (?:ayudar|cumplir|hacer eso|responder)",
        r"no es apropiado",
    )
]
_IMAGE_TAG_RE = re.compile(r"^\[imagen:\s*(.*?)\]?$", re.IGNORECASE | re.DOTALL)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def strip_speaker_labels(text: str, names: Sequence[str]) -> str:
    """Quita 'Nombre:' al principio y corta si el modelo empieza a escribir el turno de otro.

    Los modelos pequeños tienden a continuar el formato de la conversación ("Ana: ...")
    en vez de hablar solo por sí mismos.
    """
    candidates = {n.strip() for n in (*names, *_GENERIC_SPEAKERS) if n and n.strip()}
    if not candidates:
        return text.strip()
    alternation = "|".join(re.escape(n) for n in sorted(candidates, key=len, reverse=True))
    leading = re.compile(rf"^\s*(?:{alternation})\s*:\s*", re.IGNORECASE)
    later = re.compile(rf"(?:^|\s)(?:{alternation})\s*:", re.IGNORECASE)

    result = text.strip()
    while True:
        stripped = leading.sub("", result, count=1)
        if stripped == result:
            break
        result = stripped
    match = later.search(result)
    if match:
        result = result[: match.start()]
    return result.strip()


def find_leak(
    reply: str,
    *,
    prompt_texts: Sequence[str],
    context_messages: Sequence[StoredMessage] = (),
    ngram: int = 5,
) -> str | None:
    """Devuelve el motivo si la respuesta no se debe enviar, o None si es válida."""
    if not reply.strip():
        return "vacía"
    for pattern in _LEAK_PATTERNS:
        if pattern.search(reply):
            return f"marcador {pattern.pattern!r}"

    words = _norm(reply).split()
    if len(words) >= ngram:
        prompt_norm = [_norm(t) for t in prompt_texts if t]
        for i in range(len(words) - ngram + 1):
            gram = " ".join(words[i : i + ngram])
            if any(gram in p for p in prompt_norm):
                return f"copia el prompt ({gram!r})"

    # Loro: repite un mensaje reciente (de otro o propio) casi literalmente
    reply_norm = " ".join(words)
    for msg in context_messages:
        other = _norm(msg.text)
        if not other:
            continue
        if reply_norm == other:
            return f"repite el mensaje de {msg.user_name}"
        if len(reply_norm) >= 20 and len(other) >= 20 and (reply_norm in other or other in reply_norm):
            return f"repite el mensaje de {msg.user_name}"
    return None


def _sanitize_context(messages: Sequence[StoredMessage]) -> list[StoredMessage]:
    """Limpia el historial antes de mandarlo al modelo.

    - Las imágenes antiguas guardadas como "[Imagen: prompt]" pasan a ser solo el prompt.
    - Se descartan mensajes del bot que contengan fugas (si no, el modelo las imita).
    """
    cleaned: list[StoredMessage] = []
    for msg in messages:
        if msg.is_bot:
            m = _IMAGE_TAG_RE.match(msg.text.strip())
            if m:
                msg = replace(msg, text=m.group(1).strip())
            if any(p.search(msg.text) for p in _LEAK_PATTERNS):
                continue
        cleaned.append(msg)
    return cleaned


def clean_reply(raw_text: str) -> str:
    """Limpia prefijos redundantes o comillas externas que a veces emiten modelos pequeños."""
    text = raw_text.strip()
    text = _LEADING_LABEL_RE.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "«"):
        text = text[1:-1].strip()
    return text


# Frase: texto hasta puntuación terminal (más comillas/paréntesis de cierre) seguida de espacio o fin.
_SENTENCE_RE = re.compile(r"\S.*?(?:[.!?…]+[\"'»)\]]*(?=\s|$)|$)")
_TERMINAL_PUNCT = (".", "!", "?", "…")


def shorten_reply(
    text: str,
    *,
    max_sentences: int,
    max_chars: int,
    truncated: bool = False,
) -> str:
    """Recorta una respuesta a pocas frases/caracteres para no llenar el grupo de texto.

    - Si el modelo se cortó por max_tokens (truncated), descarta la frase final incompleta.
    - Las líneas se unen en una sola (sin listas ni párrafos).
    - Límites a 0 = sin límite.
    """
    text = text.strip()
    if not text:
        return text

    sentences = [
        match.group(0).strip()
        for line in text.splitlines()
        for match in _SENTENCE_RE.finditer(line)
        if match.group(0).strip()
    ]
    if not sentences:
        return text

    if truncated and len(sentences) > 1 and not sentences[-1].endswith(_TERMINAL_PUNCT):
        sentences.pop()

    if max_sentences > 0:
        sentences = sentences[:max_sentences]

    if max_chars > 0:
        kept: list[str] = []
        for sentence in sentences:
            candidate = " ".join([*kept, sentence])
            if len(candidate) > max_chars:
                break
            kept.append(sentence)
        if kept:
            sentences = kept
        else:
            # Ni la primera frase cabe: cortar por palabra y marcar con elipsis.
            first = sentences[0]
            cut = first[: max_chars - 1].rstrip()
            space = cut.rfind(" ")
            if space >= max_chars // 2:
                cut = cut[:space]
            sentences = [cut.rstrip(" ,;:-") + "…"]

    return " ".join(sentences)


DIRECT_REPLY_INSTRUCTION = "Contesta al último mensaje."


def _mode_instruction(config: BotConfig, intervention: InterventionType) -> str:
    if intervention in (InterventionType.RANDOM_GROUP_SUMMARY, InterventionType.DELAYED_GROUP_SUMMARY):
        return config.summary_intervention_instruction
    if intervention == InterventionType.DELAYED_PAST_REPLY:
        return config.delayed_reply_instruction
    return DIRECT_REPLY_INSTRUCTION


def _identity_line(bot_name: str) -> str:
    return f'Te llamas {bot_name}. Las líneas que empiezan por "{bot_name}:" son mensajes tuyos.'


def build_chat_messages(
    *,
    config: BotConfig,
    intervention: InterventionType,
    context_messages: Sequence[StoredMessage],
    target_message: StoredMessage | None = None,
    group_memory: str = "",
    bot_name: str = "Romino",
    quoted_message: StoredMessage | None = None,
    insult: bool = False,
) -> list[dict[str, str]]:
    """Construye el payload.

    Todas las instrucciones van en el mensaje de sistema y el mensaje de usuario es solo
    la conversación ("Nombre: texto"), sin etiquetas: así el modelo no tiene un formato
    de "Instrucción: ..." que imitar o repetir. El inicio del sistema es fijo para
    aprovechar la caché KV de llama-server.
    """
    messages = _sanitize_context(context_messages)
    known_ids = {m.message_id for m in messages}
    # Mensaje citado (reply) que ya no está en la ventana reciente: se antepone para que
    # el modelo sepa a qué se refieren.
    if quoted_message is not None and quoted_message.message_id not in known_ids:
        messages = [*_sanitize_context([quoted_message]), *messages]
    # En respuestas diferidas el mensaje objetivo debe ser el último de la conversación.
    if target_message is not None and (not messages or messages[-1].message_id != target_message.message_id):
        messages = [m for m in messages if m.message_id != target_message.message_id] + [target_message]

    system_parts = [config.system_prompt.strip(), _identity_line(bot_name)]
    if group_memory.strip():
        system_parts.append(f"Lo que sabes del grupo: {group_memory.strip()}")
    system_parts.append(_mode_instruction(config, intervention))
    if insult and config.insult_instruction.strip():
        system_parts.append(config.insult_instruction.strip())

    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": "\n".join(m.format_line() for m in messages)},
    ]


def build_memory_update_messages(
    *,
    existing_memory: str,
    recent_messages: Sequence[StoredMessage],
) -> list[dict[str, str]]:
    """Construye prompt compacto para condensar la memoria evolutiva de un grupo en 2-4 frases."""
    conversation = "\n".join(m.format_line() for m in recent_messages)
    prev = existing_memory.strip() or "(sin memoria previa)"
    user_content = (
        f"Memoria previa del grupo:\n{prev}\n\n"
        f"Mensajes recientes:\n{conversation}\n\n"
        "Actualiza la memoria del grupo en un único párrafo muy breve (máximo 4 frases en español). "
        "Conserva los nombres, de qué suele hablar cada uno, las cosas absurdas que hayan dicho "
        "y el mote de cada persona. Si alguien no tiene mote, invéntale uno corto y gracioso "
        "según lo que dice. Mantén los motes que ya existan."
    )
    return [
        {
            "role": "system",
            "content": "Resumes conversaciones de grupos de Telegram en español de forma muy concisa.",
        },
        {"role": "user", "content": user_content},
    ]


def build_image_prompt_translation_messages(raw_prompt: str) -> list[dict[str, str]]:
    """Traduce fielmente una descripción en español a un prompt visual en inglés para SD-Turbo."""
    return [
        {
            "role": "system",
            "content": (
                "Traduce fielmente al inglés la descripción de imagen del usuario para Stable Diffusion "
                "(conserva todos los sujetos, colores y escena, máximo 25 palabras). "
                "Responde SOLO con el texto en inglés, sin comillas ni explicaciones."
            ),
        },
        {"role": "user", "content": raw_prompt.strip()},
    ]


def build_contextual_image_prompt_messages(
    *,
    context_messages: Sequence[StoredMessage],
    target_message: StoredMessage | None = None,
    group_memory: str = "",
    output_spanish: bool = False,
) -> list[dict[str, str]]:
    """Construye un prompt visual inspirado en el mensaje objetivo o tema del grupo."""
    conversation = "\n".join(m.format_line() for m in context_messages)
    memory_prefix = f"Memoria del grupo:\n{group_memory.strip()}\n\n" if group_memory.strip() else ""
    lang = "ESPAÑOL" if output_spanish else "INGLÉS"
    sys_lang = "español" if output_spanish else "inglés"
    if target_message is not None:
        user_content = (
            f"{memory_prefix}"
            f"Contexto reciente:\n{conversation}\n\n"
            f"Mensaje a ilustrar:\n{target_message.format_line()}\n\n"
            f"Convierte la idea principal del mensaje a ilustrar en una escena visual concreta, "
            f"expresiva y descriptiva en {lang} para generar una imagen (máximo 25 palabras)."
        )
    else:
        user_content = (
            f"{memory_prefix}"
            f"Conversación reciente del grupo:\n{conversation}\n\n"
            f"Convierte el tema principal de esta conversación en una escena visual concreta, "
            f"expresiva y descriptiva en {lang} para generar una imagen (máximo 25 palabras)."
        )
    return [
        {
            "role": "system",
            "content": (
                f"Creas descripciones visuales cortas en {sys_lang} para generar imágenes basadas "
                "en mensajes de un chat. Describe una escena concreta con sujetos, acción y estilo. "
                f"Responde SOLO con la descripción en {sys_lang}, sin comillas ni explicaciones."
            ),
        },
        {"role": "user", "content": user_content},
    ]


class LlamaClient:
    """Cliente HTTP asíncrono persistente para la API OpenAI-compatible de llama-server."""

    def __init__(self, config: BotConfig, http_client: Any | None = None) -> None:
        self.config = config
        self._client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.config.llama_base_url,
                timeout=self.config.llm_timeout_seconds,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def check_health(self) -> tuple[bool, float]:
        """Comprueba GET /health en llama-server y devuelve (ok, latencia_ms)."""
        start = time.monotonic()
        try:
            resp = await self._get_client().get("/health", timeout=5.0)
            elapsed_ms = (time.monotonic() - start) * 1000.0
            if resp.status_code == 200:
                payload = resp.json()
                return (payload.get("status") == "ok", elapsed_ms)
            return (False, elapsed_ms)
        except Exception:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            return (False, elapsed_ms)

    async def generate(
        self,
        *,
        intervention: InterventionType,
        context_messages: Sequence[StoredMessage],
        target_message: StoredMessage | None = None,
        group_memory: str = "",
        bot_name: str = "Romino",
        quoted_message: StoredMessage | None = None,
        insult: bool = False,
        attempts: int = 2,
    ) -> str:
        """Genera una respuesta; si parece una fuga del prompt la reintenta y si no, devuelve ""."""
        speakers = [bot_name, *(m.user_name for m in context_messages)]
        if quoted_message is not None:
            speakers.append(quoted_message.user_name)
        if target_message is not None:
            speakers.append(target_message.user_name)
        # Solo los textos de instrucciones (no la memoria): citar la memoria está bien.
        prompt_texts = [
            self.config.system_prompt,
            _identity_line(bot_name),
            _mode_instruction(self.config, intervention),
            self.config.insult_instruction,
        ]
        compare_with = list(context_messages)
        if target_message is not None:
            compare_with.append(target_message)

        for attempt in range(max(1, attempts)):
            # El insulto solo en el primer intento: si el modelo se niega, se reintenta sin él.
            messages = build_chat_messages(
                config=self.config,
                intervention=intervention,
                context_messages=context_messages,
                target_message=target_message,
                group_memory=group_memory,
                bot_name=bot_name,
                quoted_message=quoted_message,
                insult=insult and attempt == 0,
            )
            payload = {
                "messages": messages,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "min_p": self.config.min_p,
                "repeat_penalty": self.config.repeat_penalty,
                "cache_prompt": True,
            }
            resp = await self._get_client().post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            raw_content = choices[0].get("message", {}).get("content", "") or ""
            reply = shorten_reply(
                strip_speaker_labels(clean_reply(raw_content), speakers),
                max_sentences=self.config.reply_max_sentences,
                max_chars=self.config.reply_max_chars,
                truncated=choices[0].get("finish_reason") == "length",
            )
            reason = find_leak(reply, prompt_texts=prompt_texts, context_messages=compare_with)
            if reason is None:
                return reply
            logger.warning(
                "[LEAK] intento=%d motivo=%s raw=%r", attempt + 1, reason, raw_content[:200]
            )
        return ""

    async def summarize_memory(
        self,
        *,
        existing_memory: str,
        recent_messages: Sequence[StoredMessage],
    ) -> str:
        """Condensa la memoria evolutiva de un grupo con baja temperatura para estabilidad."""
        messages = build_memory_update_messages(
            existing_memory=existing_memory,
            recent_messages=recent_messages,
        )
        payload = {
            "messages": messages,
            "max_tokens": 110,
            "temperature": 0.3,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "cache_prompt": False,
        }
        resp = await self._get_client().post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        raw_content = choices[0].get("message", {}).get("content", "")
        summary = clean_reply(raw_content)
        if any(p.search(summary) for p in _LEAK_PATTERNS if "memoria" not in p.pattern):
            logger.warning("[LEAK] resumen de memoria descartado: %r", summary[:200])
            return ""
        return summary

    async def translate_image_prompt(self, raw_prompt: str) -> str:
        """Traduce una descripción a un prompt corto en inglés; si falla devuelve el original."""
        messages = build_image_prompt_translation_messages(raw_prompt)
        payload = {
            "messages": messages,
            "max_tokens": 60,
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "cache_prompt": False,
        }
        resp = await self._get_client().post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return raw_prompt.strip()
        raw_content = choices[0].get("message", {}).get("content", "")
        translated = clean_reply(raw_content).replace("\n", " ").strip()
        return translated or raw_prompt.strip()

    async def generate_image_prompt(
        self,
        *,
        context_messages: Sequence[StoredMessage],
        target_message: StoredMessage | None = None,
        group_memory: str = "",
        output_spanish: bool = False,
    ) -> str:
        """Genera un prompt visual basado en un mensaje concreto o el contexto del grupo."""
        messages = build_contextual_image_prompt_messages(
            context_messages=context_messages,
            target_message=target_message,
            group_memory=group_memory,
            output_spanish=output_spanish,
        )
        payload = {
            "messages": messages,
            "max_tokens": 60,
            "temperature": 0.5,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "cache_prompt": False,
        }
        resp = await self._get_client().post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        raw_content = choices[0].get("message", {}).get("content", "")
        return clean_reply(raw_content).replace("\n", " ").strip()
