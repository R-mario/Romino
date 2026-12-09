from __future__ import annotations

import unittest
from typing import Any

from bot.config import BotConfig
from bot.context import StoredMessage
from bot.llm_client import (
    LlamaClient,
    build_chat_messages,
    clean_reply,
    find_leak,
    shorten_reply,
    strip_speaker_labels,
)
from bot.triggers import InterventionType


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeHttpClient:
    def __init__(self, get_resp: _FakeResponse, post_resp: _FakeResponse) -> None:
        self.get_resp = get_resp
        self.post_resp = post_resp
        self.last_post_json: dict[str, Any] | None = None

    async def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        return self.get_resp

    async def post(self, url: str, json: dict[str, Any], **kwargs: Any) -> _FakeResponse:
        self.last_post_json = json
        return self.post_resp


class TestLlamaClient(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.config = BotConfig(telegram_bot_token="123:abc", max_tokens=110)
        self.msgs = [
            StoredMessage(1, -1001, "Ana", "Qué película vemos?", 100.0),
            StoredMessage(2, -1001, "Luis", "Alguna de ciencia ficción", 110.0),
        ]

    def test_clean_reply_strips_prefixes_and_quotes(self) -> None:
        self.assertEqual(clean_reply('  Bot: "Vamos con Dune"  '), "Vamos con Dune")
        self.assertEqual(clean_reply("Asistente: Perfecto"), "Perfecto")

    def test_shorten_reply_limits_sentences_and_joins_lines(self) -> None:
        text = "Me encanta Dune! La primera es mejor. Y la música brutal.\n\n1. Arrakis\n2. Paul"
        self.assertEqual(
            shorten_reply(text, max_sentences=2, max_chars=160),
            "Me encanta Dune! La primera es mejor.",
        )

    def test_shorten_reply_keeps_short_unpunctuated_text(self) -> None:
        self.assertEqual(shorten_reply("jaja vale", max_sentences=2, max_chars=160), "jaja vale")
        self.assertEqual(
            shorten_reply("Cuesta 3.5 euros, no? Qué barato.", max_sentences=2, max_chars=160),
            "Cuesta 3.5 euros, no? Qué barato.",
        )

    def test_shorten_reply_drops_incomplete_tail_when_truncated(self) -> None:
        text = "Eso es verdad. Además creo que el tema de la"
        self.assertEqual(shorten_reply(text, max_sentences=3, max_chars=0, truncated=True), "Eso es verdad.")
        self.assertEqual(shorten_reply(text, max_sentences=3, max_chars=0, truncated=False), text)

    def test_shorten_reply_char_limit(self) -> None:
        long_second = "Frase corta. " + "Una frase larguísima " * 10 + "."
        self.assertEqual(shorten_reply(long_second, max_sentences=2, max_chars=80), "Frase corta.")
        cut = shorten_reply("palabra " * 40, max_sentences=2, max_chars=60)
        self.assertLessEqual(len(cut), 60)
        self.assertTrue(cut.endswith("palabra…"))

    def test_shorten_reply_zero_disables_limits(self) -> None:
        self.assertEqual(shorten_reply("Hola. Qué tal. Adiós.", max_sentences=0, max_chars=0), "Hola. Qué tal. Adiós.")

    def test_build_chat_messages_modes(self) -> None:
        summary_msgs = build_chat_messages(
            config=self.config,
            intervention=InterventionType.RANDOM_GROUP_SUMMARY,
            context_messages=self.msgs,
            bot_name="Romino",
        )
        self.assertEqual(summary_msgs[0]["role"], "system")
        # Las instrucciones van en el sistema; el usuario solo ve la conversación, sin etiquetas
        self.assertIn(self.config.summary_intervention_instruction, summary_msgs[0]["content"])
        self.assertTrue(summary_msgs[0]["content"].startswith(self.config.system_prompt))
        self.assertIn('"Romino:"', summary_msgs[0]["content"])
        self.assertEqual(
            summary_msgs[1]["content"], "Ana: Qué película vemos?\nLuis: Alguna de ciencia ficción"
        )

        delayed_msgs = build_chat_messages(
            config=self.config,
            intervention=InterventionType.DELAYED_PAST_REPLY,
            context_messages=self.msgs,
            target_message=self.msgs[0],
        )
        self.assertIn(self.config.delayed_reply_instruction, delayed_msgs[0]["content"])
        # El mensaje objetivo pasa a ser el último de la conversación
        self.assertTrue(delayed_msgs[1]["content"].endswith("Ana: Qué película vemos?"))
        self.assertNotIn("Instrucción", delayed_msgs[1]["content"])

        with_mem = build_chat_messages(
            config=self.config,
            intervention=InterventionType.DIRECT_REPLY,
            context_messages=self.msgs,
            group_memory="Grupo cinéfilo fan de la ciencia ficción.",
            insult=True,
        )
        self.assertIn("Lo que sabes del grupo: Grupo cinéfilo", with_mem[0]["content"])
        self.assertIn(self.config.insult_instruction, with_mem[0]["content"])
        self.assertNotIn("cinéfilo", with_mem[1]["content"])

    def test_build_chat_messages_quoted_and_sanitized_context(self) -> None:
        old_bot = StoredMessage(5, -1001, "Romino", "las pizzas con piña son de cobardes", 50.0, is_bot=True)
        history = [
            StoredMessage(6, -1001, "Romino", "[Imagen: a cat riding a bike]", 60.0, is_bot=True),
            StoredMessage(7, -1001, "Romino", "Instrucción: haz un comentario corto", 70.0, is_bot=True),
            StoredMessage(8, -1001, "Ana", "eso qué significa?", 80.0),
        ]
        msgs = build_chat_messages(
            config=self.config,
            intervention=InterventionType.DIRECT_REPLY,
            context_messages=history,
            quoted_message=old_bot,
        )
        self.assertEqual(
            msgs[1]["content"],
            "Romino: las pizzas con piña son de cobardes\n"
            "Romino: a cat riding a bike\n"
            "Ana: eso qué significa?",
        )

    def test_strip_speaker_labels(self) -> None:
        names = ["Romino", "Ana", "Luis"]
        self.assertEqual(strip_speaker_labels("Romino: pues vale", names), "pues vale")
        self.assertEqual(strip_speaker_labels("Ana: Romino: jaja", names), "jaja")
        self.assertEqual(
            strip_speaker_labels("qué dices tío\nAna: pues eso\nLuis: ya", names), "qué dices tío"
        )
        self.assertEqual(strip_speaker_labels("jaja vale Luis: no", names), "jaja vale")
        self.assertEqual(strip_speaker_labels("a las 10:30 en mi casa", names), "a las 10:30 en mi casa")

    def test_find_leak(self) -> None:
        prompts = [self.config.system_prompt, self.config.summary_intervention_instruction]
        self.assertIsNone(find_leak("dune es un rollo de arena", prompt_texts=prompts))
        self.assertIsNotNone(find_leak("Instrucción: haz un comentario", prompt_texts=prompts))
        self.assertIsNotNone(find_leak("Como IA no tengo opinión", prompt_texts=prompts))
        self.assertIsNotNone(find_leak("Lo siento, no puedo insultar a nadie", prompt_texts=prompts))
        self.assertIsNotNone(find_leak("[Imagen: a cat]", prompt_texts=prompts))
        self.assertIsNotNone(find_leak("", prompt_texts=prompts))
        # Copia literal de un trozo del prompt del sistema
        self.assertIsNotNone(
            find_leak("hablas en español de españa como en un chat", prompt_texts=prompts)
        )
        # Loro: repite un mensaje del contexto
        self.assertIsNotNone(
            find_leak("Alguna de ciencia ficción!", prompt_texts=prompts, context_messages=self.msgs)
        )

    async def test_health_and_generate(self) -> None:
        fake_http = _FakeHttpClient(
            get_resp=_FakeResponse(200, {"status": "ok"}),
            post_resp=_FakeResponse(
                200,
                {"choices": [{"message": {"content": "Bot: Interstellar nunca falla."}}]},
            ),
        )
        client = LlamaClient(self.config, http_client=fake_http)

        ok, latency = await client.check_health()
        self.assertTrue(ok)
        self.assertGreaterEqual(latency, 0.0)

        reply = await client.generate(
            intervention=InterventionType.DIRECT_REPLY,
            context_messages=self.msgs,
        )
        self.assertEqual(reply, "Interstellar nunca falla.")
        assert fake_http.last_post_json is not None
        self.assertTrue(fake_http.last_post_json["cache_prompt"])
        self.assertEqual(fake_http.last_post_json["max_tokens"], 110)

    async def test_generate_retries_on_leak_and_gives_up(self) -> None:
        class _SeqHttp:
            def __init__(self, contents: list[str]) -> None:
                self.contents = list(contents)
                self.payloads: list[dict[str, Any]] = []

            async def post(self, url: str, json: dict[str, Any], **kwargs: Any) -> _FakeResponse:
                self.payloads.append(json)
                content = self.contents.pop(0)
                return _FakeResponse(200, {"choices": [{"message": {"content": content}}]})

        http = _SeqHttp(["Instrucción: suelta un comentario", "Romino: pues yo veo Shrek"])
        client = LlamaClient(self.config, http_client=http)
        reply = await client.generate(
            intervention=InterventionType.DIRECT_REPLY,
            context_messages=self.msgs,
            bot_name="Romino",
            insult=True,
        )
        self.assertEqual(reply, "pues yo veo Shrek")
        self.assertEqual(len(http.payloads), 2)
        self.assertEqual(http.payloads[0]["min_p"], self.config.min_p)
        # El insulto solo se pide en el primer intento
        self.assertIn(self.config.insult_instruction, http.payloads[0]["messages"][0]["content"])
        self.assertNotIn(self.config.insult_instruction, http.payloads[1]["messages"][0]["content"])

        http_bad = _SeqHttp(["Conversación reciente: Ana: hola", "Alguna de ciencia ficción"])
        client_bad = LlamaClient(self.config, http_client=http_bad)
        self.assertEqual(
            await client_bad.generate(
                intervention=InterventionType.DIRECT_REPLY, context_messages=self.msgs
            ),
            "",
        )

    async def test_health_error_returns_false(self) -> None:
        fake_http = _FakeHttpClient(
            get_resp=_FakeResponse(503, {"status": "loading model"}),
            post_resp=_FakeResponse(503, {}),
        )
        client = LlamaClient(self.config, http_client=fake_http)
        ok, _ = await client.check_health()
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
