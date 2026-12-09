from __future__ import annotations

import asyncio
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bot.config import BotConfig, load_runtime_overrides
from bot.context import GroupContextStore
from bot.handlers import (
    ABSURD_IMAGE_STYLES,
    REACTION_EMOJIS,
    BotController,
    apply_runtime_config,
    reset_runtime_config,
)
from bot.triggers import InterventionType


class _StubLLM:
    def __init__(self, reply: str = "Buena idea.", delay: float = 0.0) -> None:
        self.reply = reply
        self.delay = delay
        self.calls: list[dict[str, Any]] = []

    async def check_health(self) -> tuple[bool, float]:
        return (True, 12.0)

    async def generate(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.reply

    async def summarize_memory(self, **kwargs: Any) -> str:
        self.calls.append({"summarize": True, **kwargs})
        return "Grupo de amigos hablando de cine y tecnología."

    async def translate_image_prompt(self, raw_prompt: str) -> str:
        self.calls.append({"translate": raw_prompt})
        return f"english photo of {raw_prompt}"

    async def generate_image_prompt(self, **kwargs: Any) -> str:
        self.calls.append({"image_prompt": True, **kwargs})
        target = kwargs.get("target_message")
        if target is not None:
            return f"vivid photo of {target.text}"
        return "vivid group scene photo"


class _FakeBot:
    def __init__(self) -> None:
        self.id = 999
        self.username = "oneplus_bot"
        self.first_name = "OnePlusBot"
        self.actions: list[tuple[int, str]] = []
        self.sent_messages: list[dict[str, Any]] = []
        self.sent_voices: list[dict[str, Any]] = []
        self.sent_photos: list[dict[str, Any]] = []
        self.reactions: list[tuple[int, int, str]] = []
        self._next_msg_id = 500

    async def set_message_reaction(self, chat_id: int, message_id: int, reaction: str) -> None:
        self.reactions.append((chat_id, message_id, reaction))

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))

    async def send_message(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None
    ) -> Any:
        self._next_msg_id += 1
        entry = {
            "message_id": self._next_msg_id,
            "chat_id": chat_id,
            "text": text,
            "reply_to_message_id": reply_to_message_id,
        }
        self.sent_messages.append(entry)
        return SimpleNamespace(message_id=self._next_msg_id)

    async def send_voice(
        self,
        chat_id: int,
        voice: bytes,
        reply_to_message_id: int | None = None,
        caption: str | None = None,
    ) -> Any:
        self._next_msg_id += 1
        entry = {
            "message_id": self._next_msg_id,
            "chat_id": chat_id,
            "voice": voice,
            "reply_to_message_id": reply_to_message_id,
            "caption": caption,
        }
        self.sent_voices.append(entry)
        return SimpleNamespace(message_id=self._next_msg_id)

    async def send_photo(
        self,
        chat_id: int,
        photo: bytes,
        reply_to_message_id: int | None = None,
        caption: str | None = None,
    ) -> Any:
        self._next_msg_id += 1
        entry = {
            "message_id": self._next_msg_id,
            "chat_id": chat_id,
            "photo": photo,
            "reply_to_message_id": reply_to_message_id,
            "caption": caption,
        }
        self.sent_photos.append(entry)
        return SimpleNamespace(message_id=self._next_msg_id)


class _StubImageGen:
    def __init__(self, available: bool = True, fail: bool = False) -> None:
        self.available = available
        self.fail = fail
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return self.available

    async def generate_png(self, prompt: str, **kwargs: Any) -> tuple[bytes, int]:
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("sd-cli timeout")
        return (b"\x89PNG_TEST", 12345)


class _StubTTS:
    def __init__(self, available: bool = True, fail: bool = False) -> None:
        self.available = available
        self.fail = fail
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return self.available

    async def synthesize_ogg(self, text: str, **kwargs: Any) -> bytes:
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("bark timeout")
        return b"OggS_TEST_AUDIO"


class _FakeMessage:
    def __init__(
        self,
        message_id: int,
        text: str,
        reply_to_message: Any = None,
    ) -> None:
        self.message_id = message_id
        self.text = text
        self.reply_to_message = reply_to_message
        self.replies: list[str] = []

    async def reply_text(self, text: str) -> Any:
        self.replies.append(text)
        return SimpleNamespace(message_id=self.message_id + 1000)


class _FixedRng:
    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def random(self) -> float:
        return self._values.pop(0) if self._values else 0.99

    def shuffle(self, seq: list) -> None:
        return None

    def choice(self, seq: list):
        return seq[0]


class TestHandlers(unittest.IsolatedAsyncioTestCase):
    def _make_update(
        self,
        *,
        chat_id: int,
        chat_type: str,
        user_id: int,
        user_name: str,
        msg_id: int,
        text: str,
    ) -> tuple[Any, _FakeMessage]:
        msg = _FakeMessage(msg_id, text)
        update = SimpleNamespace(
            effective_message=msg,
            effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
            effective_user=SimpleNamespace(id=user_id, first_name=user_name, is_bot=False),
        )
        return update, msg

    def test_runtime_config_updates_and_rollback(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc")
        res = apply_runtime_config(cfg, "random", "0.25")
        self.assertIn("0.25", res)
        self.assertAlmostEqual(cfg.random_reply_probability, 0.25)

        res_mention = apply_runtime_config(cfg, "mention_prob", "0.6")
        self.assertIn("0.6", res_mention)
        self.assertAlmostEqual(cfg.mention_probability, 0.6)

        with self.assertRaises(ValueError):
            apply_runtime_config(cfg, "random", "2.5")
        # Rollback intacto
        self.assertAlmostEqual(cfg.random_reply_probability, 0.25)

        with self.assertRaises(ValueError):
            apply_runtime_config(cfg, "mention_prob", "-0.1")
        self.assertAlmostEqual(cfg.mention_probability, 0.6)

    async def test_group_summary_sends_standalone_message_without_reply(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            random_reply_probability=1.0,
            summary_intervention_ratio=1.0,
            group_cooldown_seconds=0,
        )
        store = GroupContextStore()
        store.add_message(-1001, 1, "Ana", "Vaya calor hace hoy", timestamp=100.0)
        llm = _StubLLM(reply="Se nota que ha llegado el verano de golpe.")
        controller = BotController(cfg, store, llm, rng=_FixedRng([0.0, 0.0]))
        bot = _FakeBot()
        ctx = SimpleNamespace(bot=bot, args=[])

        update, msg = self._make_update(
            chat_id=-1001,
            chat_type="supergroup",
            user_id=10,
            user_name="Luis",
            msg_id=2,
            text="Sí, 36 grados ahora mismo",
        )
        await controller.handle_message(update, ctx)

        self.assertEqual(msg.replies, [])
        self.assertEqual(len(bot.sent_messages), 1)
        self.assertIsNone(bot.sent_messages[0]["reply_to_message_id"])
        self.assertEqual(llm.calls[0]["intervention"], InterventionType.RANDOM_GROUP_SUMMARY)

    async def test_delayed_cycle_replies_to_past_message_and_marks_replied(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            delayed_reply_enabled=True,
            delayed_reply_probability=1.0,
            delayed_reply_min_age_seconds=300,
            delayed_reply_max_age_seconds=3600,
            delayed_reply_cooldown_seconds=600,
            delayed_summary_ratio=0.0,
            group_cooldown_seconds=0,
        )
        store = GroupContextStore()
        now = 5000.0
        store.add_message(-1001, 42, "Marta", "Me recomendáis unos cascos?", timestamp=now - 1200)
        llm = _StubLLM(reply="Llego tarde, pero unos Sony WH van muy bien.")
        controller = BotController(cfg, store, llm, rng=_FixedRng([0.0, 0.9]))
        bot = _FakeBot()

        fired = await controller.run_delayed_cycle(bot, now=now)
        self.assertTrue(fired)
        self.assertEqual(len(bot.sent_messages), 1)
        self.assertEqual(bot.sent_messages[0]["reply_to_message_id"], 42)
        self.assertEqual(llm.calls[0]["intervention"], InterventionType.DELAYED_PAST_REPLY)

        # El mensaje 42 ya queda marcado como respondido y no vuelve a salir elegible
        eligible = store.get_eligible_delayed_messages(-1001, 300, 3600, now=now + 700)
        self.assertEqual(eligible, [])

    async def test_concurrency_semaphore_drops_overlapping_request(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            notify_when_busy=True,
        )
        store = GroupContextStore()
        llm = _StubLLM(reply="Listo.", delay=0.1)
        controller = BotController(cfg, store, llm)
        bot = _FakeBot()
        ctx = SimpleNamespace(bot=bot, args=[])

        u1, m1 = self._make_update(
            chat_id=-1001,
            chat_type="group",
            user_id=1,
            user_name="Ana",
            msg_id=10,
            text="@oneplus_bot hola 1",
        )
        u2, m2 = self._make_update(
            chat_id=-1001,
            chat_type="group",
            user_id=2,
            user_name="Luis",
            msg_id=11,
            text="@oneplus_bot hola 2",
        )

        t1 = asyncio.create_task(controller.handle_message(u1, ctx))
        await asyncio.sleep(0.02)
        await controller.handle_message(u2, ctx)
        await t1

        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(m1.replies, ["Listo."])
        self.assertEqual(len(m2.replies), 1)
        self.assertEqual(m2.replies[0], cfg.busy_reply)

    async def test_cmd_config_restricted_to_admin(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc", admin_user_id=777)
        controller = BotController(cfg, GroupContextStore(), _StubLLM())

        # Usuario no admin: ignorado
        u_non_admin, m_non_admin = self._make_update(
            chat_id=100, chat_type="private", user_id=111, user_name="Otro", msg_id=1, text="/config random 0.9"
        )
        await controller.cmd_config(u_non_admin, SimpleNamespace(args=["random", "0.9"]))
        self.assertEqual(m_non_admin.replies, [])
        self.assertAlmostEqual(cfg.random_reply_probability, 0.05)

        # Admin: aplica cambio
        u_admin, m_admin = self._make_update(
            chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=2, text="/config random 0.3"
        )
        await controller.cmd_config(u_admin, SimpleNamespace(args=["random", "0.3"]))
        self.assertAlmostEqual(cfg.random_reply_probability, 0.3)
        self.assertIn("actualizado", m_admin.replies[0])

    async def test_cmd_config_persists_and_resets_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            overrides_file = Path(tmp) / "runtime_overrides.json"
            env_file.write_text(
                "TELEGRAM_BOT_TOKEN=123:abc\nADMIN_USER_ID=777\nRANDOM_REPLY_PROBABILITY=0.05\n",
                encoding="utf-8",
            )
            cfg = BotConfig.load(env_path=env_file, overrides_path=overrides_file)
            controller = BotController(cfg, GroupContextStore(), _StubLLM())

            u1, m1 = self._make_update(
                chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=1, text="/config random 0.4"
            )
            await controller.cmd_config(u1, SimpleNamespace(args=["random", "0.4"]))
            self.assertAlmostEqual(load_runtime_overrides(overrides_file)["random_reply_probability"], 0.4)
            self.assertIn("guardado", m1.replies[0])

            # Recarga simulando reinicio del teléfono
            reloaded = BotConfig.load(env_path=env_file, overrides_path=overrides_file)
            self.assertAlmostEqual(reloaded.random_reply_probability, 0.4)

            # /config reset restaura .env y borra overrides
            u2, m2 = self._make_update(
                chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=2, text="/config reset"
            )
            await controller.cmd_config(u2, SimpleNamespace(args=["reset"]))
            self.assertFalse(overrides_file.exists())
            self.assertAlmostEqual(cfg.random_reply_probability, 0.05)
            self.assertIn("restaurada", m2.replies[0])

    async def test_delayed_reply_sends_voice_when_selected_and_falls_back_on_error(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            delayed_reply_enabled=True,
            delayed_reply_probability=1.0,
            delayed_reply_min_age_seconds=300,
            delayed_reply_max_age_seconds=3600,
            delayed_reply_cooldown_seconds=0,
            delayed_summary_ratio=0.0,
            delayed_voice_probability=1.0,
            group_cooldown_seconds=0,
        )
        store = GroupContextStore()
        now = 5000.0
        store.add_message(-1001, 42, "Marta", "Habéis visto el partido?", timestamp=now - 1000)

        tts_ok = _StubTTS(available=True, fail=False)
        controller = BotController(
            cfg, store, _StubLLM(reply="Vaya remontada al final."), tts_client=tts_ok, rng=_FixedRng([0.0, 0.9, 0.0])
        )
        bot = _FakeBot()
        fired = await controller.run_delayed_cycle(bot, now=now)
        self.assertTrue(fired)
        self.assertEqual(len(bot.sent_voices), 1)
        self.assertEqual(bot.sent_voices[0]["reply_to_message_id"], 42)
        self.assertEqual(bot.sent_messages, [])

        # Si bark.cpp falla, debe hacer fallback limpio a texto
        store.add_message(-1001, 43, "Luis", "Alguien juega hoy?", timestamp=now - 900)
        tts_fail = _StubTTS(available=True, fail=True)
        controller_fail = BotController(
            cfg, store, _StubLLM(reply="Me apunto luego."), tts_client=tts_fail, rng=_FixedRng([0.0, 0.9, 0.0])
        )
        bot2 = _FakeBot()
        fired2 = await controller_fail.run_delayed_cycle(bot2, now=now)
        self.assertTrue(fired2)
        self.assertEqual(bot2.sent_voices, [])
        self.assertEqual(len(bot2.sent_messages), 1)
        self.assertEqual(bot2.sent_messages[0]["reply_to_message_id"], 43)

    async def test_cmd_voz_speaks_direct_text(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc", allowed_chat_ids={-1001})
        tts = _StubTTS(available=True)
        controller = BotController(cfg, GroupContextStore(), _StubLLM(), tts_client=tts)
        bot = _FakeBot()
        u, m = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=88, text="/voz hola [laughter]"
        )
        await controller.cmd_voz(u, SimpleNamespace(bot=bot, args=["hola", "[laughter]"]))
        self.assertEqual(tts.calls, ["hola [laughter]"])
        self.assertEqual(len(bot.sent_voices), 1)
        self.assertEqual(bot.sent_voices[0]["reply_to_message_id"], 88)

        # Sin texto ni mensaje citado muestra ayuda con alias y sonidos de Bark
        u_empty, m_empty = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=89, text="/romino_voz"
        )
        await controller.cmd_voz(u_empty, SimpleNamespace(bot=bot, args=[]))
        self.assertEqual(len(m_empty.replies), 1)
        self.assertIn("[risa]", m_empty.replies[0])
        self.assertIn("[clears throat]", m_empty.replies[0])
        self.assertIn("♪", m_empty.replies[0])

    async def test_cmd_img_translates_and_sends_photo(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            sd_translate_prompt=True,
        )
        img = _StubImageGen(available=True)
        controller = BotController(cfg, GroupContextStore(), _StubLLM(), image_client=img)
        bot = _FakeBot()
        u, m = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=90, text="/romino_img gato rojo"
        )
        await controller.cmd_img(u, SimpleNamespace(bot=bot, args=["gato", "rojo"]))
        self.assertEqual(img.calls, ["english photo of gato rojo"])
        self.assertEqual(len(bot.sent_photos), 1)
        self.assertEqual(bot.sent_photos[0]["reply_to_message_id"], 90)
        self.assertIn("seed 12345", bot.sent_photos[0]["caption"])

        # Sin texto ni cita muestra ayuda
        u_empty, m_empty = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=91, text="/romino_img"
        )
        await controller.cmd_img(u_empty, SimpleNamespace(bot=bot, args=[]))
        self.assertEqual(len(m_empty.replies), 1)
        self.assertIn("/romino_img", m_empty.replies[0])

        # Fallback a msg.text aunque context.args venga vacío y soporte de reply.caption
        u_fallback, m_fallback = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=92, text="/romino_img: bosque nevado"
        )
        await controller.cmd_img(u_fallback, SimpleNamespace(bot=bot, args=[]))
        self.assertEqual(m_fallback.replies, [])
        self.assertEqual(img.calls[-1], "english photo of bosque nevado")

        reply_photo = SimpleNamespace(text=None, caption="un perro surfista")
        msg_reply = _FakeMessage(93, "/romino_img", reply_to_message=reply_photo)
        u_reply = SimpleNamespace(
            effective_message=msg_reply,
            effective_chat=SimpleNamespace(id=-1001, type="group"),
            effective_user=SimpleNamespace(id=10, first_name="Mario", is_bot=False),
        )
        await controller.cmd_img(u_reply, SimpleNamespace(bot=bot, args=[]))
        self.assertEqual(msg_reply.replies, [])
        self.assertEqual(img.calls[-1], "english photo of un perro surfista")

        # Si hay traductor neuronal CTranslate2 disponible, tiene prioridad sobre el LLM
        class _StubCT2Translator:
            def is_available(self) -> bool:
                return True

            async def translate_es_to_en(self, text: str) -> str:
                return f"ct2:{text}"

        controller_ct2 = BotController(
            cfg,
            GroupContextStore(),
            _StubLLM(),
            image_client=img,
            translator_client=_StubCT2Translator(),  # type: ignore[arg-type]
        )
        u_ct2, m_ct2 = self._make_update(
            chat_id=-1001, chat_type="group", user_id=10, user_name="Mario", msg_id=94, text="/romino_img gato azul"
        )
        await controller_ct2.cmd_img(u_ct2, SimpleNamespace(bot=bot, args=["gato", "azul"]))
        self.assertEqual(m_ct2.replies, [])
        self.assertEqual(img.calls[-1], "ct2:gato azul")

    async def test_live_and_delayed_auto_image_with_fallback(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            image_reply_probability=1.0,
            delayed_image_probability=1.0,
            delayed_reply_enabled=True,
            delayed_reply_probability=1.0,
            delayed_reply_min_age_seconds=300,
            delayed_reply_max_age_seconds=3600,
            delayed_reply_cooldown_seconds=0,
            delayed_summary_ratio=0.0,
            group_cooldown_seconds=0,
        )
        store = GroupContextStore()
        img_ok = _StubImageGen(available=True, fail=False)
        controller = BotController(
            cfg, store, _StubLLM(reply="Fallback texto."), image_client=img_ok, rng=_FixedRng([0.0, 0.0])
        )
        bot = _FakeBot()
        ctx = SimpleNamespace(bot=bot, args=[])

        # 1) Respuesta en vivo espontánea con imagen contextualizada
        u, m = self._make_update(
            chat_id=-1001,
            chat_type="group",
            user_id=10,
            user_name="Mario",
            msg_id=50,
            text="@oneplus_bot me caí con la bici",
        )
        await controller.handle_message(u, ctx)
        self.assertEqual(len(bot.sent_photos), 1)
        self.assertEqual(bot.sent_photos[0]["reply_to_message_id"], 50)
        self.assertIsNone(bot.sent_photos[0]["caption"])
        self.assertIn("me caí con la bici", img_ok.calls[0])
        # Se añade un estilo absurdo y el prompt se guarda tal cual, sin "[Imagen: ...]"
        self.assertTrue(any(img_ok.calls[0].endswith(style) for style in ABSURD_IMAGE_STYLES))
        last_bot = store.get_recent_messages(-1001, 1)[0]
        self.assertTrue(last_bot.is_bot)
        self.assertEqual(last_bot.text, img_ok.calls[0])
        self.assertEqual(m.replies, [])

        # 2) Respuesta diferida con imagen a un mensaje pasado
        now = 6000.0
        store.add_message(-1001, 55, "Ana", "Pedimos pizza esta noche", timestamp=now - 900)
        controller_delayed = BotController(
            cfg, store, _StubLLM(reply="Fallback diferido."), image_client=img_ok, rng=_FixedRng([0.0, 0.9, 0.0])
        )
        bot_d = _FakeBot()
        fired = await controller_delayed.run_delayed_cycle(bot_d, now=now)
        self.assertTrue(fired)
        self.assertEqual(len(bot_d.sent_photos), 1)
        self.assertEqual(bot_d.sent_photos[0]["reply_to_message_id"], 55)
        self.assertIn("Pedimos pizza", img_ok.calls[-1])

        # 3) Si sd-cli falla en imagen espontánea, hace fallback limpio a texto
        img_fail = _StubImageGen(available=True, fail=True)
        controller_fail = BotController(
            cfg, store, _StubLLM(reply="Fallback texto limpio."), image_client=img_fail, rng=_FixedRng([0.0, 0.0])
        )
        bot_f = _FakeBot()
        u2, m2 = self._make_update(
            chat_id=-1001,
            chat_type="group",
            user_id=11,
            user_name="Luis",
            msg_id=60,
            text="@oneplus_bot qué tiempo hace",
        )
        await controller_fail.handle_message(u2, SimpleNamespace(bot=bot_f, args=[]))
        self.assertEqual(bot_f.sent_photos, [])
        self.assertEqual(m2.replies, ["Fallback texto limpio."])

        # 4) Ajuste en caliente con /romino_config
        apply_runtime_config(cfg, "img_prob", "0.05")
        apply_runtime_config(cfg, "delayed_img", "0.15")
        apply_runtime_config(cfg, "img_caption", "true")
        self.assertAlmostEqual(cfg.image_reply_probability, 0.05)
        self.assertAlmostEqual(cfg.delayed_image_probability, 0.15)
        self.assertTrue(cfg.image_send_text_caption)

    async def test_discarded_reply_uses_fallback_only_when_addressed(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            random_reply_probability=1.0,
            summary_intervention_ratio=0.0,
            group_cooldown_seconds=0,
        )
        store = GroupContextStore()
        controller = BotController(cfg, store, _StubLLM(reply=""), rng=_FixedRng([0.0, 0.9]))
        bot = _FakeBot()
        ctx = SimpleNamespace(bot=bot, args=[])

        # Intervención aleatoria descartada: silencio
        u1, m1 = self._make_update(
            chat_id=-1001, chat_type="group", user_id=1, user_name="Ana", msg_id=1, text="qué calor"
        )
        await controller.handle_message(u1, ctx)
        self.assertEqual(m1.replies, [])

        # Mención directa descartada: frase fija
        u2, m2 = self._make_update(
            chat_id=-1001, chat_type="group", user_id=1, user_name="Ana", msg_id=2, text="@oneplus_bot hola"
        )
        await controller.handle_message(u2, ctx)
        self.assertEqual(m2.replies, [cfg.fallback_reply])

    async def test_random_reaction_and_insult_roll(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            allowed_chat_ids={-1001},
            reaction_probability=1.0,
            insult_probability=1.0,
        )
        store = GroupContextStore()
        llm = _StubLLM(reply="cállate ya")
        controller = BotController(cfg, store, llm, flavor_rng=random.Random(1))
        bot = _FakeBot()
        u, m = self._make_update(
            chat_id=-1001, chat_type="group", user_id=1, user_name="Ana", msg_id=7, text="@oneplus_bot hola"
        )
        await controller.handle_message(u, SimpleNamespace(bot=bot, args=[]))
        self.assertEqual(len(bot.reactions), 1)
        self.assertEqual(bot.reactions[0][:2], (-1001, 7))
        self.assertIn(bot.reactions[0][2], REACTION_EMOJIS)
        self.assertTrue(llm.calls[0]["insult"])
        self.assertEqual(llm.calls[0]["bot_name"], "OnePlusBot")

        apply_runtime_config(cfg, "reaction", "0.02")
        apply_runtime_config(cfg, "insult", "0.1")
        apply_runtime_config(cfg, "min_p", "0.05")
        self.assertAlmostEqual(cfg.reaction_probability, 0.02)
        self.assertAlmostEqual(cfg.insult_probability, 0.1)
        self.assertAlmostEqual(cfg.min_p, 0.05)
        with self.assertRaises(ValueError):
            apply_runtime_config(cfg, "reaction", "1.5")

    async def test_reply_to_old_bot_message_passes_quoted_text(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc", allowed_chat_ids={-1001})
        store = GroupContextStore()
        llm = _StubLLM(reply="pues claro")
        controller = BotController(cfg, store, llm)
        bot = _FakeBot()
        quoted = SimpleNamespace(
            message_id=3, text="la tortilla sin cebolla es delito", caption=None,
            from_user=SimpleNamespace(id=bot.id, first_name="OnePlusBot"),
        )
        msg = _FakeMessage(20, "por qué dices eso?", reply_to_message=quoted)
        update = SimpleNamespace(
            effective_message=msg,
            effective_chat=SimpleNamespace(id=-1001, type="group"),
            effective_user=SimpleNamespace(id=1, first_name="Ana", is_bot=False),
        )
        await controller.handle_message(update, SimpleNamespace(bot=bot, args=[]))
        q = llm.calls[0]["quoted_message"]
        self.assertEqual(q.text, "la tortilla sin cebolla es delito")
        self.assertEqual(q.user_name, "OnePlusBot")
        self.assertTrue(q.is_bot)
        self.assertEqual(msg.replies, ["pues claro"])

    async def test_cmd_start_responds_with_help(self) -> None:
        cfg = BotConfig(telegram_bot_token="123:abc")
        controller = BotController(cfg, GroupContextStore(), _StubLLM())
        u, m = self._make_update(
            chat_id=5099546, chat_type="private", user_id=5099546, user_name="Romino", msg_id=1, text="/start"
        )
        await controller.cmd_start(u, SimpleNamespace(bot=_FakeBot(), args=[]))
        self.assertEqual(m.replies, ["Yo soy Romino Empeños"])

    async def test_cmd_memoria_and_background_refresh(self) -> None:
        cfg = BotConfig(
            telegram_bot_token="123:abc",
            admin_user_id=777,
            allowed_chat_ids={-1001},
            memory_enabled=True,
            memory_update_every_messages=2,
        )
        store = GroupContextStore()
        llm = _StubLLM()
        controller = BotController(cfg, store, llm)
        bot = _FakeBot()

        store.add_message(-1001, 1, "Ana", "Vamos al cine", timestamp=100.0)
        store.add_message(-1001, 2, "Luis", "Mejor hablamos de Linux", timestamp=110.0)

        # Mantenimiento automático actualiza memoria al alcanzar el umbral
        refreshed = await controller.run_memory_maintenance()
        self.assertEqual(refreshed, 1)
        self.assertIn("cine y tecnología", store.get_memory(-1001))

        # /memoria add añade nota manual como admin
        u_add, m_add = self._make_update(
            chat_id=-1001, chat_type="supergroup", user_id=777, user_name="Admin", msg_id=3, text="/memoria add Son de Madrid."
        )
        await controller.cmd_memoria(u_add, SimpleNamespace(bot=bot, args=["add", "Son", "de", "Madrid."]))
        self.assertIn("Son de Madrid.", store.get_memory(-1001))
        self.assertIn("Nota añadida", m_add.replies[0])

        # /memoria clear borra la memoria
        u_clr, m_clr = self._make_update(
            chat_id=-1001, chat_type="supergroup", user_id=777, user_name="Admin", msg_id=4, text="/memoria clear"
        )
        await controller.cmd_memoria(u_clr, SimpleNamespace(bot=bot, args=["clear"]))
        self.assertEqual(store.get_memory(-1001), "")
        self.assertIn("borrada", m_clr.replies[0])

    async def test_cmd_logs_reads_tail_for_admin_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "current"
            log_file.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            cfg = BotConfig(telegram_bot_token="123:abc", admin_user_id=777)
            controller = BotController(cfg, GroupContextStore(), _StubLLM(), log_file_path=log_file)

            u_other, m_other = self._make_update(
                chat_id=100, chat_type="private", user_id=111, user_name="Otro", msg_id=1, text="/romino_logs"
            )
            await controller.cmd_logs(u_other, SimpleNamespace(bot=_FakeBot(), args=[]))
            self.assertEqual(m_other.replies, [])

            u_adm, m_adm = self._make_update(
                chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=2, text="/romino_logs 2"
            )
            await controller.cmd_logs(u_adm, SimpleNamespace(bot=_FakeBot(), args=["2"]))
            self.assertEqual(len(m_adm.replies), 1)
            self.assertIn("line3\nline4", m_adm.replies[0])
            self.assertNotIn("line1", m_adm.replies[0])

    async def test_cmd_modelo_lists_and_switches_llm_for_admin_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir()
            m05 = models_dir / "qwen2.5-0.5b-instruct-q4_0.gguf"
            m15 = models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
            sd_m = models_dir / "sd_turbo-q4_0.gguf"
            m05.write_bytes(b"05b")
            m15.write_bytes(b"15b")
            sd_m.write_bytes(b"sd")

            run_script = Path(tmp) / "run"
            run_script.write_text(
                f'#!/bin/sh\nexec llama-server -m "{m05}" --port 8080\n',
                encoding="utf-8",
            )

            cfg = BotConfig(
                telegram_bot_token="123:abc",
                admin_user_id=777,
                llama_models_dir=str(models_dir),
            )
            controller = BotController(
                cfg,
                GroupContextStore(),
                _StubLLM(),
                llama_run_script_path=run_script,
            )
            restarts: list[bool] = []

            async def fake_restart() -> tuple[int, str]:
                restarts.append(True)
                return (0, "ok: run: llama-server")

            controller._restart_llama_service = fake_restart  # type: ignore[method-assign]

            # Usuario no admin: ignorado
            u_other, m_other = self._make_update(
                chat_id=100, chat_type="private", user_id=111, user_name="Otro", msg_id=1, text="/romino_modelo"
            )
            await controller.cmd_modelo(u_other, SimpleNamespace(bot=_FakeBot(), args=[]))
            self.assertEqual(m_other.replies, [])

            # Admin sin args: lista solo LLM (excluye sd_turbo) y marca el activo
            u_list, m_list = self._make_update(
                chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=2, text="/romino_modelo"
            )
            await controller.cmd_modelo(u_list, SimpleNamespace(bot=_FakeBot(), args=[]))
            self.assertEqual(len(m_list.replies), 1)
            self.assertIn("qwen2.5-0.5b-instruct-q4_0.gguf", m_list.replies[0])
            self.assertIn("qwen2.5-1.5b-instruct-q4_k_m.gguf", m_list.replies[0])
            self.assertNotIn("sd_turbo-q4_0.gguf", m_list.replies[0])

            # Admin cambia a 1.5b
            u_sw, m_sw = self._make_update(
                chat_id=777, chat_type="private", user_id=777, user_name="Admin", msg_id=3, text="/romino_modelo 1.5b"
            )
            await controller.cmd_modelo(u_sw, SimpleNamespace(bot=_FakeBot(), args=["1.5b"]))
            self.assertEqual(len(restarts), 1)
            self.assertIn(str(m15), run_script.read_text(encoding="utf-8"))
            self.assertTrue(any("Modelo cambiado a qwen2.5-1.5b-instruct-q4_k_m.gguf" in r for r in m_sw.replies))


if __name__ == "__main__":
    unittest.main()
