from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from telegram import (
    BotCommand,
    BotCommandScopeAllGroupChats,
    BotCommandScopeAllPrivateChats,
    BotCommandScopeDefault,
)
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

from bot.config import BotConfig
from bot.context import GroupContextStore
from bot.handlers import BotController
from bot.image_gen import StableDiffusionCpp
from bot.llm_client import LlamaClient
from bot.translator import LocalCTranslate2Translator
from bot.tts import BarkCppTTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def build_application(env_path: Path | None = None) -> Any:
    config = BotConfig.load(env_path)
    store = GroupContextStore(
        max_messages_per_chat=config.max_context_messages,
        max_message_chars=config.max_message_chars,
        state_path=config.context_state_path,
        archive_dir=config.archive_dir if config.archive_chats_jsonl else None,
        memory_max_chars=config.memory_max_chars,
    )
    llm_client = LlamaClient(config)
    tts_client = BarkCppTTS(config)
    image_client = StableDiffusionCpp(config)
    translator_client = LocalCTranslate2Translator(config)
    controller = BotController(
        config=config,
        store=store,
        llm_client=llm_client,
        tts_client=tts_client,
        image_client=image_client,
        translator_client=translator_client,
    )

    delayed_task: asyncio.Task[None] | None = None

    async def post_init(application: Any) -> None:
        nonlocal delayed_task
        delayed_task = asyncio.create_task(controller.delayed_loop(application.bot))
        try:
            all_commands = [
                BotCommand("romino_voz", "Generar nota de voz con Suno Bark"),
                BotCommand("romino_img", "Generar imagen local con SD-Turbo"),
                BotCommand("romino_id", "Ver ID de este chat"),
                BotCommand("romino_reset", "Limpiar contexto reciente del chat"),
                BotCommand("romino_memoria", "Ver/editar memoria del grupo (admin)"),
                BotCommand("romino_config", "Ajustar probabilidades y modos (admin)"),
                BotCommand("romino_modelo", "Ver o cambiar el modelo LLM activo (admin)"),
                BotCommand("romino_status", "Estado del LLM, voz, imágenes y batería (admin)"),
                BotCommand("romino_logs", "Ver últimas líneas del log (admin)"),
            ]
            group_commands = [
                BotCommand("romino_voz", "Generar nota de voz con Suno Bark"),
                BotCommand("romino_img", "Generar imagen local con SD-Turbo"),
                BotCommand("romino_id", "Ver ID de este chat"),
                BotCommand("romino_reset", "Limpiar contexto reciente del chat"),
                BotCommand("romino_memoria", "Ver/editar memoria del grupo (admin)"),
                BotCommand("romino_config", "Ajustar probabilidades y modos (admin)"),
                BotCommand("romino_modelo", "Ver o cambiar el modelo LLM activo (admin)"),
            ]
            await application.bot.set_my_commands(all_commands, scope=BotCommandScopeDefault())
            await application.bot.set_my_commands(all_commands, scope=BotCommandScopeAllPrivateChats())
            await application.bot.set_my_commands(group_commands, scope=BotCommandScopeAllGroupChats())
        except Exception as exc:
            logger.warning("No se pudieron registrar comandos en Telegram: %s", exc)
        logger.info(
            "Bot inicializado. Grupos autorizados: %s",
            sorted(config.allowed_chat_ids) if config.allowed_chat_ids else "TODOS (modo descubrimiento)",
        )

    async def post_shutdown(application: Any) -> None:
        nonlocal delayed_task
        if delayed_task is not None:
            delayed_task.cancel()
            try:
                await delayed_task
            except asyncio.CancelledError:
                pass
        await llm_client.aclose()
        logger.info("Bot detenido limpiamente.")

    app = (
        ApplicationBuilder()
        .token(config.telegram_bot_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    async def on_error(update: object, context: Any) -> None:
        logger.warning("Error transitorio en Telegram polling/handler: %s", context.error)

    app.add_error_handler(on_error)
    app.add_handler(CommandHandler("start", controller.cmd_start))
    app.add_handler(CommandHandler("romino_help", controller.cmd_start))
    app.add_handler(CommandHandler("romino_id", controller.cmd_id))
    app.add_handler(CommandHandler("romino_reset", controller.cmd_reset))
    app.add_handler(CommandHandler("romino_status", controller.cmd_status))
    app.add_handler(CommandHandler("romino_config", controller.cmd_config))
    app.add_handler(CommandHandler("romino_modelo", controller.cmd_modelo))
    app.add_handler(CommandHandler("romino_memoria", controller.cmd_memoria))
    app.add_handler(CommandHandler("romino_logs", controller.cmd_logs))
    app.add_handler(CommandHandler("romino_voz", controller.cmd_voz))
    app.add_handler(CommandHandler("romino_img", controller.cmd_img))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, controller.handle_message))
    return app


def main() -> None:
    app = build_application()
    logger.info("Iniciando polling de Telegram...")
    app.run_polling(drop_pending_updates=True, bootstrap_retries=-1)


if __name__ == "__main__":
    main()
