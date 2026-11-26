import asyncio
import logging
import os
import json
from typing import List
from aiohttp import web

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    Message,
    CallbackQuery,
    ReplyKeyboardMarkup,
    KeyboardButton,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
)
from aiogram.client.default import DefaultBotProperties

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from content import BIOGRAPHY_TEXT, DATES_TEXT, SOURCES_TEXT

# Логтарды баптау
logging.basicConfig(level=logging.INFO)
logging.getLogger("google_genai").setLevel(logging.WARNING)

# Орта айнымалылары (Render Environment Variables)
BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PORT = int(os.getenv("PORT", 10000))

# Gemini клиенті
ai_client = genai.Client(api_key=GEMINI_API_KEY)

# --- Pydantic схемасы (ЖИ жауабын қатаң JSON форматта алу үшін) ---
class QuizQuestion(BaseModel):
    question: str = Field(description="Қазақ тіліндегі тарихи нақты сұрақ")
    options: List[str] = Field(description="4 жауап нұсқасы (A, B, C, D әріптерінсіз, тек мәтіні)")
    correct_index: int = Field(description="Дұрыс жауаптың индексі (0, 1, 2 немесе 3)")
    explanation: str = Field(description="Дұрыс жауаптың қысқаша тарихи түсіндірмесі")

class QuizList(BaseModel):
    questions: List[QuizQuestion]

# --- FSM Күйлері ---
class QuizState(StatesGroup):
    in_progress = State()

# --- Клавиатуралар ---
main_kb = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="📖 Өмірбаяны"), KeyboardButton(text="📅 Негізгі даталар")],
        [KeyboardButton(text="📚 Дереккөздер"), KeyboardButton(text="🧠 ЖИ Тест (10 сұрақ)")],
    ],
    resize_keyboard=True,
)

router = Router()

# --- ЖИ арқылы 10 сұрақ генерациялау функциясы ---
async def generate_ai_quiz() -> List[dict]:
    prompt = (
        "Әлихан Нұрмұхамедұлы Бөкейхановтың өмірі, білімі, ғылыми еңбектері, "
        "'Қазақ' газеті, Алаш қозғалысы, Алашорда үкіметі және саяси қызметі туралы "
        "қазақ тілінде 10 бірегей, қызықты және тарихи тұрғыдан дәл тест сұрағын құрастыр. "
        "Әр сұрақтың 4 жауап нұсқасы болсын, тек біреуі ғана дұрыс болсын."
    )

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    retry_delays = [1.5, 3.0]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(len(retry_delays) + 1):
            try:
                response = await ai_client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QuizList,
                        temperature=0.8,
                    ),
                )

                if response.parsed is not None:
                    return [q.model_dump() for q in response.parsed.questions]

                raw_text = (response.text or "").strip()
                if raw_text.startswith("```"):
                    lines = raw_text.splitlines()
                    raw_text = "\n".join(lines[1:-1]).strip()

                data = json.loads(raw_text)
                return data["questions"]

            except Exception as e:
                last_error = e
                err_str = str(e)
                logging.warning(
                    f"Model {model_name} attempt {attempt + 1} failed: {err_str}"
                )
                is_transient = any(
                    code in err_str
                    for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < len(retry_delays):
                    await asyncio.sleep(retry_delays[attempt])
                    continue
                break

    raise last_error or RuntimeError("Сұрақтарды генерациялау мүмкін болмады.")
# --- Кезекті сұрақты жіберу функциясы ---
async def send_question(chat_id: int, bot: Bot, state: FSMContext):
    data = await state.get_data()
    questions = data["questions"]
    idx = data["current_index"]
    q = questions[idx]

    letters = ["A", "B", "C", "D"]
    options_text = "\n".join([f"<b>{letters[i]}.</b> {opt}" for i, opt in enumerate(q["options"])])
    
    text = (
        f"❓ <b>Сұрақ {idx + 1} / {len(questions)}</b>\n\n"
        f"{q['question']}\n\n"
        f"{options_text}"
    )

    buttons = [
        [InlineKeyboardButton(text=f"{letters[i]}", callback_data=f"ans_{i}")]
        for i in range(len(q["options"]))
    ]
    # Түймелерді 2 қатарға 2-ден орналастыру
    keyboard = InlineKeyboardMarkup(inline_keyboard=[
        buttons[0] + buttons[1],
        buttons[2] + buttons[3],
    ])

    await bot.send_message(chat_id=chat_id, text=text, reply_markup=keyboard)

# --- Хэндлерлер ---
@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    welcome_text = (
        f"Армысыз, <b>{message.from_user.first_name}</b>! 👋\n\n"
        "Бұл бот Алаш көсемі <b>Әлихан Бөкейхановтың</b> өмірі мен қызметіне арналған.\n"
        "Төмендегі мәзірден қажетті бөлімді таңдаңыз:"
    )
    await message.answer(welcome_text, reply_markup=main_kb)

@router.message(F.text == "📖 Өмірбаяны")
async def show_bio(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(BIOGRAPHY_TEXT)

@router.message(F.text == "📅 Негізгі даталар")
async def show_dates(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(DATES_TEXT)

@router.message(F.text == "📚 Дереккөздер")
async def show_sources(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(SOURCES_TEXT, disable_web_page_preview=True)

@router.message(F.text == "🧠 ЖИ Тест (10 сұрақ)")
async def start_quiz(message: Message, state: FSMContext):
    await state.clear()
    wait_msg = await message.answer("⏳ Жасанды интеллект сізге арнап 10 жаңа сұрақ дайындауда. Күте тұрыңыз...")

    try:
        questions = await generate_ai_quiz()
        if not questions or len(questions) < 10:
            raise ValueError("Сұрақтар толық генерацияланбады.")

        await state.set_state(QuizState.in_progress)
        await state.update_data(questions=questions[:10], current_index=0, score=0)

        await wait_msg.delete()
        await send_question(message.chat.id, message.bot, state)

    except Exception as e:
        logging.error(f"Quiz generation error: {e}")
        await wait_msg.edit_text("⚠️ Сұрақтарды дайындау кезінде қате шықты. Сәлден соң қайта басып көріңіз.")

@router.callback_query(QuizState.in_progress, F.data.startswith("ans_"))
async def handle_answer(callback: CallbackQuery, state: FSMContext):
    selected_idx = int(callback.data.split("_")[1])
    data = await state.get_data()
    questions = data["questions"]
    idx = data["current_index"]
    score = data["score"]
    q = questions[idx]

    correct_idx = q["correct_index"]
    letters = ["A", "B", "C", "D"]

    # Түймелерді өшіріп, нәтижені көрсету
    if selected_idx == correct_idx:
        score += 1
        result_header = "✅ <b>Дұрыс!</b>"
    else:
        result_header = f"❌ <b>Қате!</b> Дұрыс жауап: <b>{letters[correct_idx]} ({q['options'][correct_idx]})</b>"

    updated_text = (
        f"❓ <b>Сұрақ {idx + 1} / {len(questions)}</b>\n\n"
        f"{q['question']}\n\n"
        f"{result_header}\n"
        f"💡 <i>{q['explanation']}</i>"
    )
    await callback.message.edit_text(updated_text)
    await callback.answer()

    next_idx = idx + 1
    if next_idx < len(questions):
        await state.update_data(current_index=next_idx, score=score)
        await asyncio.sleep(0.8)
        await send_question(callback.message.chat.id, callback.bot, state)
    else:
        await state.clear()
        percent = int((score / len(questions)) * 100)
        if score >= 8:
            comment = "🏆 Керемет нәтиже! Алаш тарихын өте жақсы білесіз!"
        elif score >= 5:
            comment = "👏 Жақсы нәтиже! Біліміңізді одан әрі шыңдай түсіңіз."
        else:
            comment = "📖 Өмірбаян мен негізгі даталар бөлімін оқып, қайта тапсырып көріңіз!"

        final_text = (
            f"🏁 <b>Тест аяқталды!</b>\n\n"
            f"Сіздің нәтижеңіз: <b>{score} / {len(questions)}</b> ({percent}%)\n\n"
            f"{comment}\n\n"
            "Жаңа сұрақтармен қайта тапсыру үшін <b>«🧠 ЖИ Тест (10 сұрақ)»</b> түймесін басыңыз."
        )
        await callback.message.answer(final_text, reply_markup=main_kb)

# --- Render үшін шағын веб-сервер (Port binding & Uptime ping) ---
async def health_check(request):
    return web.Response(text="Alikhan Bokeikhanov Bot is running!")

async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logging.info(f"Web server started on port {PORT}")

async def main():
    if not BOT_TOKEN or not GEMINI_API_KEY:
        raise ValueError("BOT_TOKEN және GEMINI_API_KEY орта айнымалылары орнатылмаған!")

    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)

    # Render портын ашу және ботты іске қосу
    await start_web_server()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
