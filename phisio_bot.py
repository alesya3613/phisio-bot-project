import asyncio
import cv2
import numpy as np
import os
from ultralytics import YOLO
import mediapipe as mp
import joblib
import pandas as pd
import openai
from aiogram import Bot, Dispatcher, types, F
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.utils.keyboard import InlineKeyboardBuilder
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
import logging
from concurrent.futures import ThreadPoolExecutor

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Инициализация бота и диспетчера
bot = Bot(token="token")
dp = Dispatcher()

# Пул потоков для тяжелых вычислений
executor = ThreadPoolExecutor(max_workers=4)


# FSM состояния
class UserStates(StatesGroup):
    awaiting_height = State()
    awaiting_weight = State()
    awaiting_gender = State()
    ready_for_photo = State()


# Глобальные модели (инициализируются один раз)
model = YOLO("models/yolo11x-pose.pt")
segmentation = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

# Загрузка ML моделей
try:
    model_waist = joblib.load("models/model_waist.pkl")
    model_calf = joblib.load("models/model_calf.pkl")
    model_thigh = joblib.load("models/model_thigh.pkl")
    model_bicep = joblib.load("models/model_bicep.pkl")
except Exception as e:
    logger.error(f"Ошибка загрузки ML моделей: {e}")
    raise

# Временное хранилище (в продакшене заменить на БД)
user_data = {}


async def generate_fitness_plan(chat_id, user_data, bot, llm_model="gpt-4"):
    try:
        if chat_id not in user_data or "predicted_metrics" not in user_data[chat_id]:
            await bot.send_message(
                chat_id, "⚠️ Сначала нужно предсказать параметры тела."
            )
            return

        metrics = user_data[chat_id]["predicted_metrics"]

        # Формируем prompt
        prompt = f"""Составь персональный недельный план тренировок на основе параметров тела:
        – Рост: {metrics['height']} см
        – Вес: {metrics['weight_kg']} кг
        – Пол: {'мужской' if metrics['gender'] == 0 else 'женский'}
        – Талия: {metrics['waist']:.1f} см
        – Икра: {metrics['calf']:.1f} см
        – Бедро: {metrics['thigh']:.1f} см
        – Бицепс: {metrics['bicep']:.1f} см

        Цель: улучшить форму бедра и талии, повысить общую физическую активность.
        Формат: 7-дневный план с упражнениями, описанием и рекомендациями по питанию."""

        # Генерация плана через LLM
        response = openai.ChatCompletion.create(
            model=llm_model, messages=[{"role": "user", "content": prompt}], timeout=30
        )

        plan_text = response["choices"][0]["message"]["content"]

        # Разбиваем длинное сообщение на части
        max_length = 4096
        for i in range(0, len(plan_text), max_length):
            part = plan_text[i : i + max_length]
            if i == 0:
                await bot.send_message(
                    chat_id, f"📋 Ваш персональный план тренировок:\n\n{part}"
                )
            else:
                await bot.send_message(chat_id, part)

    except Exception as ex:
        logger.error(f"Ошибка генерации плана: {ex}")
        await bot.send_message(chat_id, f"❌ Ошибка генерации плана: {str(ex)}")


async def predict_all_parameters(chat_id, user_data, bot):
    try:
        if chat_id not in user_data:
            raise KeyError(f"Данные пользователя {chat_id} не найдены")

        data = user_data[chat_id]
        required_fields = [
            "height",
            "weight_kg",
            "gender",
            "body_area_px",
            "waist_area",
            "calf_area",
            "thigh_area",
            "bicep_area",
            "waist_length",
        ]

        for field in required_fields:
            if field not in data:
                raise KeyError(f"Отсутствует поле: {field}")

        # Формирование входных данных
        waist_input = pd.DataFrame(
            [
                {
                    "waist_area": data["waist_area"],
                    "height": data["height"],
                    "body_area_px": data["body_area_px"],
                    "waist_ratio": data["waist_area"] / data["body_area_px"],
                    "gender": data["gender"],
                    "weight_kg": data["weight_kg"],
                    "waist_length": data["waist_length"],
                }
            ]
        )

        calf_input = pd.DataFrame(
            [
                {
                    "calf_area": data["calf_area"],
                    "height": data["height"],
                    "gender": data["gender"],
                    "weight_kg": data["weight_kg"],
                    "body_area_px": data["body_area_px"],
                    "calf_ratio": data["calf_area"] / data["body_area_px"],
                }
            ]
        )

        thigh_input = pd.DataFrame(
            [
                {
                    "thigh_area": data["thigh_area"],
                    "height": data["height"],
                    "gender": data["gender"],
                    "weight_kg": data["weight_kg"],
                    "body_area_px": data["body_area_px"],
                    "thigh_ratio": data["thigh_area"] / data["body_area_px"],
                }
            ]
        )

        bicep_input = pd.DataFrame(
            [
                {
                    "bicep_area": data["bicep_area"],
                    "height": data["height"],
                    "gender": data["gender"],
                    "weight_kg": data["weight_kg"],
                    "body_area_px": data["body_area_px"],
                    "bicep_ratio": data["bicep_area"] / data["body_area_px"],
                }
            ]
        )

        # Предсказания
        waist_pred = model_waist.predict(waist_input)[0]
        calf_pred = model_calf.predict(calf_input)[0]
        thigh_pred = model_thigh.predict(thigh_input)[0]
        bicep_pred = model_bicep.predict(bicep_input)[0]

        # Сбор результатов
        predicted_metrics = {
            "height": data["height"],
            "gender": data["gender"],
            "weight_kg": data["weight_kg"],
            "waist": float(waist_pred),
            "calf": float(calf_pred),
            "thigh": float(thigh_pred),
            "bicep": float(bicep_pred),
        }

        # Предсказания в отдельном потоке
        loop = asyncio.get_event_loop()
        waist_pred, calf_pred, thigh_pred, bicep_pred = await asyncio.gather(
            loop.run_in_executor(executor, model_waist.predict, waist_input),
            loop.run_in_executor(executor, model_calf.predict, calf_input),
            loop.run_in_executor(executor, model_thigh.predict, thigh_input),
            loop.run_in_executor(executor, model_bicep.predict, bicep_input),
        )

        predicted_metrics = {
            "height": data["height"],
            "gender": data["gender"],
            "weight_kg": data["weight_kg"],
            "waist": float(waist_pred[0]),
            "calf": float(calf_pred[0]),
            "thigh": float(thigh_pred[0]),
            "bicep": float(bicep_pred[0]),
        }

        user_data[chat_id]["predicted_metrics"] = predicted_metrics

        await bot.send_message(
            chat_id,
            f"📊 Предсказанные параметры тела:\n"
            f"– Талия: {predicted_metrics['waist']:.2f} см\n"
            f"– Икра: {predicted_metrics['calf']:.2f} см\n"
            f"– Бедро: {predicted_metrics['thigh']:.2f} см\n"
            f"– Бицепс: {predicted_metrics['bicep']:.2f} см",
        )

    except KeyError as e:
        logger.warning(f"KeyError для пользователя {chat_id}: {e}")
        await bot.send_message(chat_id, f"⚠️ Ошибка данных: {e}")
    except Exception as ex:
        logger.error(f"Ошибка предсказания для {chat_id}: {ex}")
        await bot.send_message(chat_id, f"❌ Ошибка предсказания: {str(ex)}")


@dp.message(Command("start"))
async def start(message: types.Message):
    user_data[message.chat.id] = {"state": "awaiting_height"}
    await message.answer(
        "Привет! Давайте настроим ваш профиль.\nВведите ваш рост в см:"
    )


@dp.message(F.text)
async def handle_text(message: types.Message):
    chat_id = message.chat.id

    if chat_id not in user_data:
        await message.answer("Пожалуйста, начните с команды /start")
        return

    user_state = user_data[chat_id].get("state")

    if user_state == "awaiting_height":
        try:
            height = int(message.text)
            if height < 100 or height > 250:
                await message.answer(
                    "Пожалуйста, введите корректный рост (100-250 см):"
                )
                return

            user_data[chat_id].update({"height": height, "state": "awaiting_weight"})
            await message.answer("Теперь введите ваш вес в кг:")

        except ValueError:
            await message.answer("Пожалуйста, введите число. Попробуйте ещё раз:")

    elif user_state == "awaiting_weight":
        try:
            weight = int(message.text)
            if weight < 30 or weight > 200:
                await message.answer("Пожалуйста, введите корректный вес (30-200 кг):")
                return

            user_data[chat_id].update({"weight_kg": weight, "state": "awaiting_gender"})
            await message.answer("Укажите ваш пол (м/ж):")

        except ValueError:
            await message.answer("Пожалуйста, введите число. Попробуйте ещё раз:")

    elif user_state == "awaiting_gender":
        gender = message.text.lower().strip()
        if gender in ["м", "мужской", "male"]:
            gender_code = 0
            user_data[chat_id].update(
                {"gender": gender_code, "state": "ready_for_photo"}
            )
            await message.answer(
                f"Спасибо! Ваши данные:\n"
                f"Рост: {user_data[chat_id]['height']} см\n"
                f"Вес: {user_data[chat_id]['weight_kg']} кг\n"
                f"Пол: мужской\n\n"
                f"Теперь отправьте фото для анализа."
            )
        elif gender in ["ж", "женский", "female"]:
            gender_code = 1
            user_data[chat_id].update(
                {"gender": gender_code, "state": "ready_for_photo"}
            )
            await message.answer(
                f"Спасибо! Ваши данные:\n"
                f"Рост: {user_data[chat_id]['height']} см\n"
                f"Вес: {user_data[chat_id]['weight_kg']} кг\n"
                f"Пол: женский\n\n"
                f"Теперь отправьте фото для анализа."
            )
        else:
            await message.answer("Введите 'м' или 'ж':")
    else:
        await message.answer("Не понимаю команду. Используйте /start для начала.")


@dp.message(F.photo)
async def handle_photo(message: types.Message):
    chat_id = message.chat.id

    # Проверяем, что пользователь завершил настройку профиля
    if chat_id not in user_data or user_data[chat_id].get("state") != "ready":
        await message.answer("⚠️ Сначала завершите настройку профиля через /start")
        return

    # Скачиваем фото
    photo = message.photo[-1]
    file = await bot.get_file(photo.file_id)
    file_path = file.file_path

    downloaded_file = await bot.download_file(file_path)

    image_path = f"temp_{chat_id}.jpg"
    with open(image_path, "wb") as f:
        f.write(downloaded_file.getvalue())

    # Обработка изображения
    image = cv2.imread(image_path)
    results = segmentation.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255

    pose = model(image)
    keypoints = pose[0].keypoints.xy[0]

    # Извлечение точек
    pt_knee = tuple(map(int, keypoints[14]))
    pt_ankle = tuple(map(int, keypoints[16]))
    pt_bicep_top = tuple(map(int, keypoints[6]))
    pt_bicep_bottom = tuple(map(int, keypoints[8]))
    pt_thigh_top = tuple(map(int, keypoints[12]))
    pt_thigh_bottom = tuple(map(int, keypoints[14]))
    pt_wrist_l = tuple(map(int, keypoints[9]))
    pt_wrist_r = tuple(map(int, keypoints[10]))
    pt_waist = tuple(map(int, keypoints[11]))

    def calculate_rectangular_area(mask, pt1, pt2, width_ratio=0.33):
        pt1 = np.array(pt1, dtype=np.float32)
        pt2 = np.array(pt2, dtype=np.float32)
        vec = pt2 - pt1
        length = np.linalg.norm(vec)
        unit_vec = vec / length
        perp_vec = np.array([-unit_vec[1], unit_vec[0]])
        half_width = length * width_ratio
        contour = np.array(
            [
                pt1 + perp_vec * half_width,
                pt1 - perp_vec * half_width,
                pt2 - perp_vec * half_width,
                pt2 + perp_vec * half_width,
            ],
            dtype=np.int32,
        )
        region_mask = np.zeros_like(mask, dtype=np.uint8)
        cv2.fillPoly(region_mask, [contour], 255)
        intersection = cv2.bitwise_and(mask, region_mask)
        return np.sum(intersection == 255)

    # Расчёт площадей
    calf_area = calculate_rectangular_area(mask, pt_knee, pt_ankle)
    bicep_area = calculate_rectangular_area(mask, pt_bicep_top, pt_bicep_bottom)
    thigh_area = calculate_rectangular_area(mask, pt_thigh_top, pt_thigh_bottom)
    waist_area = calculate_rectangular_area(mask, pt_wrist_l, pt_wrist_r)
    body_area_px = np.sum(mask == 255)
    waist_length = np.linalg.norm(np.array(pt_thigh_top) - np.array(pt_waist))

    # Сохранение в user_data
    user_data[chat_id].update(
        {
            "calf_area": calf_area,
            "bicep_area": bicep_area,
            "thigh_area": thigh_area,
            "waist_area": waist_area,
            "body_area_px": body_area_px,
            "waist_length": waist_length,
        }
    )

    os.remove(image_path)

    # Запускаем предсказание
    await predict_all_parameters(chat_id, user_data, bot)


@dp.callback_query(F.data == "get_plan")
async def handle_plan_callback(callback: types.CallbackQuery):
    chat_id = callback.message.chat.id
    await callback.answer("Генерирую план...")
    await generate_fitness_plan(chat_id, user_data, bot)


async def main():
    try:
        await dp.start_polling(bot)
    finally:
        executor.shutdown()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
