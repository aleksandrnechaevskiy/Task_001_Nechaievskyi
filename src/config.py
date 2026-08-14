"""
Конфігурація проєкту: завантаження змінних середовища та створення LLM-клієнта.
"""
import os
from dotenv import load_dotenv

# Завантажуємо змінні середовища з файлу .env (якщо він існує)
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Захисні механізми ReAct-агента
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "10"))
TIMEOUT_SECONDS = int(os.getenv("AGENT_TIMEOUT_SECONDS", "120"))

# Шляхи до файлів даних
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CHECKPOINT_DB_PATH = os.path.join(DATA_DIR, "checkpoints.sqlite")
TRAJECTORY_LOG_PATH = os.path.join(DATA_DIR, "trajectory.json")
CHROMA_PERSIST_PATH = os.path.join(DATA_DIR, "chroma_db")


def get_llm(temperature: float = 0.0):
    """
    Створює екземпляр ChatOpenAI. Виконує перевірку наявності ключа API,
    щоб дати зрозумілу помилку користувачу ще до звернення до мережі.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY не знайдено. Створіть файл .env на основі .env.example "
            "та вкажіть свій ключ OpenAI API."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=OPENAI_MODEL, temperature=temperature, api_key=OPENAI_API_KEY)
