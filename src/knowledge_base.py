"""
Agentic RAG: база знань з практик управління завданнями/проєктами на ChromaDB.

Агент сам вирішує, коли звертатись до бази знань — через інструмент
search_knowledge_base (tools.py), який LLM викликає лише тоді, коли
вважає це релевантним (наприклад, коли користувач питає про методологію).
"""
import os
from typing import Callable, List, Optional

import chromadb

from .config import CHROMA_PERSIST_PATH, OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL

COLLECTION_NAME = "pm_knowledge_base"

# База знань: щонайменше 8 документів з практик управління задачами/проєктами
KB_DOCUMENTS = [
    {
        "id": "agile",
        "text": (
            "Agile — це ітеративний підхід до управління проєктами, який ділить роботу на "
            "короткі цикли (спринти чи ітерації), дозволяючи командам швидко адаптуватись "
            "до змін вимог та отримувати регулярний зворотний зв'язок від замовника."
        ),
        "metadata": {"topic": "Agile", "category": "methodology"},
    },
    {
        "id": "scrum",
        "text": (
            "Scrum — це фреймворк Agile з фіксованими спринтами (зазвичай 1-4 тижні), "
            "ролями Scrum Master, Product Owner та Development Team, а також подіями: "
            "спринт-планування, дейлі-стендапи, спринт-рев'ю та ретроспектива."
        ),
        "metadata": {"topic": "Scrum", "category": "methodology"},
    },
    {
        "id": "kanban",
        "text": (
            "Kanban — метод візуального управління потоком роботи через дошку зі стовпцями "
            "(наприклад, To Do, In Progress, Done) та обмеженням кількості завдань у роботі "
            "(WIP limits), що допомагає виявляти вузькі місця процесу."
        ),
        "metadata": {"topic": "Kanban", "category": "methodology"},
    },
    {
        "id": "gtd",
        "text": (
            "Getting Things Done (GTD) — методика особистої продуктивності Девіда Аллена, "
            "яка передбачає фіксацію всіх завдань у зовнішній системі, їх уточнення, "
            "організацію за контекстом та регулярний огляд, щоб звільнити розум від "
            "необхідності пам'ятати про справи."
        ),
        "metadata": {"topic": "GTD", "category": "productivity"},
    },
    {
        "id": "smart_goals",
        "text": (
            "SMART — критерії постановки цілей: Specific (конкретна), Measurable (вимірювана), "
            "Achievable (досяжна), Relevant (релевантна) та Time-bound (обмежена в часі). "
            "Використання SMART допомагає формулювати завдання так, щоб прогрес можна було "
            "об'єктивно відстежити."
        ),
        "metadata": {"topic": "SMART", "category": "goal_setting"},
    },
    {
        "id": "eisenhower_matrix",
        "text": (
            "Матриця Ейзенхауера допомагає розставляти пріоритети завдань за двома осями: "
            "важливість та терміновість. Завдання поділяють на чотири квадранти: зробити "
            "негайно, запланувати, делегувати або видалити."
        ),
        "metadata": {"topic": "Eisenhower Matrix", "category": "prioritization"},
    },
    {
        "id": "pomodoro",
        "text": (
            "Техніка Pomodoro передбачає роботу інтервалами по 25 хвилин з короткими "
            "перервами по 5 хвилин між ними, а після чотирьох циклів — довшу перерву "
            "15-30 хвилин. Це допомагає підтримувати концентрацію та уникати вигорання."
        ),
        "metadata": {"topic": "Pomodoro", "category": "productivity"},
    },
    {
        "id": "okr",
        "text": (
            "OKR (Objectives and Key Results) — фреймворк постановки цілей, у якому "
            "Objective описує якісну амбітну мету, а Key Results — 2-5 вимірюваних "
            "результатів, що показують прогрес до цієї мети. Часто використовується на "
            "рівні команди чи компанії щокварталу."
        ),
        "metadata": {"topic": "OKR", "category": "goal_setting"},
    },
    {
        "id": "critical_path",
        "text": (
            "Метод критичного шляху (Critical Path Method, CPM) визначає найдовшу "
            "послідовність залежних завдань у проєкті, яка визначає мінімально можливий "
            "термін його завершення. Затримка будь-якого завдання на критичному шляху "
            "затримує весь проєкт."
        ),
        "metadata": {"topic": "Critical Path Method", "category": "scheduling"},
    },
    {
        "id": "raci",
        "text": (
            "RACI-матриця визначає ролі учасників проєкту для кожного завдання: "
            "Responsible (виконує), Accountable (відповідає за результат), Consulted "
            "(консультує) та Informed (інформується). Це знижує плутанину щодо "
            "відповідальності в команді."
        ),
        "metadata": {"topic": "RACI", "category": "roles"},
    },
    {
        "id": "deadline_management",
        "text": (
            "Ефективне управління дедлайнами включає буферний час на непередбачені "
            "затримки, розбиття великих завдань на менші з проміжними контрольними "
            "точками (мілстоунами) та регулярний перегляд термінів у міру появи нової "
            "інформації."
        ),
        "metadata": {"topic": "Deadline Management", "category": "scheduling"},
    },
]


def get_default_embedding_function():
    """
    Створює embedding function на основі OpenAI (як зазначено у вимогах — модель OpenAI).
    """
    from chromadb.utils import embedding_functions

    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY не знайдено — він потрібен для генерації ембеддингів ChromaDB. "
            "Створіть файл .env на основі .env.example."
        )
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY, model_name=OPENAI_EMBEDDING_MODEL
    )


def build_client(persist: bool = True) -> chromadb.ClientAPI:
    if persist:
        os.makedirs(CHROMA_PERSIST_PATH, exist_ok=True)
        return chromadb.PersistentClient(path=CHROMA_PERSIST_PATH)
    return chromadb.EphemeralClient()


def init_knowledge_base(
    embedding_function: Optional[Callable] = None,
    persist: bool = True,
    client: Optional[chromadb.ClientAPI] = None,
):
    """
    Ініціалізує (або відкриває наявну) колекцію ChromaDB та наповнює її документами
    бази знань, якщо вона порожня. embedding_function можна підмінити для тестів,
    щоб не звертатись до OpenAI API.
    """
    ef = embedding_function or get_default_embedding_function()
    client = client or build_client(persist=persist)
    collection = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=ef)

    if collection.count() == 0:
        collection.add(
            ids=[d["id"] for d in KB_DOCUMENTS],
            documents=[d["text"] for d in KB_DOCUMENTS],
            metadatas=[d["metadata"] for d in KB_DOCUMENTS],
        )
    return collection


_collection_cache = None


def get_or_init_collection():
    """Лінива ініціалізація колекції-синглтона для використання в tools.py."""
    global _collection_cache
    if _collection_cache is None:
        _collection_cache = init_knowledge_base()
    return _collection_cache


def reset_collection_cache() -> None:
    """Скидає кеш колекції (корисно для тестів)."""
    global _collection_cache
    _collection_cache = None


def search_kb(collection, query: str, top_k: int = 3) -> List[dict]:
    """Виконує семантичний пошук та повертає список результатів з метаданими."""
    raw = collection.query(query_texts=[query], n_results=top_k)
    results = []
    docs = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    ids = raw.get("ids", [[]])[0]
    distances = raw.get("distances", [[]])[0] if raw.get("distances") else [None] * len(docs)
    for doc_id, text, meta, dist in zip(ids, docs, metadatas, distances):
        results.append({"id": doc_id, "text": text, "metadata": meta, "distance": dist})
    return results
