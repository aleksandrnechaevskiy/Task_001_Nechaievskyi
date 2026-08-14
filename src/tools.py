"""
Доменні інструменти (tools) для агента управління задачами/проєктами.

Кожен інструмент:
  - має Pydantic v2 схему вхідних даних (models.py) із field_validator;
  - обробляє помилки та ніколи не кидає виняток назовні;
  - повертає JSON-рядок стандартної структури {"status": "ok", "data": ...}
    або {"status": "error", "error": "..."}.

Інструменти:
  1. create_task            — створення завдання
  2. list_tasks              — перелік завдань з фільтрами
  3. update_task_status      — оновлення статусу завдання
  4. delete_task             — РИЗИКОВИЙ інструмент (потребує human-in-the-loop)
  5. search_knowledge_base   — agentic RAG пошук по базі знань з практик PM
"""
import json
from typing import Optional

from langchain_core.tools import StructuredTool

from .models import (
    CreateTaskInput,
    DeleteTaskInput,
    ListTasksInput,
    SearchKnowledgeBaseInput,
    UpdateTaskStatusInput,
)
from .storage import store


def _ok(data: dict) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _err(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def _handle_validation_error(exc: Exception) -> str:
    """
    LangChain валідує args_schema ще ДО виклику функції інструмента. Щоб зберегти
    стандартну структуру відповіді {"status": "error", "error": ...} навіть у
    цьому випадку (а не кидати виняток назовні агента), перехоплюємо помилку тут.
    """
    return _err(f"Некоректні вхідні дані: {exc}")


# --------------------------------------------------------------------------
# 1. create_task
# --------------------------------------------------------------------------
def _create_task(title: str, deadline: str, description: str = "", priority: str = "medium", project: str = "general") -> str:
    try:
        validated = CreateTaskInput(
            title=title, description=description, deadline=deadline, priority=priority, project=project
        )
    except Exception as exc:  # ValidationError або інша помилка валідації
        return _err(f"Некоректні вхідні дані: {exc}")

    try:
        task = store.create(
            title=validated.title,
            description=validated.description,
            deadline=validated.deadline,
            priority=validated.priority.value,
            project=validated.project,
        )
        return _ok(task)
    except Exception as exc:
        return _err(f"Не вдалося створити завдання: {exc}")


create_task = StructuredTool.from_function(
    func=_create_task,
    name="create_task",
    description=(
        "Створює нове завдання (task) у системі управління проєктами. "
        "Обов'язково вкажіть title та deadline у форматі YYYY-MM-DD. "
        "Дедлайн не може бути у минулому."
    ),
    args_schema=CreateTaskInput,
    handle_validation_error=_handle_validation_error,
)


# --------------------------------------------------------------------------
# 2. list_tasks
# --------------------------------------------------------------------------
def _list_tasks(status: Optional[str] = None, priority: Optional[str] = None, project: Optional[str] = None) -> str:
    try:
        validated = ListTasksInput(status=status, priority=priority, project=project)
    except Exception as exc:
        return _err(f"Некоректні параметри фільтрації: {exc}")

    try:
        status_val = validated.status.value if validated.status else None
        priority_val = validated.priority.value if validated.priority else None
        tasks = store.list(status=status_val, priority=priority_val, project=validated.project)
        return _ok({"count": len(tasks), "tasks": tasks})
    except Exception as exc:
        return _err(f"Не вдалося отримати список завдань: {exc}")


list_tasks = StructuredTool.from_function(
    func=_list_tasks,
    name="list_tasks",
    description=(
        "Повертає список завдань. Можна опціонально фільтрувати за status "
        "(todo, in_progress, done, cancelled), priority (low, medium, high, critical) та project."
    ),
    args_schema=ListTasksInput,
    handle_validation_error=_handle_validation_error,
)


# --------------------------------------------------------------------------
# 3. update_task_status
# --------------------------------------------------------------------------
def _update_task_status(task_id: str, new_status: str) -> str:
    try:
        validated = UpdateTaskStatusInput(task_id=task_id, new_status=new_status)
    except Exception as exc:
        return _err(f"Некоректні вхідні дані: {exc}")

    try:
        updated = store.update_status(validated.task_id, validated.new_status.value)
        if updated is None:
            return _err(f"Завдання з id='{validated.task_id}' не знайдено")
        return _ok(updated)
    except Exception as exc:
        return _err(f"Не вдалося оновити статус завдання: {exc}")


update_task_status = StructuredTool.from_function(
    func=_update_task_status,
    name="update_task_status",
    description="Оновлює статус існуючого завдання за його task_id. Допустимі статуси: todo, in_progress, done, cancelled.",
    args_schema=UpdateTaskStatusInput,
    handle_validation_error=_handle_validation_error,
)


# --------------------------------------------------------------------------
# 4. delete_task (РИЗИКОВИЙ інструмент — human-in-the-loop)
# --------------------------------------------------------------------------
def _delete_task(task_id: str, confirm: bool = False) -> str:
    try:
        validated = DeleteTaskInput(task_id=task_id, confirm=confirm)
    except Exception as exc:
        return _err(f"Некоректні вхідні дані: {exc}")

    try:
        existing = store.get(validated.task_id)
        if existing is None:
            return _err(f"Завдання з id='{validated.task_id}' не знайдено")
        store.delete(validated.task_id)
        return _ok({"deleted_id": validated.task_id, "title": existing["title"]})
    except Exception as exc:
        return _err(f"Не вдалося видалити завдання: {exc}")


delete_task = StructuredTool.from_function(
    func=_delete_task,
    name="delete_task",
    description=(
        "Незворотно видаляє завдання за task_id. Це РИЗИКОВА операція — "
        "у графі агента виконання цього інструмента перериває граф для "
        "підтвердження людиною (human-in-the-loop) перед фактичним видаленням."
    ),
    args_schema=DeleteTaskInput,
    handle_validation_error=_handle_validation_error,
)


# --------------------------------------------------------------------------
# 5. search_knowledge_base (agentic RAG)
# --------------------------------------------------------------------------
def _search_knowledge_base(query: str, top_k: int = 3) -> str:
    try:
        validated = SearchKnowledgeBaseInput(query=query, top_k=top_k)
    except Exception as exc:
        return _err(f"Некоректні вхідні дані: {exc}")

    try:
        # Локальний імпорт, щоб уникнути звернення до ChromaDB/OpenAI
        # у модулях, які цього не потребують (наприклад, під час unit-тестів tools).
        from .knowledge_base import get_or_init_collection, search_kb

        collection = get_or_init_collection()
        results = search_kb(collection, validated.query, validated.top_k)
        return _ok({"query": validated.query, "results": results})
    except Exception as exc:
        return _err(f"Помилка пошуку в базі знань: {exc}")


search_knowledge_base = StructuredTool.from_function(
    func=_search_knowledge_base,
    name="search_knowledge_base",
    description=(
        "Виконує семантичний пошук по базі знань з практик управління проєктами "
        "та завданнями (Agile, Scrum, Kanban, GTD, SMART, OKR тощо). "
        "Використовуйте, коли користувач просить пораду щодо методології "
        "чи найкращих практик планування роботи."
    ),
    args_schema=SearchKnowledgeBaseInput,
    handle_validation_error=_handle_validation_error,
)


ALL_TOOLS = [create_task, list_tasks, update_task_status, delete_task, search_knowledge_base]
RISKY_TOOL_NAMES = {"delete_task"}
