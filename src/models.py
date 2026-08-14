"""
Pydantic v2 схеми для доменних інструментів (task & project management),
а також структуровані моделі для Plan-and-Execute агента (Plan, ReplanDecision).
"""
from datetime import date, datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Priority(str, Enum):
    """Пріоритет завдання."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskStatus(str, Enum):
    """Статус виконання завдання."""

    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    CANCELLED = "cancelled"


# --------------------------------------------------------------------------
# Схеми вхідних даних для інструментів (tools)
# --------------------------------------------------------------------------


class CreateTaskInput(BaseModel):
    """Вхідні дані для створення нового завдання."""

    title: str = Field(..., min_length=3, max_length=200, description="Назва завдання")
    description: str = Field(default="", max_length=2000, description="Опис завдання")
    deadline: str = Field(..., description="Дедлайн у форматі YYYY-MM-DD")
    priority: Priority = Field(default=Priority.MEDIUM, description="Пріоритет завдання")
    project: str = Field(default="general", min_length=1, max_length=100, description="Назва проєкту")

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title не може бути порожнім або складатись лише з пробілів")
        return v.strip()

    @field_validator("deadline")
    @classmethod
    def deadline_must_be_valid_and_future(cls, v: str) -> str:
        try:
            parsed = datetime.strptime(v, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(
                "deadline має бути рядком у форматі YYYY-MM-DD, наприклад 2026-09-01"
            ) from exc
        if parsed < date.today():
            raise ValueError("deadline не може бути датою у минулому")
        return v

    @field_validator("project")
    @classmethod
    def project_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("project не може бути порожнім")
        return v.strip()


class ListTasksInput(BaseModel):
    """Вхідні дані для отримання списку завдань з опціональними фільтрами."""

    status: Optional[TaskStatus] = Field(default=None, description="Фільтр за статусом")
    priority: Optional[Priority] = Field(default=None, description="Фільтр за пріоритетом")
    project: Optional[str] = Field(default=None, max_length=100, description="Фільтр за проєктом")


class UpdateTaskStatusInput(BaseModel):
    """Вхідні дані для оновлення статусу завдання."""

    task_id: str = Field(..., min_length=1, description="Ідентифікатор завдання")
    new_status: TaskStatus = Field(..., description="Новий статус завдання")

    @field_validator("task_id")
    @classmethod
    def task_id_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("task_id не може бути порожнім")
        return v.strip()


class DeleteTaskInput(BaseModel):
    """
    Вхідні дані для видалення завдання.
    Це РИЗИКОВИЙ інструмент — потребує human-in-the-loop підтвердження
    на рівні графа (interrupt_before), незалежно від значення `confirm`.
    """

    task_id: str = Field(..., min_length=1, description="Ідентифікатор завдання для видалення")
    confirm: bool = Field(default=False, description="Явне підтвердження наміру видалення")

    @field_validator("task_id")
    @classmethod
    def task_id_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("task_id не може бути порожнім")
        return v.strip()


class SearchKnowledgeBaseInput(BaseModel):
    """Вхідні дані для agentic RAG пошуку по базі знань з практик управління проєктами."""

    query: str = Field(..., min_length=3, max_length=300, description="Пошуковий запит")
    top_k: int = Field(default=3, ge=1, le=8, description="Кількість результатів пошуку")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query не може бути порожнім")
        return v.strip()


# --------------------------------------------------------------------------
# Стандартна структура результату виконання інструмента: {status, data/error}
# --------------------------------------------------------------------------


class ToolSuccess(BaseModel):
    status: str = Field(default="ok")
    data: dict


class ToolError(BaseModel):
    status: str = Field(default="error")
    error: str


# --------------------------------------------------------------------------
# Structured outputs для Plan-and-Execute агента
# --------------------------------------------------------------------------


class PlanStep(BaseModel):
    """Один крок плану виконання задачі."""

    step_number: int = Field(..., ge=1, description="Порядковий номер кроку, починаючи з 1")
    description: str = Field(..., min_length=3, description="Опис того, що потрібно зробити на цьому кроці")


class Plan(BaseModel):
    """Структурований план виконання задачі, який генерує planner-вузол."""

    goal: str = Field(..., min_length=3, description="Кінцева мета користувача")
    steps: List[PlanStep] = Field(..., min_length=1, description="Впорядкований список кроків")


class ReplanDecision(BaseModel):
    """Рішення replanner-вузла: чи завершено задачу, чи потрібно оновити план."""

    is_complete: bool = Field(..., description="True, якщо задачу повністю виконано")
    reasoning: str = Field(..., min_length=3, description="Коротке обґрунтування рішення")
    updated_steps: Optional[List[PlanStep]] = Field(
        default=None, description="Оновлений список кроків, якщо потрібне переплановування"
    )
    final_answer: Optional[str] = Field(
        default=None, description="Фінальна відповідь користувачу, якщо задача виконана"
    )
