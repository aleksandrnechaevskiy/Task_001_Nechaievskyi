"""
Тести валідації Pydantic v2 схем: коректні та некоректні вхідні дані.
"""
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from src.models import (
    CreateTaskInput,
    DeleteTaskInput,
    ListTasksInput,
    Plan,
    PlanStep,
    Priority,
    ReplanDecision,
    SearchKnowledgeBaseInput,
    TaskStatus,
    UpdateTaskStatusInput,
)

FUTURE_DATE = (date.today() + timedelta(days=30)).strftime("%Y-%m-%d")
PAST_DATE = (date.today() - timedelta(days=30)).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------
# CreateTaskInput
# --------------------------------------------------------------------------
def test_create_task_input_valid():
    task = CreateTaskInput(title="Написати звіт", deadline=FUTURE_DATE, priority="high", project="Q3")
    assert task.title == "Написати звіт"
    assert task.priority == Priority.HIGH
    assert task.project == "Q3"


def test_create_task_input_invalid_deadline_format():
    with pytest.raises(ValidationError):
        CreateTaskInput(title="Завдання", deadline="30-09-2026")  # неправильний формат


def test_create_task_input_deadline_in_past_rejected():
    with pytest.raises(ValidationError):
        CreateTaskInput(title="Завдання", deadline=PAST_DATE)


def test_create_task_input_blank_title_rejected():
    with pytest.raises(ValidationError):
        CreateTaskInput(title="   ", deadline=FUTURE_DATE)


def test_create_task_input_title_too_short_rejected():
    with pytest.raises(ValidationError):
        CreateTaskInput(title="ab", deadline=FUTURE_DATE)  # менше 3 символів


def test_create_task_input_invalid_priority_rejected():
    with pytest.raises(ValidationError):
        CreateTaskInput(title="Валідне завдання", deadline=FUTURE_DATE, priority="urgent-ish")


def test_create_task_input_default_values():
    task = CreateTaskInput(title="Мінімальне завдання", deadline=FUTURE_DATE)
    assert task.priority == Priority.MEDIUM
    assert task.project == "general"
    assert task.description == ""


# --------------------------------------------------------------------------
# UpdateTaskStatusInput / DeleteTaskInput
# --------------------------------------------------------------------------
def test_update_task_status_valid():
    upd = UpdateTaskStatusInput(task_id="abc123", new_status="done")
    assert upd.new_status == TaskStatus.DONE


def test_update_task_status_invalid_status_rejected():
    with pytest.raises(ValidationError):
        UpdateTaskStatusInput(task_id="abc123", new_status="finished")  # немає такого статусу


def test_update_task_status_blank_task_id_rejected():
    with pytest.raises(ValidationError):
        UpdateTaskStatusInput(task_id="   ", new_status="done")


def test_delete_task_input_valid():
    d = DeleteTaskInput(task_id="abc123")
    assert d.confirm is False


def test_delete_task_input_blank_task_id_rejected():
    with pytest.raises(ValidationError):
        DeleteTaskInput(task_id="")


# --------------------------------------------------------------------------
# ListTasksInput / SearchKnowledgeBaseInput
# --------------------------------------------------------------------------
def test_list_tasks_input_all_optional():
    filters = ListTasksInput()
    assert filters.status is None
    assert filters.priority is None
    assert filters.project is None


def test_search_knowledge_base_input_valid():
    q = SearchKnowledgeBaseInput(query="agile методологія", top_k=5)
    assert q.top_k == 5


def test_search_knowledge_base_input_top_k_out_of_range_rejected():
    with pytest.raises(ValidationError):
        SearchKnowledgeBaseInput(query="scrum", top_k=20)  # максимум 8


def test_search_knowledge_base_input_blank_query_rejected():
    with pytest.raises(ValidationError):
        SearchKnowledgeBaseInput(query="   ")


# --------------------------------------------------------------------------
# Plan / ReplanDecision (structured outputs)
# --------------------------------------------------------------------------
def test_plan_valid():
    plan = Plan(
        goal="Організувати спринт",
        steps=[
            PlanStep(step_number=1, description="Створити список завдань"),
            PlanStep(step_number=2, description="Призначити пріоритети"),
        ],
    )
    assert len(plan.steps) == 2


def test_plan_requires_at_least_one_step():
    with pytest.raises(ValidationError):
        Plan(goal="Порожній план", steps=[])


def test_replan_decision_complete():
    decision = ReplanDecision(is_complete=True, reasoning="Всі кроки виконано", final_answer="Готово!")
    assert decision.is_complete is True


def test_replan_decision_requires_reasoning():
    with pytest.raises(ValidationError):
        ReplanDecision(is_complete=False, reasoning="")
