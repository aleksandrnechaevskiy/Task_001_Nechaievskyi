"""
Тести доменних інструментів (tools.py): успішні сценарії та обробку помилок.
Усі відповіді інструментів мають бути валідним JSON зі статусом ok/error.
"""
import json
from datetime import date, timedelta

import pytest

from src import tools
from src.storage import store

FUTURE_DATE = (date.today() + timedelta(days=10)).strftime("%Y-%m-%d")


def _invoke(tool, **kwargs):
    result = tool.invoke(kwargs)
    return json.loads(result)


# --------------------------------------------------------------------------
# create_task
# --------------------------------------------------------------------------
def test_create_task_success():
    result = _invoke(tools.create_task, title="Написати тести", deadline=FUTURE_DATE, priority="high")
    assert result["status"] == "ok"
    assert result["data"]["title"] == "Написати тести"
    assert result["data"]["status"] == "todo"
    assert "id" in result["data"]


def test_create_task_invalid_deadline_returns_error_not_exception():
    result = _invoke(tools.create_task, title="Некоректне завдання", deadline="не дата")
    assert result["status"] == "error"
    assert "error" in result


# --------------------------------------------------------------------------
# list_tasks
# --------------------------------------------------------------------------
def test_list_tasks_returns_created_tasks():
    _invoke(tools.create_task, title="Завдання один", deadline=FUTURE_DATE, project="alpha")
    _invoke(tools.create_task, title="Завдання два", deadline=FUTURE_DATE, project="beta")

    result = _invoke(tools.list_tasks)
    assert result["status"] == "ok"
    assert result["data"]["count"] == 2


def test_list_tasks_filters_by_project():
    _invoke(tools.create_task, title="Завдання альфа", deadline=FUTURE_DATE, project="alpha")
    _invoke(tools.create_task, title="Завдання бета", deadline=FUTURE_DATE, project="beta")

    result = _invoke(tools.list_tasks, project="alpha")
    assert result["data"]["count"] == 1
    assert result["data"]["tasks"][0]["project"] == "alpha"


# --------------------------------------------------------------------------
# update_task_status
# --------------------------------------------------------------------------
def test_update_task_status_success():
    created = _invoke(tools.create_task, title="Завдання для оновлення", deadline=FUTURE_DATE)
    task_id = created["data"]["id"]

    result = _invoke(tools.update_task_status, task_id=task_id, new_status="done")
    assert result["status"] == "ok"
    assert result["data"]["status"] == "done"


def test_update_task_status_nonexistent_task_returns_error():
    result = _invoke(tools.update_task_status, task_id="nonexistent", new_status="done")
    assert result["status"] == "error"


# --------------------------------------------------------------------------
# delete_task (ризиковий інструмент)
# --------------------------------------------------------------------------
def test_delete_task_success():
    created = _invoke(tools.create_task, title="Завдання для видалення", deadline=FUTURE_DATE)
    task_id = created["data"]["id"]

    result = _invoke(tools.delete_task, task_id=task_id)
    assert result["status"] == "ok"
    assert store.get(task_id) is None


def test_delete_task_nonexistent_returns_error_and_does_not_raise():
    result = _invoke(tools.delete_task, task_id="does-not-exist")
    assert result["status"] == "error"


# --------------------------------------------------------------------------
# search_knowledge_base (з підміненою ChromaDB-колекцією, без звернення до OpenAI)
# --------------------------------------------------------------------------
class _FakeCollection:
    def query(self, query_texts, n_results):
        return {
            "ids": [["agile", "scrum"][:n_results]],
            "documents": [["Опис Agile...", "Опис Scrum..."][:n_results]],
            "metadatas": [[{"topic": "Agile"}, {"topic": "Scrum"}][:n_results]],
            "distances": [[0.1, 0.2][:n_results]],
        }


def test_search_knowledge_base_success(monkeypatch):
    monkeypatch.setattr("src.knowledge_base.get_or_init_collection", lambda: _FakeCollection())

    result = _invoke(tools.search_knowledge_base, query="agile методологія", top_k=2)
    assert result["status"] == "ok"
    assert len(result["data"]["results"]) == 2
    assert result["data"]["results"][0]["id"] == "agile"


def test_search_knowledge_base_handles_backend_error(monkeypatch):
    def _raise():
        raise RuntimeError("ChromaDB недоступна")

    monkeypatch.setattr("src.knowledge_base.get_or_init_collection", _raise)

    result = _invoke(tools.search_knowledge_base, query="scrum практики")
    assert result["status"] == "error"


def test_all_tools_registered():
    names = {t.name for t in tools.ALL_TOOLS}
    assert names == {"create_task", "list_tasks", "update_task_status", "delete_task", "search_knowledge_base"}
    assert "delete_task" in tools.RISKY_TOOL_NAMES
