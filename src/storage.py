"""
Просте in-memory сховище завдань. У реальному застосунку тут була б база даних,
але для навчального завдання достатньо структури в пам'яті процесу.
"""
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional


class TaskStore:
    """Потокобезпечність не гарантується навмисно — застосунок однопотоковий."""

    def __init__(self) -> None:
        self._tasks: Dict[str, dict] = {}

    def create(self, title: str, description: str, deadline: str, priority: str, project: str) -> dict:
        task_id = uuid.uuid4().hex[:8]
        task = {
            "id": task_id,
            "title": title,
            "description": description,
            "deadline": deadline,
            "priority": priority,
            "project": project,
            "status": "todo",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._tasks[task_id] = task
        return dict(task)

    def list(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        project: Optional[str] = None,
    ) -> List[dict]:
        result = list(self._tasks.values())
        if status is not None:
            result = [t for t in result if t["status"] == status]
        if priority is not None:
            result = [t for t in result if t["priority"] == priority]
        if project is not None:
            result = [t for t in result if t["project"] == project]
        return [dict(t) for t in result]

    def get(self, task_id: str) -> Optional[dict]:
        task = self._tasks.get(task_id)
        return dict(task) if task else None

    def update_status(self, task_id: str, new_status: str) -> Optional[dict]:
        task = self._tasks.get(task_id)
        if task is None:
            return None
        task["status"] = new_status
        task["updated_at"] = datetime.now(timezone.utc).isoformat()
        return dict(task)

    def delete(self, task_id: str) -> bool:
        if task_id in self._tasks:
            del self._tasks[task_id]
            return True
        return False

    def clear(self) -> None:
        self._tasks.clear()

    def seed_demo_data(self) -> None:
        """Додає декілька демонстраційних завдань для зручності тестування агента."""
        self.clear()
        self.create("Підготувати технічне завдання", "Опис вимог до нового модуля", "2026-09-01", "high", "backend")
        self.create("Провести код-рев'ю", "Перевірити pull request команди", "2026-08-20", "medium", "backend")
        self.create("Оновити документацію API", "Синхронізувати з останніми змінами", "2026-08-25", "low", "docs")


# Єдиний екземпляр сховища, який використовують усі інструменти агента
store = TaskStore()
