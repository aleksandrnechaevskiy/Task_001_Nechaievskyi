"""
Просте JSON-логування траєкторії виконання агента: кожен крок (виклик LLM,
виклик інструмента, рішення про продовження/зупинку) фіксується в список подій,
який потім можна зберегти у trajectory.json для аналізу.
"""
import json
import time
from typing import Any, Dict, List, Optional


class TrajectoryLogger:
    def __init__(self, run_name: str = "run") -> None:
        self.run_name = run_name
        self.started_at = time.time()
        self.events: List[Dict[str, Any]] = []

    def log_event(self, event_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        self.events.append(
            {
                "timestamp": time.time(),
                "elapsed_seconds": round(time.time() - self.started_at, 4),
                "event_type": event_type,
                "payload": payload or {},
            }
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "started_at": self.started_at,
            "total_events": len(self.events),
            "events": self.events,
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, ensure_ascii=False, indent=2, default=str)

    def reset(self) -> None:
        self.started_at = time.time()
        self.events = []
