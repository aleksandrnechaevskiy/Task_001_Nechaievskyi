"""
Демонстрація checkpointing через SqliteSaver:
  1. Створюємо ReAct-агента з SqliteSaver checkpointer'ом.
  2. Виконуємо перший запит у межах thread_id, зберігаємо стан.
  3. Отримуємо знімок стану через graph.get_state(config).
  4. Імітуємо "переривання" (нове підключення до тієї ж БД) та відновлюємо
     розмову, продовжуючи з того ж thread_id — попередні повідомлення нікуди
     не зникають.
"""
import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import CHECKPOINT_DB_PATH, DATA_DIR
from .react_agent import build_react_agent, make_initial_state
from .trajectory_logger import TrajectoryLogger


def _fresh_db_path() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CHECKPOINT_DB_PATH):
        os.remove(CHECKPOINT_DB_PATH)
    return CHECKPOINT_DB_PATH


def demo_checkpointing() -> None:
    db_path = _fresh_db_path()
    thread_id = "demo-thread-1"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"[1] Створюємо SqliteSaver з базою: {db_path}")
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        checkpointer = SqliteSaver(conn)
        logger = TrajectoryLogger(run_name="checkpoint_demo")
        agent = build_react_agent(checkpointer=checkpointer, trajectory_logger=logger)

        print("[2] Перший виклик агента в межах thread_id =", thread_id)
        state1 = agent.invoke(make_initial_state("Створи завдання 'Підготувати звіт' з дедлайном 2026-09-10"), config)
        print("    Відповідь агента:", state1["messages"][-1].content[:200])

        snapshot = agent.get_state(config)
        print("[3] Знімок стану (get_state) містить", len(snapshot.values["messages"]), "повідомлень")
        print("    Наступний вузол для виконання:", snapshot.next)

    print("[4] Імітуємо 'переривання процесу' — відкриваємо нове з'єднання з тією ж БД")
    with sqlite3.connect(db_path, check_same_thread=False) as conn2:
        checkpointer2 = SqliteSaver(conn2)
        agent2 = build_react_agent(checkpointer=checkpointer2)

        restored_snapshot = agent2.get_state(config)
        print(
            "    Відновлено", len(restored_snapshot.values["messages"]), "повідомлень із попередньої сесії"
        )

        from langchain_core.messages import HumanMessage

        # Завдяки checkpointer'у достатньо передати лише НОВЕ повідомлення:
        # попередня історія автоматично підтягується зі збереженого стану
        # (поле messages має reducer operator.add).
        state2 = agent2.invoke({"messages": [HumanMessage(content="Покажи список усіх завдань")]}, config)
        print("[5] Відповідь після відновлення:", state2["messages"][-1].content[:300])

    print("\nCheckpointing demo завершено успішно.")


if __name__ == "__main__":
    demo_checkpointing()
