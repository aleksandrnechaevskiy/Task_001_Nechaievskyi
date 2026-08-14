"""
Демонстрація Human-in-the-Loop для ризикового інструмента delete_task.

Граф компілюється з interrupt_before=["tools"], тому щоразу, коли агент
збирається викликати БУДЬ-ЯКИЙ інструмент, виконання зупиняється перед вузлом
"tools". Ми перевіряємо, чи серед запланованих викликів є ризиковий
delete_task, і якщо так — питаємо підтвердження в людини:
  - approve  -> продовжуємо виконання графа (агент видаляє завдання);
  - reject   -> підміняємо останнє повідомлення на відмову і НЕ виконуємо
                видалення, одразу завершуючи розмову поясненням.

Не-ризикові інструменти (create_task, list_tasks тощо) продовжують
виконуватись автоматично, без зупинки, щоб не заважати звичайній роботі агента.
"""
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph.checkpoint.sqlite import SqliteSaver

from .react_agent import build_react_agent, make_initial_state
from .storage import store
from .tools import RISKY_TOOL_NAMES
from .trajectory_logger import TrajectoryLogger


def _pending_tool_calls(agent, config):
    snapshot = agent.get_state(config)
    last_message = snapshot.values["messages"][-1]
    return getattr(last_message, "tool_calls", []) or [], snapshot


def _contains_risky_call(tool_calls) -> bool:
    return any(tc.get("name") in RISKY_TOOL_NAMES for tc in tool_calls)


def run_with_human_approval(user_message: str, decision: str, db_path: str) -> str:
    """
    decision: "approve" або "reject" — рішення людини щодо ризикової операції.
    Повертає фінальну текстову відповідь агента.
    """
    if decision not in {"approve", "reject"}:
        raise ValueError("decision має бути 'approve' або 'reject'")

    logger = TrajectoryLogger(run_name=f"hitl_{decision}")
    config = {"configurable": {"thread_id": f"hitl-{decision}"}}

    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        checkpointer = SqliteSaver(conn)
        agent = build_react_agent(
            checkpointer=checkpointer, trajectory_logger=logger, interrupt_before=["tools"]
        )

        state = agent.invoke(make_initial_state(user_message), config)

        # Граф міг зупинитись і без ризикового виклику (наприклад, звичайний
        # create_task теж проходить через "tools"). Пропускаємо неризикові
        # зупинки автоматично, зупиняючись по-справжньому лише на delete_task.
        while True:
            tool_calls, snapshot = _pending_tool_calls(agent, config)
            if not snapshot.next:
                # Граф природно завершився
                break
            if not tool_calls or not _contains_risky_call(tool_calls):
                # Неризиковий виклик інструмента — просто продовжуємо
                logger.log_event("auto_continue_non_risky", {"tool_calls": tool_calls})
                state = agent.invoke(None, config)
                continue

            logger.log_event("human_review_required", {"tool_calls": tool_calls, "decision": decision})

            if decision == "approve":
                state = agent.invoke(None, config)
            else:
                # Відхилення: не виконуємо delete_task. Додаємо синтетичне
                # ToolMessage-відхилення для кожного tool_call, щоб LLM
                # коректно продовжив діалог, і завершуємо без реального видалення.
                last_ai: AIMessage = snapshot.values["messages"][-1]
                rejection_messages = [
                    ToolMessage(
                        tool_call_id=tc["id"],
                        content='{"status": "error", "error": "Операцію видалення відхилено людиною-оператором."}',
                    )
                    for tc in last_ai.tool_calls
                ]
                # as_node="tools" повідомляє LangGraph, що це оновлення заміняє
                # (ще не виконаний) вузол "tools" — тому виконання коректно
                # продовжиться до "agent", і LLM сформулює фінальну відповідь
                # на основі повідомлення про відхилення.
                agent.update_state(config, {"messages": rejection_messages}, as_node="tools")
                state = agent.invoke(None, config)
            break

    return state["messages"][-1].content


def demo_human_in_the_loop() -> None:
    import os

    from .config import DATA_DIR

    os.makedirs(DATA_DIR, exist_ok=True)
    db_path = os.path.join(DATA_DIR, "hitl_demo.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)

    store.seed_demo_data()
    task = list(store.list())[0]
    task_id = task["id"]
    print(f"Демонстраційне завдання для видалення: id={task_id}, title='{task['title']}'")

    print("\n--- Сценарій 1: людина СХВАЛЮЄ видалення ---")
    answer_approve = run_with_human_approval(
        f"Видали завдання з id={task_id}", decision="approve", db_path=db_path
    )
    print("Відповідь агента:", answer_approve)
    print("Завдання все ще існує в сховищі?", store.get(task_id) is not None)

    # Відновлюємо дані для другого сценарію
    store.seed_demo_data()
    task2 = list(store.list())[0]
    task_id2 = task2["id"]

    print("\n--- Сценарій 2: людина ВІДХИЛЯЄ видалення ---")
    answer_reject = run_with_human_approval(
        f"Видали завдання з id={task_id2}", decision="reject", db_path=db_path
    )
    print("Відповідь агента:", answer_reject)
    print("Завдання все ще існує в сховищі?", store.get(task_id2) is not None)


if __name__ == "__main__":
    demo_human_in_the_loop()
