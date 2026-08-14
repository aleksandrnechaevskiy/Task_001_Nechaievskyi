"""
Точка входу для демонстрації агентної системи управління задачами/проєктами.

Використання:
    python main.py react "Створи завдання 'Підготувати звіт' з дедлайном 2026-09-15"
    python main.py plan  "Організуй спринт: створи 2 завдання та порадь методологію"
    python main.py checkpoint
    python main.py hitl
    python main.py compare "Створи завдання 'Тестове' з дедлайном 2026-09-15"

Перед запуском переконайтесь, що:
  1. Встановлено залежності:      pip install -r requirements.txt
  2. Створено файл .env на основі .env.example з вашим OPENAI_API_KEY
"""
import json
import sys
import time

from src.config import DATA_DIR, TRAJECTORY_LOG_PATH
from src.storage import store
from src.trajectory_logger import TrajectoryLogger


def cmd_react(user_message: str) -> None:
    from src.react_agent import build_react_agent, make_initial_state

    store.seed_demo_data()
    logger = TrajectoryLogger(run_name="react_agent")
    agent = build_react_agent(trajectory_logger=logger)

    print(f"Запит користувача: {user_message}\n")
    final_state = agent.invoke(make_initial_state(user_message))
    print("Відповідь агента:\n", final_state["messages"][-1].content)

    logger.save(TRAJECTORY_LOG_PATH)
    print(f"\nJSON-траєкторію збережено у: {TRAJECTORY_LOG_PATH}")


def cmd_plan(user_message: str) -> None:
    from src.plan_execute_agent import run_plan_execute_agent

    store.seed_demo_data()
    logger = TrajectoryLogger(run_name="plan_execute_agent")

    print(f"Запит користувача: {user_message}\n")
    answer = run_plan_execute_agent(user_message, trajectory_logger=logger)
    print("Фінальна відповідь агента:\n", answer)

    logger.save(TRAJECTORY_LOG_PATH)
    print(f"\nJSON-траєкторію збережено у: {TRAJECTORY_LOG_PATH}")


def cmd_checkpoint() -> None:
    from src.checkpoint_demo import demo_checkpointing

    demo_checkpointing()


def cmd_hitl() -> None:
    from src.hitl_demo import demo_human_in_the_loop

    demo_human_in_the_loop()


def cmd_compare(user_message: str) -> None:
    """Бонусне порівняння ReAct vs Plan-and-Execute на одній задачі."""
    from src.plan_execute_agent import run_plan_execute_agent
    from src.react_agent import build_react_agent, make_initial_state

    results = {}

    store.seed_demo_data()
    logger_react = TrajectoryLogger(run_name="compare_react")
    agent = build_react_agent(trajectory_logger=logger_react)
    t0 = time.time()
    final_state = agent.invoke(make_initial_state(user_message))
    results["react"] = {
        "answer": final_state["messages"][-1].content,
        "steps": final_state["steps"],
        "seconds": round(time.time() - t0, 2),
    }

    store.seed_demo_data()
    logger_plan = TrajectoryLogger(run_name="compare_plan_execute")
    t0 = time.time()
    answer = run_plan_execute_agent(user_message, trajectory_logger=logger_plan)
    plan_events = [e for e in logger_plan.events if e["event_type"] == "step_executed"]
    results["plan_execute"] = {
        "answer": answer,
        "executed_steps": len(plan_events),
        "seconds": round(time.time() - t0, 2),
    }

    print(json.dumps(results, ensure_ascii=False, indent=2))


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else ""

    if command == "react":
        cmd_react(arg or "Створи завдання 'Підготувати звіт' з дедлайном 2026-09-15")
    elif command == "plan":
        cmd_plan(arg or "Створи два завдання для запуску проєкту та порадь методологію управління ними")
    elif command == "checkpoint":
        cmd_checkpoint()
    elif command == "hitl":
        cmd_hitl()
    elif command == "compare":
        cmd_compare(arg or "Створи завдання 'Тестове завдання' з дедлайном 2026-09-15")
    else:
        print(f"Невідома команда: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
