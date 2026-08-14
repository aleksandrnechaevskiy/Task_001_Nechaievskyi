"""
Plan-and-Execute агент: декомпонує задачу користувача на кроки (planner),
виконує кожен крок за допомогою вкладеного ReAct-агента (executor) та
адаптивно переоцінює прогрес після кожного кроку (replanner).

Structured outputs: Plan та ReplanDecision (models.py) генеруються через
llm.with_structured_output(...).
"""
import operator
import time
from typing import Annotated, Any, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from .config import get_llm
from .models import Plan, ReplanDecision
from .react_agent import build_react_agent, make_initial_state
from .trajectory_logger import TrajectoryLogger

MAX_REPLAN_ITERATIONS = 6

PLANNER_PROMPT = """\
Ти — плановий модуль агента управління задачами/проєктами. Отримавши запит
користувача, розбий його на невеликий впорядкований список конкретних кроків,
які виконавчий агент зможе виконати за допомогою інструментів (create_task,
list_tasks, update_task_status, delete_task, search_knowledge_base).

Не виконуй кроки сам — лише склади план. Формулюй кроки чітко та конкретно.

Запит користувача: {input}
"""

REPLANNER_PROMPT = """\
Ти — модуль переоцінки прогресу (replanner) агента управління задачами.

Початкова мета користувача: {input}

Вже виконані кроки та їхні результати:
{past_steps}

Ще заплановані кроки:
{remaining_steps}

Оціни: чи мета користувача повністю досягнута?
- Якщо так — постав is_complete=True та сформулюй final_answer українською мовою
  з підсумком того, що зроблено.
- Якщо ні — постав is_complete=False та надай updated_steps: оновлений список
  кроків, які ще потрібно виконати (можеш прибрати вже виконані, додати нові
  або скоригувати наявні).
"""


class PlanExecuteState(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[tuple], operator.add]
    response: Optional[str]
    iterations: int
    start_time: float


def _format_past_steps(past_steps: List[tuple]) -> str:
    if not past_steps:
        return "(ще немає виконаних кроків)"
    lines = []
    for i, (step, result) in enumerate(past_steps, start=1):
        lines.append(f"{i}. Крок: {step}\n   Результат: {result}")
    return "\n".join(lines)


def _format_remaining_steps(plan: List[str]) -> str:
    if not plan:
        return "(немає запланованих кроків)"
    return "\n".join(f"- {s}" for s in plan)


def build_plan_execute_agent(
    llm: Optional[Any] = None,
    trajectory_logger: Optional[TrajectoryLogger] = None,
    max_iterations: int = MAX_REPLAN_ITERATIONS,
):
    llm = llm or get_llm()
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    logger = trajectory_logger

    # Вкладений ReAct-агент, яким виконується кожен окремий крок плану
    executor_agent = build_react_agent(llm=llm, trajectory_logger=logger)

    def planner_node(state: PlanExecuteState) -> dict:
        plan: Plan = planner_llm.invoke(PLANNER_PROMPT.format(input=state["input"]))
        step_descriptions = [s.description for s in sorted(plan.steps, key=lambda s: s.step_number)]
        if logger:
            logger.log_event("plan_created", {"goal": plan.goal, "steps": step_descriptions})
        return {"plan": step_descriptions, "iterations": 0}

    def executor_node(state: PlanExecuteState) -> dict:
        if not state["plan"]:
            return {}
        current_step = state["plan"][0]
        remaining = state["plan"][1:]

        step_prompt = (
            f"Виконай наступний крок плану, використовуючи доступні інструменти.\n"
            f"Загальна мета: {state['input']}\n"
            f"Поточний крок: {current_step}"
        )
        result_state = executor_agent.invoke(make_initial_state(step_prompt))
        result_text = result_state["messages"][-1].content

        if logger:
            logger.log_event("step_executed", {"step": current_step, "result_preview": str(result_text)[:300]})

        return {
            "plan": remaining,
            "past_steps": [(current_step, result_text)],
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        iterations = state["iterations"] + 1
        if iterations > max_iterations:
            if logger:
                logger.log_event("replan_limit_reached", {"iterations": iterations})
            return {
                "response": "Зупинено: досягнуто ліміту ітерацій переплановування.",
                "iterations": iterations,
            }

        prompt = REPLANNER_PROMPT.format(
            input=state["input"],
            past_steps=_format_past_steps(state["past_steps"]),
            remaining_steps=_format_remaining_steps(state["plan"]),
        )
        decision: ReplanDecision = replanner_llm.invoke(prompt)

        if logger:
            logger.log_event(
                "replan_decision",
                {
                    "is_complete": decision.is_complete,
                    "reasoning": decision.reasoning,
                    "updated_steps": [s.description for s in decision.updated_steps] if decision.updated_steps else None,
                },
            )

        if decision.is_complete:
            return {"response": decision.final_answer or decision.reasoning, "iterations": iterations}

        new_plan = state["plan"]
        if decision.updated_steps:
            new_plan = [s.description for s in sorted(decision.updated_steps, key=lambda s: s.step_number)]

        return {"plan": new_plan, "iterations": iterations}

    def should_continue(state: PlanExecuteState) -> str:
        if state.get("response"):
            return "end"
        if not state["plan"]:
            # Немає більше кроків, але replanner ще не підтвердив завершення —
            # даємо йому останній шанс визначитись, аби уникнути зациклення.
            return "end" if state["iterations"] > 0 else "replan"
        return "execute"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner", should_continue, {"execute": "executor", "replan": "replanner", "end": END}
    )

    return graph.compile()


def run_plan_execute_agent(user_message: str, trajectory_logger: Optional[TrajectoryLogger] = None) -> str:
    logger = trajectory_logger or TrajectoryLogger(run_name="plan_execute_agent")
    agent = build_plan_execute_agent(trajectory_logger=logger)
    initial_state: PlanExecuteState = {
        "input": user_message,
        "plan": [],
        "past_steps": [],
        "response": None,
        "iterations": 0,
        "start_time": time.time(),
    }
    final_state = agent.invoke(initial_state)
    return final_state.get("response") or "Агент завершив роботу без фінальної відповіді."
