"""
ReAct-агент у LangGraph для домену управління задачами/проєктами.

Захисні механізми:
  - max_steps       — обмеження на кількість кроків LLM (циклів "думка -> дія");
  - timeout         — обмеження за часом виконання (секунди) від початку запуску;
  - repeat detection — якщо агент двічі поспіль намагається викликати той самий
                        інструмент з тими самими аргументами, виконання зупиняється,
                        щоб уникнути нескінченних циклів.

Кожен крок (виклик LLM, виклик інструмента, зупинка через ліміт) логується в
JSON-траєкторію через TrajectoryLogger.
"""
import json
import operator
import time
from typing import Annotated, Any, List, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from .config import MAX_STEPS, TIMEOUT_SECONDS, get_llm
from .tools import ALL_TOOLS
from .trajectory_logger import TrajectoryLogger

SYSTEM_PROMPT = """\
Ти — асистент з управління задачами та проєктами. Ти допомагаєш користувачу
створювати завдання, переглядати їх список, оновлювати статус, видаляти завдання
та шукати поради щодо методологій управління проєктами (Agile, Scrum, GTD тощо)
через базу знань.

Правила:
1. Використовуй інструменти, коли потрібно виконати дію над завданнями або
   знайти інформацію в базі знань. Не вигадуй дані про завдання самостійно.
2. Дедлайни завжди вказуй у форматі YYYY-MM-DD.
3. Перед видаленням завдання (delete_task) переконайся, що task_id правильний —
   ця операція незворотна і потребує підтвердження людини.
4. Коли завдання виконано, дай користувачу чітку фінальну відповідь без
   зайвих викликів інструментів.
5. Відповідай українською мовою.
"""


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    steps: int
    start_time: float
    tool_call_signatures: List[str]
    stop_reason: Optional[str]


def _tool_call_signature(tool_calls: List[dict]) -> str:
    normalized = sorted(
        (tc.get("name", ""), json.dumps(tc.get("args", {}), sort_keys=True, ensure_ascii=False))
        for tc in tool_calls
    )
    return json.dumps(normalized, ensure_ascii=False)


def build_react_agent(
    llm: Optional[Any] = None,
    tools: Optional[List[Any]] = None,
    max_steps: int = MAX_STEPS,
    timeout_seconds: int = TIMEOUT_SECONDS,
    trajectory_logger: Optional[TrajectoryLogger] = None,
    checkpointer: Optional[Any] = None,
    interrupt_before: Optional[List[str]] = None,
):
    """
    Будує та компілює граф ReAct-агента.

    Параметри llm/tools дозволяють підміняти реальний LLM на фейковий у тестах.
    """
    llm = llm or get_llm()
    tools = tools if tools is not None else ALL_TOOLS
    tool_node = ToolNode(tools)
    llm_with_tools = llm.bind_tools(tools)
    logger = trajectory_logger

    def call_model(state: AgentState) -> dict:
        elapsed = time.time() - state["start_time"]
        if elapsed > timeout_seconds:
            if logger:
                logger.log_event("timeout_before_llm_call", {"elapsed_seconds": elapsed})
            return {
                "messages": [AIMessage(content="Зупинено: перевищено ліміт часу виконання (timeout).")],
                "stop_reason": "timeout",
            }

        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

        response = llm_with_tools.invoke(messages)

        if logger:
            tool_calls = getattr(response, "tool_calls", None) or []
            logger.log_event(
                "llm_call",
                {
                    "step": state["steps"] + 1,
                    "content_preview": (response.content or "")[:300],
                    "tool_calls": [{"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls],
                },
            )

        return {"messages": [response], "steps": state["steps"] + 1}

    def call_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", []) or []
        signature = _tool_call_signature(tool_calls)

        result = tool_node.invoke(state)

        if logger:
            for m in result.get("messages", []):
                logger.log_event(
                    "tool_result",
                    {"tool_name": getattr(m, "name", None), "content_preview": str(m.content)[:300]},
                )

        return {
            "messages": result["messages"],
            "tool_call_signatures": state["tool_call_signatures"] + [signature],
        }

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        elapsed = time.time() - state["start_time"]

        if state.get("stop_reason"):
            return "end"

        if state["steps"] >= max_steps:
            if logger:
                logger.log_event("max_steps_reached", {"steps": state["steps"]})
            return "end"

        if elapsed > timeout_seconds:
            if logger:
                logger.log_event("timeout_reached", {"elapsed_seconds": elapsed})
            return "end"

        if not isinstance(last, AIMessage) or not getattr(last, "tool_calls", None):
            return "end"

        signature = _tool_call_signature(last.tool_calls)
        if signature in state["tool_call_signatures"]:
            if logger:
                logger.log_event("repeat_detected", {"signature": signature})
            return "end"

        return "continue"

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", call_tools)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
    graph.add_edge("tools", "agent")

    compile_kwargs = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    if interrupt_before is not None:
        compile_kwargs["interrupt_before"] = interrupt_before

    return graph.compile(**compile_kwargs)


def make_initial_state(user_message: str) -> AgentState:
    from langchain_core.messages import HumanMessage

    return {
        "messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message)],
        "steps": 0,
        "start_time": time.time(),
        "tool_call_signatures": [],
        "stop_reason": None,
    }


def run_react_agent(user_message: str, trajectory_logger: Optional[TrajectoryLogger] = None) -> str:
    """Зручна функція для одноразового запуску ReAct-агента без checkpointer."""
    logger = trajectory_logger or TrajectoryLogger(run_name="react_agent")
    agent = build_react_agent(trajectory_logger=logger)
    final_state = agent.invoke(make_initial_state(user_message))
    final_message = final_state["messages"][-1]
    return final_message.content
