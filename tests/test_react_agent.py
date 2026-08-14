"""
Базовий тест ReAct-циклу: перевіряємо, що граф коректно проходить
цикл LLM -> tool -> LLM -> END, використовуючи фейкову LLM
(без звернення до реального OpenAI API).
"""
from datetime import date, timedelta

from langchain_core.messages import AIMessage

from src.react_agent import build_react_agent, make_initial_state
from src.storage import store

FUTURE_DATE = (date.today() + timedelta(days=5)).strftime("%Y-%m-%d")


class FakeToolCallingLLM:
    """
    Мінімальна фейкова LLM: bind_tools повертає self, а invoke по черзі
    видає заплановані відповіді (script), імітуючи реальний цикл ReAct:
    спочатку рішення викликати інструмент, потім фінальну відповідь.
    """

    def __init__(self, script):
        self.script = script
        self.call_count = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        response = self.script[self.call_count]
        self.call_count += 1
        return response


def test_react_agent_calls_tool_then_finishes():
    fake_llm = FakeToolCallingLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_task",
                        "args": {"title": "Написати юніт-тести", "deadline": FUTURE_DATE},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="Готово, завдання створено.", tool_calls=[]),
        ]
    )

    agent = build_react_agent(llm=fake_llm)
    final_state = agent.invoke(make_initial_state("Створи завдання 'Написати юніт-тести'"))

    final_message = final_state["messages"][-1]
    assert final_message.content == "Готово, завдання створено."
    assert final_state["steps"] == 2

    # Переконуємось, що інструмент дійсно виконався та створив завдання в сховищі
    tasks = store.list()
    assert len(tasks) == 1
    assert tasks[0]["title"] == "Написати юніт-тести"


def test_react_agent_stops_after_max_steps():
    # LLM завжди повертає той самий tool_call з РІЗНИМИ аргументами (щоб не
    # спрацювала repeat-детекція) — перевіряємо, що спрацьовує ліміт max_steps.
    infinite_script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "list_tasks",
                    "args": {"project": f"project-{i}"},
                    "id": f"call_{i}",
                }
            ],
        )
        for i in range(20)
    ]
    fake_llm = FakeToolCallingLLM(script=infinite_script)

    agent = build_react_agent(llm=fake_llm, max_steps=3)
    final_state = agent.invoke(make_initial_state("Постійно перевіряй список завдань"))

    assert final_state["steps"] == 3


def test_react_agent_detects_repeated_tool_calls():
    # LLM двічі поспіль просить викликати ІДЕНТИЧНИЙ інструмент з тими самими
    # аргументами — граф має зупинитись через repeat detection, не чекаючи max_steps.
    repeated_call = {
        "name": "list_tasks",
        "args": {"project": "same-project"},
        "id": "call_x",
    }
    fake_llm = FakeToolCallingLLM(
        script=[
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "call_1"}]),
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "call_2"}]),
            AIMessage(content="Не мало б сюди дійти", tool_calls=[]),
        ]
    )

    agent = build_react_agent(llm=fake_llm, max_steps=10)
    final_state = agent.invoke(make_initial_state("Перевір список завдань кілька разів"))

    # Граф має зупинитись рівно після другого (повторного) виклику інструмента,
    # не дійшовши до третьої відповіді LLM.
    assert final_state["steps"] == 2
