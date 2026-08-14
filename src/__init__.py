"""
Агентна система для управління задачами/проєктами (task & project management).

Пакет містить:
- models.py            — Pydantic v2 схеми інструментів та structured outputs
- storage.py            — просте in-memory сховище завдань
- tools.py               — доменні LangChain tools з валідацією та обробкою помилок
- knowledge_base.py      — agentic RAG на базі ChromaDB
- trajectory_logger.py   — JSON-логування траєкторії виконання агента
- react_agent.py         — ReAct-агент у LangGraph із захисними механізмами
- plan_execute_agent.py  — Plan-and-Execute агент (planner -> executor -> replanner)
- checkpoint_demo.py     — демонстрація SqliteSaver (збереження/відновлення стану)
- hitl_demo.py           — демонстрація human-in-the-loop для видалення завдань
"""
