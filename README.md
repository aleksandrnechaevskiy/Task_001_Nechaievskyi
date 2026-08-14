# Агентна система управління задачами/проєктами (LangGraph)

Практичне завдання: автономна LLM-агентна система для домену **task & project
management** — створення завдань, перегляд, оновлення статусу, видалення
(з human-in-the-loop) та пошук порад з методологій управління проєктами
(agentic RAG). Модель — OpenAI (`gpt-4o-mini` за замовчуванням).

## Структура проєкту

```
agent_project/
├── main.py                     # CLI точка входу для запуску демонстрацій
├── requirements.txt
├── .env.example                 # шаблон змінних середовища
├── data/                        # sqlite checkpoints, chroma_db, trajectory.json (генеруються)
│   └── trajectory_sample.json    # приклад формату JSON-логу (згенеровано фейковою LLM)
├── src/
│   ├── config.py                 # завантаження .env, створення LLM-клієнта
│   ├── models.py                 # Pydantic v2 схеми tools + Plan/ReplanDecision
│   ├── storage.py                 # in-memory сховище завдань
│   ├── tools.py                   # 5 доменних інструментів (LangChain StructuredTool)
│   ├── knowledge_base.py          # ChromaDB база знань (11 документів) + RAG-пошук
│   ├── trajectory_logger.py       # JSON-логування траєкторії виконання
│   ├── react_agent.py             # ReAct-агент (LangGraph) із захисними механізмами
│   ├── plan_execute_agent.py      # Plan-and-Execute агент (planner/executor/replanner)
│   ├── checkpoint_demo.py         # демонстрація SqliteSaver: save/restore/get_state
│   └── hitl_demo.py               # демонстрація human-in-the-loop для delete_task
└── tests/
    ├── test_schemas.py            # 20 тестів валідації Pydantic-схем
    ├── test_tools.py              # тести інструментів (успіх + обробка помилок)
    └── test_react_agent.py        # базовий тест ReAct-циклу (з фейковою LLM)
```

## Встановлення та запуск

```bash
cd agent_project
python3 -m venv venv && source venv/bin/activate     # опційно, але рекомендовано
pip install -r requirements.txt

cp .env.example .env
# відкрийте .env і вкажіть свій OPENAI_API_KEY
```

### Запуск ReAct-агента

```bash
python main.py react "Створи завдання 'Підготувати звіт' з дедлайном 2026-09-15"
```

### Запуск Plan-and-Execute агента

```bash
python main.py plan "Створи два завдання для запуску проєкту та порадь методологію управління ними"
```

### Демонстрація checkpointing (SqliteSaver)

```bash
python main.py checkpoint
```
Скрипт створює SQLite-базу `data/checkpoints.sqlite`, виконує перший запит,
показує знімок стану через `get_state()`, потім відкриває **нове з'єднання**
з тією ж базою (імітуючи перезапуск процесу) і продовжує розмову — попередня
історія повідомлень відновлюється автоматично.

### Демонстрація human-in-the-loop (delete_task)

```bash
python main.py hitl
```
Граф компілюється з `interrupt_before=["tools"]`. Коли агент намагається
викликати ризиковий інструмент `delete_task`, виконання зупиняється й
демонструються обидва сценарії:
- **approve** — людина підтверджує, завдання видаляється;
- **reject** — людина відхиляє, у граф підставляється синтетичне
  `ToolMessage` з відмовою (`as_node="tools"`), видалення не відбувається.

### Бонус: порівняння ReAct vs Plan-and-Execute

```bash
python main.py compare "Створи завдання 'Тестове' з дедлайном 2026-09-15"
```
Виводить JSON з кількістю кроків/ітерацій та часом виконання для обох підходів
на одній і тій самій задачі.

## Тести

```bash
pytest -v
```

Усі 34 тести (валідація схем, tools, базовий ReAct-цикл) виконуються **без
звернення до OpenAI API** — LLM підмінена фейковим об'єктом (`FakeToolCallingLLM`)
у `tests/test_react_agent.py`, а RAG-колекція підмінена в `tests/test_tools.py`,
тому `pytest` можна запускати навіть без встановленого `OPENAI_API_KEY`.
Команди `main.py react/plan/checkpoint/hitl/compare` потребують реального ключа,
оскільки звертаються до OpenAI API.

## Огляд реалізованих компонентів

### 1. Інструменти (`src/tools.py`, `src/models.py`)
5 доменних tools із Pydantic v2 схемами (`BaseModel`, `Field`, `field_validator`):
`create_task`, `list_tasks`, `update_task_status`, `delete_task` (ризиковий),
`search_knowledge_base`. Кожен повертає JSON `{"status": "ok", "data": ...}`
або `{"status": "error", "error": ...}` і ніколи не кидає виняток назовні
(помилки валідації перехоплюються через `handle_validation_error`).

### 2. ReAct-агент (`src/react_agent.py`)
Граф LangGraph `agent -> tools -> agent -> ... -> END` із захисними механізмами:
- `max_steps` (за замовчуванням 10) — обмеження кількості кроків LLM;
- `timeout_seconds` (за замовчуванням 120) — обмеження за часом;
- детекція повторів — зупинка, якщо LLM двічі поспіль просить викликати
  той самий інструмент з тими самими аргументами;
- кожен крок логується в `TrajectoryLogger` → `data/trajectory.json`.

### 3. Plan-and-Execute агент (`src/plan_execute_agent.py`)
Три вузли:
- **planner** — `llm.with_structured_output(Plan)` розбиває запит на кроки;
- **executor** — виконує поточний крок вкладеним ReAct-агентом;
- **replanner** — `llm.with_structured_output(ReplanDecision)` оцінює прогрес
  і або завершує роботу (`is_complete=True`), або оновлює план.

### 4. Checkpointing (`src/checkpoint_demo.py`)
`SqliteSaver` зберігає стан графа між викликами в межах `thread_id`.
Демонструється збереження, `get_state()` та відновлення після "перезапуску"
(нове з'єднання з тією ж SQLite-базою).

### 5. Agentic RAG (`src/knowledge_base.py`)
База знань ChromaDB з 11 документами про практики управління задачами/проєктами
(Agile, Scrum, Kanban, GTD, SMART, Eisenhower Matrix, Pomodoro, OKR, Critical
Path Method, RACI, Deadline Management). Агент сам вирішує, коли викликати
`search_knowledge_base` — інструмент викликається лише за потреби (наприклад,
коли користувач запитує пораду щодо методології).

### 6. Human-in-the-Loop (`src/hitl_demo.py`)
`interrupt_before=["tools"]` зупиняє граф перед виконанням будь-якого
інструмента. Неризикові виклики (`create_task`, `list_tasks` тощо)
продовжуються автоматично; для `delete_task` демонструються сценарії
підтвердження та відхилення.

### 7. Тести (`tests/`)
- `test_schemas.py` — 20 тестів валідації Pydantic-схем (коректні/некоректні входи);
- `test_tools.py` — тести інструментів: успішні виклики, обробка помилок,
  фільтрація, RAG-пошук з підміненою колекцією ChromaDB;
- `test_react_agent.py` — базовий тест ReAct-циклу з фейковою LLM, включно з
  перевіркою `max_steps` та детекції повторів.

## Відомі обмеження

- Сховище завдань — in-memory (`src/storage.py`), дані не зберігаються між
  запусками `main.py` (окрім стану самого графа, який зберігається окремо
  через checkpointer).
- ChromaDB embeddings використовують OpenAI (`text-embedding-3-small`) —
  для роботи `search_knowledge_base` та демо-команд потрібен дійсний
  `OPENAI_API_KEY`.
## Результати запусків
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python main.py react "Створи завдання 'Підготувати звіт' з дедлайном 2026-09-15"
Запит користувача: Створи завдання 'Підготувати звіт' з дедлайном 2026-09-15

Відповідь агента:
 Завдання "Підготувати звіт" було успішно створено з дедлайном 2026-09-15.

JSON-траєкторію збережено у: /Users/alexandrnechayevski/Downloads/agent_project/data/trajectory.json
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python main.py plan "Створи два завдання для запуску проєкту та порадь методологію управління ними"
Запит користувача: Створи два завдання для запуску проєкту та порадь методологію управління ними

Фінальна відповідь агента:
 Зупинено: досягнуто ліміту ітерацій переплановування.

JSON-траєкторію збережено у: /Users/alexandrnechayevski/Downloads/agent_project/data/trajectory.json
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python main.py checkpoint
[1] Створюємо SqliteSaver з базою: /Users/alexandrnechayevski/Downloads/agent_project/data/checkpoints.sqlite
[2] Перший виклик агента в межах thread_id = demo-thread-1
    Відповідь агента: Завдання "Підготувати звіт" успішно створено з дедлайном 2026-09-10.
[3] Знімок стану (get_state) містить 5 повідомлень
    Наступний вузол для виконання: ()
[4] Імітуємо 'переривання процесу' — відкриваємо нове з'єднання з тією ж БД
    Відновлено 5 повідомлень із попередньої сесії
[5] Відповідь після відновлення: Ось список усіх завдань:

1. **Завдання:** Підготувати звіт  
   **Дедлайн:** 2026-09-10  
   **Пріоритет:** Середній  
   **Статус:** У черзі (todo)  
   **Проєкт:** Загальний  

Checkpointing demo завершено успішно.
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python main.py hitl 
Демонстраційне завдання для видалення: id=14b5bfd8, title='Підготувати технічне завдання'

--- Сценарій 1: людина СХВАЛЮЄ видалення ---
Відповідь агента: Видалення завдання є незворотною операцією. Будь ласка, підтверджте, що ви дійсно хочете видалити завдання з id=14b5bfd8.
Завдання все ще існує в сховищі? True

--- Сценарій 2: людина ВІДХИЛЯЄ видалення ---
Відповідь агента: Видалення завдання є незворотною операцією. Будь ласка, підтверджте, що ви дійсно хочете видалити завдання з id=56c65903.
Завдання все ще існує в сховищі? True
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python main.py compare "Створи завдання 'Тестове' з дедлайном 2026-09-15"
{
  "react": {
    "answer": "Завдання \"Тестове\" було успішно створено з дедлайном 2026-09-15.",
    "steps": 2,
    "seconds": 2.31
  },
  "plan_execute": {
    "answer": "Завдання 'Тестове' успішно створено з дедлайном 2026-09-15.",
    "executed_steps": 1,
    "seconds": 6.16
  }
}
(venv) (base) alexandrnechayevski@MacBook-Air-Admin agent_project % python -m pytest -v 
================================= test session starts =================================
platform darwin -- Python 3.13.7, pytest-9.1.1, pluggy-1.6.0 -- /Users/alexandrnechayevski/Downloads/agent_project/venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/alexandrnechayevski/Downloads/agent_project
plugins: langsmith-0.10.18, anyio-4.14.2
collected 34 items                                                                    

tests/test_react_agent.py::test_react_agent_calls_tool_then_finishes PASSED     [  2%]
tests/test_react_agent.py::test_react_agent_stops_after_max_steps PASSED        [  5%]
tests/test_react_agent.py::test_react_agent_detects_repeated_tool_calls PASSED  [  8%]
tests/test_schemas.py::test_create_task_input_valid PASSED                      [ 11%]
tests/test_schemas.py::test_create_task_input_invalid_deadline_format PASSED    [ 14%]
tests/test_schemas.py::test_create_task_input_deadline_in_past_rejected PASSED  [ 17%]
tests/test_schemas.py::test_create_task_input_blank_title_rejected PASSED       [ 20%]
tests/test_schemas.py::test_create_task_input_title_too_short_rejected PASSED   [ 23%]
tests/test_schemas.py::test_create_task_input_invalid_priority_rejected PASSED  [ 26%]
tests/test_schemas.py::test_create_task_input_default_values PASSED             [ 29%]
tests/test_schemas.py::test_update_task_status_valid PASSED                     [ 32%]
tests/test_schemas.py::test_update_task_status_invalid_status_rejected PASSED   [ 35%]
tests/test_schemas.py::test_update_task_status_blank_task_id_rejected PASSED    [ 38%]
tests/test_schemas.py::test_delete_task_input_valid PASSED                      [ 41%]
tests/test_schemas.py::test_delete_task_input_blank_task_id_rejected PASSED     [ 44%]
tests/test_schemas.py::test_list_tasks_input_all_optional PASSED                [ 47%]
tests/test_schemas.py::test_search_knowledge_base_input_valid PASSED            [ 50%]
tests/test_schemas.py::test_search_knowledge_base_input_top_k_out_of_range_rejected PASSED [ 52%]
tests/test_schemas.py::test_search_knowledge_base_input_blank_query_rejected PASSED [ 55%]
tests/test_schemas.py::test_plan_valid PASSED                                   [ 58%]
tests/test_schemas.py::test_plan_requires_at_least_one_step PASSED              [ 61%]
tests/test_schemas.py::test_replan_decision_complete PASSED                     [ 64%]
tests/test_schemas.py::test_replan_decision_requires_reasoning PASSED           [ 67%]
tests/test_tools.py::test_create_task_success PASSED                            [ 70%]
tests/test_tools.py::test_create_task_invalid_deadline_returns_error_not_exception PASSED [ 73%]
tests/test_tools.py::test_list_tasks_returns_created_tasks PASSED               [ 76%]
tests/test_tools.py::test_list_tasks_filters_by_project PASSED                  [ 79%]
tests/test_tools.py::test_update_task_status_success PASSED                     [ 82%]
tests/test_tools.py::test_update_task_status_nonexistent_task_returns_error PASSED [ 85%]
tests/test_tools.py::test_delete_task_success PASSED                            [ 88%]
tests/test_tools.py::test_delete_task_nonexistent_returns_error_and_does_not_raise PASSED [ 91%]
tests/test_tools.py::test_search_knowledge_base_success PASSED                  [ 94%]
tests/test_tools.py::test_search_knowledge_base_handles_backend_error PASSED    [ 97%]
tests/test_tools.py::test_all_tools_registered PASSED                           [100%]

================================= 34 passed in 0.81s ==================================
