import sys
from datetime import datetime
from uuid import uuid4

import config
from agent.agents.base import EventLog
from agent.agents.coordinator import Coordinator
from agent.agents.data_analyst import DataAnalyst
from agent.agents.web_researcher import WebResearcher
from agent.llm import create_chat_model
from agent.models import Task


def main():
    try:
        if not config.DATA_FILE.is_file():
            raise ValueError(f"CSV не найден: {config.DATA_FILE}")
        question = input("Цель анализа> ").strip()
        if not question:
            raise ValueError("Цель анализа не может быть пустой.")
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        log = EventLog(config.RUNS_DIR / run_id / "events.jsonl")
        model = create_chat_model()
        coordinator = Coordinator(model, log, DataAnalyst(model, log), WebResearcher(model, log))
        result = coordinator.run(Task(executor="coordinator", description=question,
                                      expected_result="Аналитический отчет", inputs={"csv_path": str(config.DATA_FILE)}))
        print(f"Статус: {result.status}\nРезультат: {result.data}\nЖурнал: {log.path}")
        for item in result.limitations:
            print(f"Ограничение: {item}")
        return 0 if result.status == "ok" else 1
    except (ValueError, OSError, EOFError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nОстановлено.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
