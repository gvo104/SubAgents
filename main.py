import sys
import json
import signal
from datetime import datetime
from uuid import uuid4

import config
from agent.agents.base import EventLog
from agent.agents.coordinator import Coordinator
from agent.agents.data_analyst import DataAnalyst
from agent.agents.web_researcher import WebResearcher
from agent.llm import create_chat_model
from agent.models import Task
from agent.chart_requirements import chart_requirement
from agent.reporting import save_report
from agent.recovery import recover_run
from agent.run_metadata import save_run_metadata


def _format_number(value):
    if value is None:
        return "нет данных"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def print_calculation(calculation):
    name = calculation.get("description", "")
    value = calculation.get("value")
    print(f"Расчет [{calculation.get('id')}]: {name}")
    if name == "overview" and isinstance(value, dict):
        print(f"  Строк: {value.get('rows')}; столбцов: {value.get('column_count')}; дубликатов: {value.get('duplicate_rows')}")
        columns = value.get("columns") or {}
        print("  Пропуски: " + ", ".join(f"{key}={item.get('missing')}" for key, item in columns.items()))
        print(f"  Страны: {', '.join(value.get('countries') or [])}; годы: {(value.get('years') or {}).get('min')}–{(value.get('years') or {}).get('max')}")
    elif name == "statistics" and isinstance(value, dict):
        for column, metrics in value.items():
            print(f"  {column}: n={metrics.get('count')}; среднее={_format_number(metrics.get('mean'))}; медиана={_format_number(metrics.get('median'))}; диапазон={_format_number(metrics.get('min'))}–{_format_number(metrics.get('max'))}; Q1={_format_number(metrics.get('q25'))}; Q3={_format_number(metrics.get('q75'))}")
    elif name == "correlations" and isinstance(value, list):
        for item in value:
            print(f"  {item.get('x')} / {item.get('y')}: r={_format_number(item.get('pearson'))}; n={item.get('count')}" + (f"; {item['reason']}" if item.get('reason') else ""))
    else:
        records = value if isinstance(value, list) else [value]
        for record in records[:10]:
            print("  " + json.dumps(record, ensure_ascii=False))
        if len(records) > 10:
            print(f"  Показано 10 из {len(records)} записей; полный результат — в журнале.")


def print_result(result, log_path):
    print(f"Статус: {result.status}\nПричина завершения: {result.stop_reason}")
    if isinstance(result.data, str) and result.data.strip():
        print(f"Результат: {result.data}")
    for step in result.observations:
        action = step.get("action") or {}
        observation = step.get("observation") or {}
        if not isinstance(observation, dict):
            continue
        data = observation.get("data") or {}
        if not isinstance(data, dict):
            continue
        if action.get("tool") == "data_analyst":
            print(f"Анализ: {observation.get('status')}; расчетов: {len(data.get('calculations', []))}")
            for calculation in data.get("calculations", []):
                print_calculation(calculation)
            for chart in data.get("charts", []):
                print(f"График: {chart.get('title')} — {chart.get('path')}")
        elif action.get("tool") == "web_researcher":
            print(f"Исследование: {observation.get('status')}")
            sources = {source.get("id"): source for source in data.get("sources", [])}
            if data.get("facts"):
                print("Внешние сведения (сформулированы моделью, требуют проверки по источникам):")
            for fact in data.get("facts", []):
                print(f"- {fact.get('description', '')}")
                if fact.get("relation"):
                    print(f"  Связь с анализом: {fact['relation']}")
                for source_id in fact.get("source_ids", []):
                    source = sources.get(source_id)
                    if source:
                        date = f"; опубликовано: {source['published']}" if source.get("published") else ""
                        print(f"  Источник [{source_id}]: {source.get('title')} — {source.get('url')}{date}")
            for question in data.get("unconfirmed", []):
                print(f"Не подтверждено: {question}")
            for warning in data.get("warnings", []):
                print(f"Примечание исследования: {warning}")
        else:
            continue
        for limit in observation.get("limitations", []):
            print(f"Ограничение {action['tool']}: {limit}")
    for item in result.limitations:
        print(f"Ограничение: {item}")
    print(f"Журнал: {log_path}")


def main():
    log = None
    old_handler = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if not config.DATA_FILE.is_file():
            raise ValueError(f"CSV не найден: {config.DATA_FILE}")
        question = input("Цель анализа> ").strip()
        if not question:
            raise ValueError("Цель анализа не может быть пустой.")
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        log = EventLog(config.RUNS_DIR / run_id / "events.jsonl")
        save_run_metadata(log.path.parent, question, config.DATA_FILE)
        model = create_chat_model()
        coordinator = Coordinator(model, log, DataAnalyst(model, log), WebResearcher(model, log))
        result = coordinator.run(Task(executor="coordinator", description=question,
                                      expected_result="Аналитический отчет", inputs={"csv_path": str(config.DATA_FILE), "chart_requirement": chart_requirement(question)}))
        report_path, report_limits = save_report(result, question, log.path.parent)
        structural_errors = [x for x in report_limits if x.startswith(("Не удалось встроить", "Исключен факт", "Результат анализа отсутствует.", "Результат веб-исследования отсутствует.", "Менее двух встроенных", "Количество графиков", "Неоднозначное количество", "Запрошенное количество", "В отчете менее трех"))]
        if structural_errors and result.status == "ok":
            result.status = "partial"
            result.limitations.extend(x for x in structural_errors if x not in result.limitations)
            report_path, _ = save_report(result, question, log.path.parent)
        (log.path.parent / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print_result(result, log.path)
        print(f"Отчет: {report_path}")
        return 0 if result.status == "ok" else 1
    except (ValueError, OSError, EOFError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if log is not None and log.path.exists():
            try:
                print(f"\nЧастичный отчет: {recover_run(log.path.parent)}", file=sys.stderr)
            except (OSError, ValueError, KeyError) as error:
                print(f"Не удалось восстановить отчет: {type(error).__name__}", file=sys.stderr)
        print("Остановлено.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, old_handler)


if __name__ == "__main__":
    raise SystemExit(main())
