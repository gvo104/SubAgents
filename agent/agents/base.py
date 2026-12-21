import json
import os
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter, sleep

from openai import APIConnectionError, APITimeoutError, APIStatusError
from uuid import uuid4

from pydantic import ValidationError

import config
from agent.llm import build_chain
from agent.models import Action, Result, Task


def validation_details(exc):
    return [{"field": ".".join(map(str, e["loc"])) or "response", "type": e["type"], "message": e["msg"]} for e in exc.errors(include_input=False, include_url=False)][:8]


def parse_action(raw):
    payload = raw.strip()
    if payload.startswith("```"):
        _, separator, payload = payload.partition("\n")
        if not separator:
            raise ValueError("Пустой блок ответа модели.")
        payload = payload.lstrip()
    try:
        parsed, end = json.JSONDecoder().raw_decode(payload)
    except json.JSONDecodeError:
        return Action.model_validate_json(payload)
    suffix = payload[end:].strip()
    if suffix.startswith("```"):
        suffix = suffix[3:].strip()
    if any(char in suffix for char in "{}[]"):
        raise ValueError("После действия обнаружены дополнительные структурированные данные.")
    if not isinstance(parsed, dict):
        raise ValueError("Действие должно быть JSON-объектом.")
    return Action.model_validate(parsed)


def model_error_details(exc):
    """Только безопасные диагностические поля, без тела ответа и текста исключения."""
    status = getattr(exc, "status_code", None) if isinstance(exc, APIStatusError) else None
    if not isinstance(status, int) or not 100 <= status <= 599:
        status = None
    retryable = isinstance(exc, (APIConnectionError, APITimeoutError)) or status in {408, 409, 429} or (status is not None and 500 <= status <= 599)
    return {"error_type": type(exc).__name__, "http_status": status, "retryable": retryable}


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event, **fields):
        line = json.dumps({"event": event, "timestamp_utc": datetime.now(timezone.utc).isoformat(), **fields}, ensure_ascii=False, default=str)
        for name, value in os.environ.items():
            if value and len(value) >= 4 and any(marker in name.upper() for marker in ("KEY", "TOKEN", "PASSWORD", "SECRET")):
                line = line.replace(json.dumps(value, ensure_ascii=False)[1:-1], "[REDACTED]")
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


class BaseAgent:
    name = "base"
    prompt_file = ""
    required_tools = frozenset()

    def __init__(self, model, log, *, max_steps=None, max_tool_calls=None, max_attempts=None):
        self.log = log
        limits = config.AGENT_LIMITS[self.name]
        self.max_steps = limits["max_steps"] if max_steps is None else max_steps
        self.max_tool_calls = limits["max_tool_calls"] if max_tool_calls is None else max_tool_calls
        self.max_attempts = limits["max_attempts"] if max_attempts is None else max_attempts
        self.tool_attempts = limits.get("tool_attempts", {}) if max_attempts is None else {}
        if min(self.max_steps, self.max_tool_calls, self.max_attempts) < 1:
            raise ValueError("Лимиты должны быть положительными.")
        self.prompt = (config.PROMPTS_DIR / self.prompt_file).read_text(encoding="utf-8")
        self.chain = build_chain(model, self.prompt) if model is not None else None
        self.tools = {}

    def session_tools(self, task, session_id):
        return self.tools

    def finalize(self, result, task):
        return result

    def model_history(self, history):
        return history

    def run(self, task: Task, parent_id: str | None = None) -> Result:
        session_id = str(uuid4())
        self.log.emit("session_start", session_id=session_id, parent_id=parent_id, agent=self.name, task=task.model_dump())
        tools = self.session_tools(task, session_id)
        history, attempts, failures, successful_tools = [], {}, {}, set()
        calls = 0
        invalid_responses = 0
        invalid_actions = {}
        exhausted_requests = {}
        reason, status, data = "step_limit", "partial", None
        limitations = []
        for step_number in range(self.max_steps + 1):
            if step_number == self.max_steps and calls < self.max_tool_calls:
                break
            context_history = self.model_history(history)
            exhausted = [name for name, count in attempts.items() if count >= self.tool_attempts.get(name, self.max_attempts)]
            if exhausted:
                context_history = [*context_history, {"observation": {"status": "attempt_limit", "message": "Лимит инструментов исчерпан: " + ", ".join(exhausted) + ". Не вызывай их повторно; используй другие доступные инструменты или заверши работу с имеющимися результатами."}}]
            if calls >= self.max_tool_calls:
                context_history = [*context_history, {"observation": {"status": "tool_limit", "message": "Лимит вызовов инструментов исчерпан. Заверши действие finish с имеющимися результатами."}}]
            model_started = perf_counter()
            self.log.emit("model_start", session_id=session_id, step=step_number + 1)
            model_failed = False
            for attempt in range(len(config.LLM_RETRY_DELAYS_SECONDS) + 1):
                try:
                    raw = self.chain.invoke({"task": task.model_dump_json(), "history": json.dumps(context_history, ensure_ascii=False)})
                    break
                except Exception as exc:
                    details = model_error_details(exc)
                    retry = details["retryable"] and attempt < len(config.LLM_RETRY_DELAYS_SECONDS)
                    self.log.emit("model_error", session_id=session_id, **details, attempt=attempt + 1,
                                  will_retry=retry, elapsed_seconds=round(perf_counter() - model_started, 3))
                    if retry:
                        sleep(config.LLM_RETRY_DELAYS_SECONDS[attempt])
                        continue
                    reason, status = ("tool_limit", "partial") if calls >= self.max_tool_calls else ("planner_error", "error")
                    status_text = f"; HTTP {details['http_status']}" if details['http_status'] is not None else ""
                    limitations.append(f"Ошибка вызова модели: {details['error_type']}{status_text}.")
                    model_failed = True
                    break
            if model_failed:
                break
            self.log.emit("model_call", session_id=session_id, elapsed_seconds=round(perf_counter() - model_started, 3))
            try:
                action = parse_action(raw)
            except (ValidationError, ValueError, IndexError, AttributeError) as exc:
                invalid_responses += 1
                details = validation_details(exc) if isinstance(exc, ValidationError) else [{"field": "response", "type": type(exc).__name__, "message": "Некорректный формат ответа."}]
                observation = {"status": "error", "error": "invalid_model_response", "details": details}
                history.append({"action": None, "observation": observation})
                self.log.emit("model_response_error", session_id=session_id, **observation)
                if invalid_responses >= config.MAX_INVALID_MODEL_RESPONSES:
                    reason, status = "planner_error", "error"
                    limitations.append("Не удалось разобрать ответ модели после повторных попыток.")
                    break
                continue
            invalid_responses = 0
            if action.action == "finish":
                reason, data = "finish", action.result
                self.log.emit("finish_action", session_id=session_id, result=data)
                break
            if calls >= self.max_tool_calls:
                reason = "tool_limit"
                break
            name = action.tool
            tool_started = perf_counter()
            self.log.emit("tool_start", session_id=session_id, tool=name)
            try:
                if name not in tools:
                    raise ValueError("Инструмент недоступен.")
                schema, function = tools[name]
                args = schema.model_validate(action.arguments)
                if attempts.get(name, 0) >= self.tool_attempts.get(name, self.max_attempts):
                    raise RuntimeError("Исчерпан лимит попыток инструмента.")
                attempts[name] = attempts.get(name, 0) + 1
                calls += 1
                observation = function(args, session_id)
                if isinstance(observation, Result):
                    observation = observation.model_dump(mode="json")
                if isinstance(observation, dict) and observation.get("status") == "partial" and "session_id" in observation:
                    failures[name] = f"{name}: partial"
                    successful_tools.discard(name)
                elif isinstance(observation, dict) and observation.get("status") not in {"ok", "partial"}:
                    detail = observation.get("limitations", [])
                    failures[name] = f"{name}: {detail[0] if detail else observation.get('status', 'error')}"
                else:
                    successful_tools.add(name)
                    failures.pop(name, None)
            except ValidationError as exc:
                details = validation_details(exc)
                observation = {"status": "error", "error": "ValidationError", "details": details}
                failures[name] = f"{name}: ValidationError"
                signature = json.dumps({"tool": name, "arguments": action.arguments}, sort_keys=True, ensure_ascii=False)
                invalid_actions[signature] = invalid_actions.get(signature, 0) + 1
            except Exception as exc:
                observation = {"status": "error", "error": type(exc).__name__}
                if not (isinstance(exc, RuntimeError) and attempts.get(name, 0) >= self.tool_attempts.get(name, self.max_attempts) and name in failures):
                    failures[name] = f"{name}: {type(exc).__name__}"
            step = {"action": action.model_dump(), "observation": observation}
            history.append(step)
            self.log.emit("tool_call", session_id=session_id, elapsed_seconds=round(perf_counter() - tool_started, 3), **step)
            if isinstance(observation, dict) and observation.get("error") == "RuntimeError" and attempts.get(name, 0) >= self.tool_attempts.get(name, self.max_attempts):
                exhausted_requests[name] = exhausted_requests.get(name, 0) + 1
                if exhausted_requests[name] >= 2:
                    reason = "attempt_limit"
                    limitations.append(f"Исчерпан лимит вызовов инструмента {name}.")
                    break
            if isinstance(observation, dict) and observation.get("error") == "ValidationError" and invalid_actions[signature] >= config.MAX_IDENTICAL_INVALID_ACTIONS:
                reason = "repeated_invalid_action"
                limitations.append("Повторяется один и тот же неверный вызов инструмента.")
                break
        limitations.extend(failures.values())
        missing = self.required_tools - successful_tools
        if missing:
            limitations.append("Нет успешных результатов: " + ", ".join(sorted(missing)))
        if reason in {"step_limit", "tool_limit"}:
            limitations.append("Достигнут лимит шагов или вызовов инструментов.")
        if reason == "finish":
            status = "partial" if limitations else "ok"
        result = Result(status=status, data=data if data is not None else history,
                        observations=history, limitations=limitations, stop_reason=reason, session_id=session_id)
        result = self.finalize(result, task)
        self.log.emit("session_end", session_id=session_id, parent_id=parent_id, result=result.model_dump(mode="json"))
        return result
