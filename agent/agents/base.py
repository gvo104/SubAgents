import json
import os
from pathlib import Path
from uuid import uuid4

import config
from agent.llm import build_chain
from agent.models import Action, Result, Task


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event, **fields):
        line = json.dumps({"event": event, **fields}, ensure_ascii=False, default=str)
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
        if min(self.max_steps, self.max_tool_calls, self.max_attempts) < 1:
            raise ValueError("Лимиты должны быть положительными.")
        self.prompt = (config.PROMPTS_DIR / self.prompt_file).read_text(encoding="utf-8")
        self.chain = build_chain(model, self.prompt) if model is not None else None
        self.tools = {}

    def session_tools(self, task, session_id):
        return self.tools

    def finalize(self, result, task):
        return result

    def run(self, task: Task, parent_id: str | None = None) -> Result:
        session_id = str(uuid4())
        self.log.emit("session_start", session_id=session_id, parent_id=parent_id, agent=self.name, task=task.model_dump())
        tools = self.session_tools(task, session_id)
        history, attempts, failures, successful_tools = [], {}, {}, set()
        calls = 0
        reason, status, data = "step_limit", "partial", None
        limitations = []
        for _ in range(self.max_steps):
            try:
                raw = self.chain.invoke({"task": task.model_dump_json(), "history": json.dumps(history, ensure_ascii=False)})
                payload = raw.strip()
                if payload.startswith("```") and payload.endswith("```"):
                    payload = payload.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                action = Action.model_validate_json(payload)
            except Exception as exc:
                reason, status = "planner_error", "error"
                limitations.append(f"Ошибка планирования: {type(exc).__name__}")
                break
            if action.action == "finish":
                reason, data = "finish", action.result
                self.log.emit("finish_action", session_id=session_id, result=data)
                break
            name = action.tool
            try:
                if name not in tools:
                    raise ValueError("Инструмент недоступен.")
                schema, function = tools[name]
                args = schema.model_validate(action.arguments)
                if attempts.get(name, 0) >= self.max_attempts:
                    raise RuntimeError("Исчерпан лимит попыток инструмента.")
                attempts[name] = attempts.get(name, 0) + 1
                calls += 1
                observation = function(args, session_id)
                if isinstance(observation, Result):
                    observation = observation.model_dump(mode="json")
                if isinstance(observation, dict) and observation.get("status") not in {"ok", "partial"}:
                    failures[name] = f"{name}: {observation.get('status', 'error')}"
                else:
                    successful_tools.add(name)
                    failures.pop(name, None)
            except Exception as exc:
                observation = {"status": "error", "error": type(exc).__name__}
                failures[name] = f"{name}: {type(exc).__name__}"
            step = {"action": action.model_dump(), "observation": observation}
            history.append(step)
            self.log.emit("tool_call", session_id=session_id, **step)
            if calls >= self.max_tool_calls:
                reason = "tool_limit"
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
