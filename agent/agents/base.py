import json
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
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": event, **fields}, ensure_ascii=False, default=str) + "\n")


class BaseAgent:
    name = "base"
    prompt_file = ""
    required_tools = frozenset()

    def __init__(self, model, log, *, max_steps=None, max_tool_calls=None):
        self.log = log
        self.max_steps = config.AGENT_MAX_STEPS if max_steps is None else max_steps
        self.max_tool_calls = config.AGENT_MAX_TOOL_CALLS if max_tool_calls is None else max_tool_calls
        if self.max_steps < 1 or self.max_tool_calls < 1:
            raise ValueError("Лимиты должны быть положительными.")
        self.prompt = (config.PROMPTS_DIR / self.prompt_file).read_text(encoding="utf-8")
        self.chain = build_chain(model, self.prompt) if model is not None else None
        self.tools = {}

    def run(self, task: Task, parent_id: str | None = None) -> Result:
        session_id = str(uuid4())
        self.log.emit("session_start", session_id=session_id, parent_id=parent_id, agent=self.name, task=task.model_dump())
        history = []
        calls = 0
        successful_tools = set()
        reason = "step_limit"
        status = "partial"
        data = None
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
                reason = "finish"
                data = action.result
                missing = self.required_tools - successful_tools
                if missing:
                    limitations.append("Нет успешных результатов: " + ", ".join(sorted(missing)))
                status = "partial" if limitations else "ok"
                self.log.emit("finish_action", session_id=session_id, result=data)
                break
            try:
                if action.tool not in self.tools:
                    raise ValueError("Инструмент недоступен.")
                schema, function = self.tools[action.tool]
                args = schema.model_validate(action.arguments)
                calls += 1
                observation = function(args, session_id)
                if isinstance(observation, Result):
                    observation = observation.model_dump(mode="json")
                if isinstance(observation, dict) and observation.get("status") != "ok":
                    limitations.append(f"{action.tool}: {observation.get('status', 'error')}")
                else:
                    successful_tools.add(action.tool)
            except Exception as exc:
                observation = {"status": "error", "error": type(exc).__name__}
                limitations.append(f"{action.tool}: {type(exc).__name__}")
            step = {"action": action.model_dump(), "observation": observation}
            history.append(step)
            self.log.emit("tool_call", session_id=session_id, **step)
            if calls >= self.max_tool_calls:
                reason = "tool_limit"
                break
        if reason in {"step_limit", "tool_limit"}:
            limitations.append("Достигнут лимит шагов или вызовов инструментов.")
        result = Result(status=status, data=data if data is not None else history,
                        limitations=limitations, stop_reason=reason, session_id=session_id)
        self.log.emit("session_end", session_id=session_id, parent_id=parent_id, result=result.model_dump(mode="json"))
        return result
