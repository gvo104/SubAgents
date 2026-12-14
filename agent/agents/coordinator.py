from agent.agents.base import BaseAgent
from agent.models import Task


def analysis_context(data):
    if not isinstance(data, dict) or "calculations" not in data:
        return data
    calculations = []
    for calc in data.get("calculations", []):
        item = dict(calc)
        if item.get("description") == "overview" and isinstance(item.get("value"), dict):
            value = item["value"]
            item["value"] = {key: value[key] for key in ("rows", "countries", "years") if key in value}
        calculations.append(item)
    return {"description": data.get("description", ""), "calculations": calculations,
            "conclusions": data.get("conclusions", []), "questions": data.get("questions", [])}


class Coordinator(BaseAgent):
    name = "coordinator"
    prompt_file = "coordinator.md"
    required_tools = frozenset({"data_analyst", "web_researcher"})

    def __init__(self, model, log, analyst, researcher, **kwargs):
        super().__init__(model, log, **kwargs)
        self.children = {"data_analyst": analyst, "web_researcher": researcher}

    def model_history(self, history):
        compact = []
        for step in history:
            observation = step.get("observation")
            if isinstance(observation, dict) and "session_id" in observation:
                observation = {key: value for key, value in observation.items() if key != "observations"}
                if (step.get("action") or {}).get("tool") == "data_analyst":
                    observation = {**observation, "data": analysis_context(observation.get("data"))}
            compact.append({**step, "observation": observation})
        return compact

    def finalize(self, result, task):
        # Фактические утверждения выводятся из результатов субагентов без пересказа координатором.
        if isinstance(result.data, str):
            result.data = "Результаты анализа и исследования приведены ниже."
        return result

    def session_tools(self, task, session_id):
        state = {"analysis": None}
        return {name: (Task, self._tool_for(name, task, state)) for name in self.children}

    def _tool_for(self, name, parent_task, state):
        def delegate(task, session_id):
            if task.executor != name:
                raise ValueError("Имя исполнителя не совпадает с инструментом.")
            if name == "data_analyst":
                task = task.model_copy(update={"inputs": {**task.inputs, "csv_path": parent_task.inputs.get("csv_path")}})
            elif state["analysis"] is not None:
                task = task.model_copy(update={"inputs": {**task.inputs, "analysis": state["analysis"]}})
            result = self.children[name].run(task, parent_id=session_id)
            if name == "data_analyst" and result.status in {"ok", "partial"}:
                state["analysis"] = analysis_context(result.data)
            return result
        return delegate
