from agent.agents.base import BaseAgent
from agent.models import Task


class Coordinator(BaseAgent):
    name = "coordinator"
    prompt_file = "coordinator.md"
    required_tools = frozenset({"data_analyst", "web_researcher"})

    def __init__(self, model, log, analyst, researcher, **kwargs):
        super().__init__(model, log, **kwargs)
        self.children = {"data_analyst": analyst, "web_researcher": researcher}
        self.tools = {name: (Task, self._delegate) for name in self.children}

    def _delegate(self, task: Task, session_id: str):
        return self.children[task.executor].run(task, parent_id=session_id)

    def run(self, task: Task, parent_id: str | None = None):
        # Каждое имя инструмента связано только с соответствующим исполнителем.
        for name in self.children:
            self.tools[name] = (Task, lambda args, sid, expected=name: self._checked_delegate(expected, args, sid))
        return super().run(task, parent_id)

    def _checked_delegate(self, expected, task, session_id):
        if task.executor != expected:
            raise ValueError("Имя исполнителя не совпадает с инструментом.")
        return self._delegate(task, session_id)
