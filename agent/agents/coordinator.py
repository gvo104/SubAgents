from agent.agents.base import BaseAgent
from agent.models import Task


class Coordinator(BaseAgent):
    name = "coordinator"
    prompt_file = "coordinator.md"
    required_tools = frozenset({"data_analyst", "web_researcher"})

    def __init__(self, model, log, analyst, researcher, **kwargs):
        super().__init__(model, log, **kwargs)
        self.children = {"data_analyst": analyst, "web_researcher": researcher}
        self.tools = {name: (Task, self._tool_for(name)) for name in self.children}

    def _tool_for(self, name):
        def delegate(task, session_id):
            if task.executor != name:
                raise ValueError("Имя исполнителя не совпадает с инструментом.")
            return self.children[name].run(task, parent_id=session_id)
        return delegate
