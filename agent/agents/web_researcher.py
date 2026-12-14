from uuid import uuid4

from agent.agents.base import BaseAgent
from agent.models import Result, Task


class WebResearcher(BaseAgent):
    name = "web_researcher"
    prompt_file = "web_researcher.md"

    def run(self, task: Task, parent_id: str | None = None) -> Result:
        session_id = str(uuid4())
        self.log.emit("session_start", session_id=session_id, parent_id=parent_id, agent=self.name, task=task.model_dump())
        result = Result(status="not_implemented", data=None, limitations=["Инструменты интернет-исследования еще не реализованы."], stop_reason="not_implemented", session_id=session_id)
        self.log.emit("session_end", session_id=session_id, parent_id=parent_id, result=result.model_dump())
        return result
