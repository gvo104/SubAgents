from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.agents.base import BaseAgent
from agent.models import AnalysisData, Calculation, Chart
from agent.tools import analysis
from agent.tools.plots import plot


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    countries: list[str] | None = None
    start_year: int | None = None
    end_year: int | None = None


class OverviewArgs(Filters):
    pass


class StatisticsArgs(Filters):
    columns: list[str] = Field(min_length=1)


class GroupArgs(StatisticsArgs):
    group_by: list[str] = Field(min_length=1)


class CompareArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    columns: list[str] = Field(min_length=1)
    group_by: list[str] = Field(min_length=1)
    year_from: int
    year_to: int
    percentage_columns: list[str] = Field(default_factory=list)
    countries: list[str] | None = None


class PlotArgs(Filters):
    kind: Literal["line", "bar", "hist", "scatter"]
    x: str
    y: str | None = None
    group: str | None = None
    title: str
    x_label: str
    y_label: str
    description: str


class DataAnalyst(BaseAgent):
    name = "data_analyst"
    prompt_file = "data_analyst.md"

    def session_tools(self, task, session_id):
        path = task.inputs.get("csv_path")
        charts = self.log.path.parent / "charts"
        functions = {"overview": (OverviewArgs, analysis.overview),
                     "statistics": (StatisticsArgs, analysis.statistics),
                     "grouped_statistics": (GroupArgs, analysis.grouped_statistics),
                     "compare_years": (CompareArgs, analysis.compare_years),
                     "correlations": (StatisticsArgs, analysis.correlations)}
        tools = {name: (schema, lambda args, sid, fn=fn: fn(path, **args.model_dump()))
                 for name, (schema, fn) in functions.items()}
        tools["plot"] = (PlotArgs, lambda args, sid: plot(path, charts, **args.model_dump()))
        return tools

    def finalize(self, result, task):
        calculations, charts, limitations = [], [], list(result.limitations)
        overview_found = False
        for i, step in enumerate(result.observations, 1):
            if not step.get("action"):
                continue
            name = step["action"]["tool"]
            obs = step["observation"]
            if not isinstance(obs, dict):
                continue
            if obs.get("status") not in {"ok", "partial"}:
                continue
            limitations.extend(obs.get("limitations", []))
            if name == "plot":
                data = obs.get("data") or {}
                if data.get("path") and Path(data["path"]).is_file():
                    charts.append(Chart.model_validate(data))
            else:
                overview_found |= name == "overview"
                calculations.append(Calculation(id=f"calc-{i}", description=name,
                                                value=obs.get("data")))
        if not overview_found:
            limitations.append("Отсутствует обзор данных.")
        if not any(c.description != "overview" for c in calculations):
            limitations.append("Отсутствуют аналитические вычисления.")
        if len({c.type for c in charts}) < 2:
            limitations.append("Не построены два графика разных типов.")
        text = result.data if isinstance(result.data, str) else ""
        result.data = AnalysisData(description=task.description, calculations=calculations, charts=charts,
                                   conclusions=[text] if text else []).model_dump(mode="json")
        result.limitations = list(dict.fromkeys(limitations))
        if result.status == "ok" and result.limitations:
            result.status = "partial"
        return result
