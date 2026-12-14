from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    executor: str = Field(min_length=1)
    description: str = Field(min_length=1)
    expected_result: str = Field(min_length=1)
    inputs: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["tool", "finish"]
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str | None = None

    @model_validator(mode="after")
    def validate_action(self):
        if self.action == "tool" and not self.tool:
            raise ValueError("Укажите инструмент.")
        if self.action == "finish" and (self.tool or self.arguments):
            raise ValueError("При завершении инструмент и аргументы недопустимы.")
        return self


class Result(BaseModel):
    status: Literal["ok", "partial", "error", "not_implemented"]
    data: Any = None
    limitations: list[str] = Field(default_factory=list)
    stop_reason: str
    session_id: str
    observations: list[dict[str, Any]] = Field(default_factory=list)


class Calculation(BaseModel):
    id: str
    description: str
    value: Any
    group: str | None = None
    period: str | None = None


class Chart(BaseModel):
    path: str
    title: str
    description: str
    type: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class AnalysisData(BaseModel):
    description: str = ""
    calculations: list[Calculation] = Field(default_factory=list)
    charts: list[Chart] = Field(default_factory=list)
    conclusions: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)


class Source(BaseModel):
    id: str
    title: str
    url: str
    published: str | None = None


class ResearchFact(BaseModel):
    description: str
    source_ids: list[str] = Field(default_factory=list)
    relation: str = ""


class ResearchData(BaseModel):
    warnings: list[str] = Field(default_factory=list)
    facts: list[ResearchFact] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    unconfirmed: list[str] = Field(default_factory=list)
