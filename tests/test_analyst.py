import json
from pathlib import Path

import pytest
from matplotlib import image

import config
from agent.agents.base import EventLog
from agent.agents.data_analyst import DataAnalyst
from agent.models import Task
from agent.tools.plots import plot


class FakeChain:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        return json.dumps(next(self.actions))


def action(tool, **arguments):
    return {"action": "tool", "tool": tool, "arguments": arguments}


def plot_args(kind, x="year", y="renewables_share_elec"):
    return dict(kind=kind, x=x, y=y, title="Динамика", x_label="Год", y_label="Доля, %", description="Показатель в выбранных странах")


@pytest.mark.parametrize("kind", ["line", "bar", "hist", "scatter"])
def test_plot_types(tmp_path, kind):
    if not config.DATA_FILE.exists():
        pytest.skip("Нет локального CSV")
    args = plot_args(kind, x="renewables_share_elec" if kind == "hist" else "year", y=None if kind == "hist" else "renewables_share_elec")
    result = plot(config.DATA_FILE, tmp_path, **args, countries=["DEU"], start_year=2020, end_year=2023)
    assert result["status"] == "ok"
    assert result["data"]["rows"] == 4
    assert result["data"]["parameters"]["x_label"] == "Год"
    assert image.imread(result["data"]["path"]).size > 0


def test_plot_empty_or_invalid(tmp_path):
    assert plot(config.DATA_FILE, tmp_path, **plot_args("line"), countries=["ZZZ"])["status"] == "error"
    assert plot(config.DATA_FILE, tmp_path, **plot_args("line", x="missing"))["status"] == "error"


def test_analyst_collects_calculations_and_charts(tmp_path):
    if not config.DATA_FILE.exists():
        pytest.skip("Нет локального CSV")
    log = EventLog(tmp_path / "events.jsonl")
    analyst = DataAnalyst(None, log)
    analyst.chain = FakeChain([action("overview"), action("statistics", columns=["renewables_share_elec"]),
        action("plot", **plot_args("line")), action("plot", **plot_args("bar")),
        {"action": "finish", "result": "Показатели изменялись во времени."}])
    result = analyst.run(Task(executor="data_analyst", description="EDA", expected_result="Анализ", inputs={"csv_path": str(config.DATA_FILE)}))
    assert result.status == "ok", result.limitations
    assert len(result.data["calculations"]) == 2
    assert {c["type"] for c in result.data["charts"]} == {"line", "bar"}
    assert all(Path(c["path"]).parent == tmp_path / "charts" for c in result.data["charts"])
    assert "statistics" in analyst.chain.inputs[-1]["history"]


def test_analyst_partial_when_plots_missing(tmp_path):
    log = EventLog(tmp_path / "events.jsonl")
    analyst = DataAnalyst(None, log)
    analyst.chain = FakeChain([{"action": "finish", "result": "Нет данных"}])
    result = analyst.run(Task(executor="data_analyst", description="EDA", expected_result="Анализ", inputs={"csv_path": str(config.DATA_FILE)}))
    assert result.status == "partial"
    assert any("два графика" in x for x in result.limitations)


def test_invalid_grouping_then_recovery(tmp_path):
    log = EventLog(tmp_path / "events.jsonl")
    analyst = DataAnalyst(None, log)
    analyst.chain = FakeChain([action("grouped_statistics", columns=["electricity_generation"], group_by="iso_code"),
                              action("grouped_statistics", columns=["electricity_generation"], group_by=["iso_code"]),
                              {"action": "finish", "result": "готово"}])
    result = analyst.run(Task(executor="data_analyst", description="EDA", expected_result="Анализ", inputs={"csv_path": str(config.DATA_FILE)}))
    first = result.observations[0]["observation"]
    assert first["details"][0]["field"] == "group_by"
    assert first["details"][0]["type"] == "list_type"
    assert result.observations[1]["observation"]["status"] == "ok"
    assert not any("grouped_statistics: ValidationError" in x for x in result.limitations)
    assert "group_by" in analyst.chain.inputs[1]["history"]


def test_repeated_bad_arguments_stop(tmp_path):
    analyst = DataAnalyst(None, EventLog(tmp_path / "events.jsonl"))
    bad = action("grouped_statistics", columns=["year"], group_by="iso_code")
    analyst.chain = FakeChain([bad, bad, bad])
    result = analyst.run(Task(executor="data_analyst", description="EDA", expected_result="Анализ", inputs={"csv_path": str(config.DATA_FILE)}))
    assert result.stop_reason == "repeated_invalid_action"
    assert len(result.observations) == 2


def test_model_response_recovery_and_exhaustion(tmp_path):
    class RawChain:
        def __init__(self, values): self.values = iter(values)
        def invoke(self, inputs): return next(self.values)
    analyst = DataAnalyst(None, EventLog(tmp_path / "events.jsonl"))
    task = Task(executor="data_analyst", description="EDA", expected_result="Анализ", inputs={"csv_path": str(config.DATA_FILE)})
    analyst.chain = RawChain(['not json', '{"action":"finish","result":"готово"}'])
    result = analyst.run(task)
    assert result.stop_reason == "finish"
    assert result.observations[0]["observation"]["error"] == "invalid_model_response"
    analyst.chain = RawChain(['not json', '{"action":"invalid"}'])
    assert analyst.run(task).stop_reason == "planner_error"
