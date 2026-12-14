import json

import pytest
from pydantic import BaseModel

import config
from agent.agents.base import BaseAgent, EventLog
from agent.agents.coordinator import Coordinator
from agent.agents.data_analyst import DataAnalyst
from agent.agents.web_researcher import WebResearcher
from agent.models import Task


class FakeChain:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        return json.dumps(next(self.actions))


def task(executor="coordinator"):
    return Task(executor=executor, description="Проведи EDA", expected_result="Результат", inputs={"csv_path": "data.csv"})


def setup_coordinator(tmp_path, actions, **kwargs):
    log = EventLog(tmp_path / "events.jsonl")
    analyst = DataAnalyst(None, log)
    researcher = WebResearcher(None, log)
    coordinator = Coordinator(None, log, analyst, researcher, **kwargs)
    coordinator.chain = FakeChain(actions)
    return coordinator, log


def test_delegation_context_and_limitations(tmp_path):
    action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, log = setup_coordinator(tmp_path, [action, {"action": "finish", "result": "Анализ пока недоступен"}])
    result = coordinator.run(task())
    assert result.status == "partial"
    events = [json.loads(line) for line in log.path.read_text().splitlines()]
    starts = [event for event in events if event["event"] == "session_start"]
    assert len(starts) == 2
    assert starts[1]["parent_id"] == starts[0]["session_id"]
    assert starts[1]["session_id"] != starts[0]["session_id"]
    assert "planner_error" in coordinator.chain.inputs[1]["history"]
    coordinator.chain = FakeChain([{"action": "finish", "result": "готово"}])
    coordinator.run(task())
    assert coordinator.chain.inputs[0]["history"] == "[]"


def test_unknown_tool_and_step_limit(tmp_path):
    coordinator, _ = setup_coordinator(tmp_path, [{"action": "tool", "tool": "unknown"}], max_steps=1)
    result = coordinator.run(task())
    assert result.stop_reason == "step_limit"
    assert result.data[0]["observation"]["status"] == "error"


def test_invalid_arguments_and_tool_limit(tmp_path):
    invalid = {"action": "tool", "tool": "data_analyst", "arguments": {"executor": "data_analyst"}}
    valid = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, _ = setup_coordinator(tmp_path, [invalid, valid], max_tool_calls=1)
    result = coordinator.run(task())
    assert result.stop_reason == "tool_limit"
    assert result.data[0]["observation"]["status"] == "error"
    assert result.data[1]["observation"]["status"] == "error"


def test_mismatched_executor_is_rejected(tmp_path):
    action = {"action": "tool", "tool": "data_analyst", "arguments": task("web_researcher").model_dump()}
    coordinator, _ = setup_coordinator(tmp_path, [action], max_steps=1)
    assert coordinator.run(task()).data[0]["observation"]["status"] == "error"


def test_missing_prompt_and_invalid_limits(tmp_path, monkeypatch):
    log = EventLog(tmp_path / "events.jsonl")
    with pytest.raises(ValueError):
        DataAnalyst(None, log, max_steps=0)
    monkeypatch.setattr(config, "PROMPTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        DataAnalyst(None, log)


def test_planner_error_logged(tmp_path):
    coordinator, log = setup_coordinator(tmp_path, [])
    result = coordinator.run(task())
    assert result.status == "error"
    assert result.stop_reason == "planner_error"
    assert json.loads(log.path.read_text().splitlines()[-1])["result"]["status"] == "error"


def test_early_finish_cannot_claim_complete_report(tmp_path):
    coordinator, _ = setup_coordinator(tmp_path, [{"action": "finish", "result": "готово"}])
    result = coordinator.run(task())
    assert result.status == "partial"
    assert "data_analyst" in result.limitations[0]


def test_retry_success_clears_failure_and_preserves_history(tmp_path):
    from agent.models import Result

    action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, log = setup_coordinator(tmp_path, [action, action, {"action": "finish", "result": "готово"}])
    coordinator.required_tools = frozenset({"data_analyst"})
    outcomes = iter([Result(status="error", stop_reason="error", session_id="1"),
                     Result(status="ok", data={"calculations": [{"id": "c1", "value": 3}]}, stop_reason="finish", session_id="2")])
    coordinator.children["data_analyst"].run = lambda *args, **kwargs: next(outcomes)
    result = coordinator.run(task())
    assert result.status == "ok"
    assert len(result.observations) == 2
    assert "c1" in coordinator.chain.inputs[-1]["history"]
    assert '"status": "error"' in log.path.read_text()


def test_attempt_limit_and_preserve_observations_on_planner_failure(tmp_path):
    action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, _ = setup_coordinator(tmp_path, [action, action], max_attempts=1)
    result = coordinator.run(task())
    assert result.stop_reason == "planner_error"
    assert len(result.observations) == 2
    assert result.observations[1]["observation"]["error"] == "RuntimeError"


def test_log_redacts_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "secret-1234")
    log = EventLog(tmp_path / "events.jsonl")
    log.emit("test", data="value secret-1234")
    assert "secret-1234" not in log.path.read_text()


def test_print_result_preserves_partial_charts(capsys):
    from main import print_result
    from agent.models import Result
    result = Result(status="error", stop_reason="planner_error", session_id="root", observations=[{
        "action": {"tool": "data_analyst"}, "observation": {"status": "partial", "data": {
            "calculations": [], "charts": [{"title": "График", "path": "charts/a.png"}]}, "limitations": []}}])
    print_result(result, "events.jsonl")
    output = capsys.readouterr().out
    assert "charts/a.png" in output
    assert "do not dump" not in output


def test_coordinator_context_omits_child_history_but_keeps_log(tmp_path):
    from agent.models import Result
    action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, log = setup_coordinator(tmp_path, [action, {"action": "finish", "result": "готово"}])
    coordinator.children["data_analyst"].run = lambda *a, **k: Result(status="ok", data={"calculation": 42}, stop_reason="finish", session_id="child", observations=[{"large": "HISTORY_SENTINEL"}])
    coordinator.run(task())
    assert "HISTORY_SENTINEL" not in coordinator.chain.inputs[1]["history"]
    assert "42" in coordinator.chain.inputs[1]["history"]
    assert "HISTORY_SENTINEL" in log.path.read_text()


def test_finish_after_tool_limit(tmp_path):
    from agent.models import Result
    action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    coordinator, _ = setup_coordinator(tmp_path, [action, {"action": "finish", "result": "итог"}], max_tool_calls=1)
    coordinator.required_tools = frozenset({"data_analyst"})
    coordinator.children["data_analyst"].run = lambda *a, **k: Result(status="ok", stop_reason="finish", session_id="child")
    result = coordinator.run(task())
    assert result.stop_reason == "finish"
    assert result.data == "Результаты анализа и исследования приведены ниже."
    assert "tool_limit" in coordinator.chain.inputs[1]["history"]


def test_automatically_pass_analysis_without_copying_into_action(tmp_path):
    from agent.models import Result
    analyst_action = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    research_task = task("web_researcher").model_copy(update={"inputs": {}})
    research_action = {"action": "tool", "tool": "web_researcher", "arguments": research_task.model_dump()}
    coordinator, log = setup_coordinator(tmp_path, [analyst_action, research_action, {"action": "finish", "result": "готово"}])
    data = {"description": "EDA", "calculations": [{"id": "c1", "description": "correlations", "value": {"r": 0.8}}, {"id": "c2", "description": "overview", "value": {"rows": 42, "metadata": {"long": "HUGE_METADATA"}}}], "conclusions": [], "questions": []}
    coordinator.children["data_analyst"].run = lambda *a, **k: Result(status="ok", data=data, stop_reason="finish", session_id="analyst")
    seen = []
    def research(t, **kwargs):
        seen.append(t)
        return Result(status="ok", data={}, stop_reason="finish", session_id="researcher")
    coordinator.children["web_researcher"].run = research
    result = coordinator.run(task())
    assert result.status == "ok"
    assert seen[0].inputs["analysis"]["calculations"][0]["value"]["r"] == 0.8
    assert "HUGE_METADATA" not in coordinator.chain.inputs[1]["history"]
    assert "HUGE_METADATA" not in str(seen[0].inputs)
    assert "HUGE_METADATA" in log.path.read_text()


def test_parse_action_allows_plain_suffix_and_fenced_json():
    from agent.agents.base import parse_action
    assert parse_action('{"action":"finish","result":"готово"}\nЗавершено.').result == "готово"
    assert parse_action('```json\n{"action":"finish","result":"готово"}\n```').action == "finish"
    with pytest.raises(ValueError):
        parse_action('{"action":"finish"} {"action":"tool","tool":"x"}')
    with pytest.raises(ValueError):
        parse_action('{"action":"finish"} [1,2]')


def test_partial_subagent_does_not_make_coordinator_complete(tmp_path):
    from agent.models import Result
    analyst = {"action": "tool", "tool": "data_analyst", "arguments": task("data_analyst").model_dump()}
    researcher = {"action": "tool", "tool": "web_researcher", "arguments": task("web_researcher").model_dump()}
    coordinator, _ = setup_coordinator(tmp_path, [analyst, researcher, {"action": "finish", "result": "готово"}])
    coordinator.children["data_analyst"].run = lambda *a, **k: Result(status="ok", stop_reason="finish", session_id="a")
    coordinator.children["web_researcher"].run = lambda *a, **k: Result(status="partial", stop_reason="finish", session_id="w", limitations=["Нет источников"])
    result = coordinator.run(task())
    assert result.status == "partial"
    assert "web_researcher: partial" in result.limitations


def test_print_research_facts_and_citations_without_coordinator_rewrite(capsys):
    from main import print_result
    from agent.models import Result
    result = Result(status="ok", stop_reason="finish", session_id="root", data="готово", observations=[{
        "action": {"tool": "web_researcher"}, "observation": {"status": "ok", "data": {
            "facts": [{"description": "16 реакторов", "source_ids": ["source-1"], "relation": "гипотеза"}],
            "sources": [{"id": "source-1", "title": "Источник", "url": "https://example.org", "published": None}],
            "warnings": ["Текст страницы сокращен."], "unconfirmed": []}, "limitations": []}}])
    print_result(result, "events.jsonl")
    output = capsys.readouterr().out
    assert "16 реакторов" in output
    assert "https://example.org" in output
    assert "Текст страницы сокращен." in output
    assert "требуют проверки" in output


def test_calculations_print_compactly(capsys):
    from main import print_calculation
    print_calculation({"id": "c1", "description": "correlations", "value": [{"x": "coal", "y": "gas", "count": 42, "pearson": 0.802489, "reason": None}]})
    output = capsys.readouterr().out
    assert "coal / gas: r=0.802; n=42" in output
    assert '"pearson"' not in output
