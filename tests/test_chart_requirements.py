import pytest
from PIL import Image
from agent.chart_requirements import chart_requirement
from agent.models import Result, Task
from agent.reporting import build_report
from agent.agents.data_analyst import DataAnalyst
from agent.agents.base import EventLog

@pytest.mark.parametrize('question,minimum,maximum', [
    ('Проведи EDA', 2, 20), ('Построй два разных графика', 2, 2),
    ('Построй от 8 до 10 содержательных графиков', 8, 10),
    ('Построй 8–10 графиков', 8, 10), ('Не менее пяти графиков', 5, 20),
])
def test_parse_chart_requirements(question, minimum, maximum):
    requirement = chart_requirement(question)
    assert (requirement['minimum'], requirement['maximum'], requirement['error']) == (minimum, maximum, None)


def test_invalid_chart_requirement():
    assert chart_requirement('Построй 30 графиков')['error']
    assert chart_requirement('Построй 10–8 графиков')['error']


def test_report_counts_only_unique_embedded_images(tmp_path):
    charts = []
    for i in range(8):
        path = tmp_path / f'{i}.png'
        Image.new('RGB', (2, 2)).save(path)
        charts.append({'path': str(path), 'type': 'line' if i < 4 else 'bar', 'title': str(i), 'description': 'описание'})
    analysis = {'charts': charts[:7] + [charts[0]], 'calculations': []}
    result = Result(status='ok', stop_reason='finish', session_id='root', observations=[{'action': {'tool': 'data_analyst'}, 'observation': {'status': 'ok', 'data': analysis}}])
    document, limits = build_report(result, 'Построй 8–10 графиков', tmp_path)
    assert 'получено 7, запрошено 8–10' in str(limits)
    assert 'Статус отчета: partial' in document
    analysis['charts'] = charts
    _, limits = build_report(result, 'Построй 8–10 графиков', tmp_path)
    assert not any('Количество графиков' in s for s in limits)


def test_overview_stage_does_not_require_charts(tmp_path):
    analyst = DataAnalyst(None, EventLog(tmp_path / 'events.jsonl'))
    result = Result(status='ok', stop_reason='finish', session_id='child', observations=[{'action': {'tool': 'overview'}, 'observation': {'status': 'ok', 'data': {'rows': 2}}}])
    task = Task(executor='data_analyst', description='Обзор', expected_result='Обзор', inputs={'mode': 'overview'})
    result = analyst.finalize(result, task)
    assert result.status == 'ok' and not result.limitations


def test_bidirectional_context_and_shared_chart_budget(tmp_path):
    from agent.agents.coordinator import Coordinator
    class Child:
        def __init__(self, data): self.data, self.calls = data, []
        def run(self, task, parent_id):
            self.calls.append(task)
            return Result(status='ok', data=self.data, stop_reason='finish', session_id=str(len(self.calls)))
    analyst = Child({'calculations': [{'id': 'calc-1', 'description': 'overview', 'value': {'rows': 2}}], 'charts': [{'path': '/one.png'}]})
    researcher = Child({'facts': [], 'sources': [{'url': 'https://example.org'}]})
    coordinator = Coordinator(None, EventLog(tmp_path / 'events.jsonl'), analyst, researcher)
    parent = Task(executor='coordinator', description='test', expected_result='report', inputs={'csv_path': 'data.csv', 'chart_requirement': {'minimum': 2, 'maximum': 3}})
    tools = coordinator.session_tools(parent, 'root')
    overview = Task(executor='data_analyst', description='overview', expected_result='overview', inputs={'mode': 'overview'})
    research = Task(executor='web_researcher', description='research', expected_result='sources')
    full = Task(executor='data_analyst', description='full', expected_result='charts')
    tools['data_analyst'][1](overview, 'root')
    tools['web_researcher'][1](research, 'root')
    tools['data_analyst'][1](full, 'root')
    assert researcher.calls[0].inputs['analysis']['calculations'][0]['value']['rows'] == 2
    assert analyst.calls[1].inputs['research'][0]['sources'][0]['url'] == 'https://example.org'
    assert analyst.calls[1].inputs['chart_budget'] == 2


def test_multiple_sessions_keep_source_ids_and_calculation_names_separate(tmp_path):
    one = {'calculations': [{'id': 'calc-1', 'description': 'overview', 'value': {'rows': 1}}], 'charts': []}
    two = {'calculations': [{'id': 'calc-1', 'description': 'statistics', 'value': {'mean': 2}}], 'charts': []}
    def research(url):
        return {'facts': [{'description': url, 'source_ids': ['source-1']}], 'sources': [{'id': 'source-1', 'url': url, 'title': url}]}
    observations = []
    for agent, data, sid in [('data_analyst', one, 'a'), ('data_analyst', two, 'b'), ('web_researcher', research('https://one.example'), 'c'), ('web_researcher', research('https://two.example'), 'd')]:
        observations.append({'action': {'tool': agent}, 'observation': {'status': 'ok', 'data': data, 'session_id': sid}})
    report, _ = build_report(Result(status='ok', stop_reason='finish', session_id='root', observations=observations), 'Цель', tmp_path)
    assert 'a:calc-1' in report and 'b:calc-1' in report
    assert 'https://one.example' in report and 'https://two.example' in report
