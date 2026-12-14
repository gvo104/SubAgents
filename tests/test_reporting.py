import json
from pathlib import Path

from agent.models import Result
from agent.reporting import save_report
from agent.run_metadata import save_run_metadata


def test_report_embeds_graph_and_cites_valid_sources(tmp_path):
    chart = tmp_path / 'chart.png'
    chart.write_bytes(b'\x89PNG\r\n\x1a\nexample')
    analysis = {'calculations': [{'id': 'c1', 'description': 'overview', 'value': {'rows': 42, 'years': {'min': 2010, 'max': 2023}, 'metadata': {'source': 'https://example.org/data', 'downloaded_at': '2026-12-14', 'columns': [{'column': 'energy', 'unit': 'TWh'}]}}}], 'charts': [{'path': str(chart), 'title': 'Тренд', 'description': 'Динамика'}]}
    research = {'facts': [{'description': 'Факт', 'source_ids': ['s1'], 'relation': 'гипотеза'}, {'description': 'НЕВЕРНЫЙ', 'source_ids': ['bad']}], 'sources': [{'id': 's1', 'title': 'Источник', 'url': 'https://example.org/source', 'published': '2023'}], 'unconfirmed': [], 'warnings': []}
    steps = [{'action': {'tool': name}, 'observation': {'status': 'ok', 'data': data, 'limitations': []}} for name, data in [('data_analyst', analysis), ('web_researcher', research)]]
    result = Result(status='partial', stop_reason='finish', session_id='root', observations=steps)
    path, limits = save_report(result, '<script>опасность</script>', tmp_path)
    text = path.read_text()
    assert 'data:image/png;base64,' in text and 'https://example.org/source' in text
    assert 'НЕВЕРНЫЙ</p>' not in text and any('Исключен факт' in s for s in limits)
    assert '<script>опасность</script>' not in text and '2026-12-14' in text and 'TWh' in text


def test_partial_report_and_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv('router_ai_token', 'private-test-token')
    csv = tmp_path / 'data.csv'
    csv.write_text('a\n1\n')
    manifest_path = save_run_metadata(tmp_path, 'Цель', csv)
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['input']['sha256']) == 64
    assert 'private-test-token' not in manifest_path.read_text()
    report, limitations = save_report(Result(status='error', stop_reason='planner_error', session_id='x'), 'Цель', tmp_path)
    assert report.exists()
    assert 'Результат анализа отсутствует.' in limitations
    assert 'Результат веб-исследования отсутствует.' in limitations


def test_recover_interrupted_agent(tmp_path):
    from agent.recovery import recover_run
    events = [
        {'event': 'session_start', 'session_id': 'root', 'parent_id': None, 'agent': 'coordinator', 'task': {'description': 'Цель'}},
        {'event': 'tool_call', 'session_id': 'root', 'action': {'tool': 'data_analyst'}, 'observation': {'status': 'ok', 'data': {'calculations': [], 'charts': []}}},
        {'event': 'session_start', 'session_id': 'child', 'parent_id': 'root', 'agent': 'web_researcher'},
    ]
    (tmp_path / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    report = recover_run(tmp_path)
    assert 'прерван' in report.read_text()
    assert json.loads((tmp_path / 'result.json').read_text())['status'] == 'partial'
