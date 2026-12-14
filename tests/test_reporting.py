import json
from pathlib import Path
from PIL import Image

from agent.models import Result
from agent.reporting import save_report
from agent.run_metadata import save_run_metadata


def test_report_embeds_graph_and_cites_valid_sources(tmp_path):
    chart = tmp_path / 'chart.png'
    Image.new('RGB', (2, 2)).save(chart, format='PNG')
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


def test_readable_tables_and_source_threshold(tmp_path):
    from agent.reporting import build_report
    data = {'calculations': [{'id': 'c1', 'description': 'statistics', 'value': {'coal': {'mean': 2.123456, 'count': 4}}}], 'charts': []}
    result = Result(status='ok', stop_reason='finish', session_id='root', observations=[
        {'action': {'tool': 'data_analyst'}, 'observation': {'status': 'ok', 'data': data}},
        {'action': {'tool': 'web_researcher'}, 'observation': {'status': 'ok', 'data': {'facts': [], 'sources': []}}},
    ])
    document, limits = build_report(result, 'Цель', tmp_path)
    assert '2.123' in document and '&quot;mean&quot;' not in document
    assert 'Статус отчета: partial' in document
    assert any('трех' in item for item in limits)


def test_recovery_preserves_unfinished_analyst_results(tmp_path):
    from agent.recovery import recover_run
    events = [
        {'event': 'session_start', 'session_id': 'root', 'parent_id': None, 'agent': 'coordinator', 'task': {'description': 'Цель'}},
        {'event': 'session_start', 'session_id': 'a', 'parent_id': 'root', 'agent': 'data_analyst', 'task': {'executor': 'data_analyst', 'description': 'Цель', 'expected_result': 'Анализ', 'inputs': {}}},
        {'event': 'tool_call', 'session_id': 'a', 'action': {'tool': 'overview'}, 'observation': {'status': 'ok', 'data': {'rows': 42}, 'limitations': []}},
    ]
    (tmp_path / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    recover_run(tmp_path)
    restored = json.loads((tmp_path / 'result.json').read_text())
    assert restored['observations'][0]['observation']['data']['calculations'][0]['value']['rows'] == 42


def test_complete_report_two_charts_and_three_sources(tmp_path):
    charts = []
    for kind in ('line', 'scatter'):
        path = tmp_path / (kind + '.png')
        Image.new('RGB', (2, 2)).save(path, format='PNG')
        charts.append({'path': str(path), 'type': kind, 'title': kind, 'description': 'описание'})
    sources = [{'id': f's{i}', 'title': f'Источник {i}', 'url': f'https://example.org/{i}'} for i in range(3)]
    research = {'sources': sources, 'facts': [{'description': 'Факт', 'relation': 'гипотеза', 'source_ids': [s['id'] for s in sources]}]}
    result = Result(status='ok', stop_reason='finish', session_id='root', observations=[
        {'action': {'tool': 'data_analyst'}, 'observation': {'status': 'ok', 'data': {'charts': charts, 'calculations': []}}},
        {'action': {'tool': 'web_researcher'}, 'observation': {'status': 'ok', 'data': research}},
    ])
    report, limits = save_report(result, 'Цель', tmp_path)
    content = report.read_text()
    assert 'Статус отчета: ok' in content and len(limits) == 0
    assert content.count('data:image/png;base64,') == 2
    assert all(s['url'] in content for s in sources)


def test_recovery_ignores_truncated_last_event(tmp_path):
    from agent.recovery import recover_run
    event = {'event': 'session_start', 'session_id': 'root', 'parent_id': None, 'agent': 'coordinator', 'task': {'description': 'Цель'}}
    (tmp_path / 'events.jsonl').write_text(json.dumps(event) + '\n{"event":')
    report = recover_run(tmp_path)
    assert report.exists()


def test_uncited_sources_preserved_but_not_counted_as_facts(tmp_path):
    from agent.reporting import build_report
    result = Result(status='partial', stop_reason='finish', session_id='root', observations=[
        {'action': {'tool': 'web_researcher'}, 'observation': {'status': 'partial', 'data': {'facts': [], 'sources': [{'id': 's1', 'title': 'Прочитано', 'url': 'https://example.org/article'}]}}}
    ])
    document, limits = build_report(result, 'Цель', tmp_path)
    assert 'https://example.org/article' in document
    assert 'Прочитанные страницы без сформированных фактов' in document
    assert any('менее трех' in item for item in limits)


def test_corrupt_png_is_not_embedded(tmp_path):
    chart = tmp_path / 'broken.png'
    chart.write_bytes(b'\x89PNG\r\n\x1a\npartial')
    result = Result(status='partial', stop_reason='finish', session_id='root', observations=[
        {'action': {'tool': 'data_analyst'}, 'observation': {'status': 'ok', 'data': {'charts': [{'path': str(chart), 'type': 'line', 'title': 'bad'}], 'calculations': []}}}
    ])
    report, limitations = save_report(result, 'Цель', tmp_path)
    assert 'data:image/png;base64,' not in report.read_text()
    assert any('Не удалось встроить график' in x for x in limitations)
