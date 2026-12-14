"""Восстановление частичного отчета из событий прерванного запуска."""
import json
from pathlib import Path

from agent.models import Result
from agent.reporting import save_report


def recover_run(run_dir):
    run_dir = Path(run_dir)
    events = [json.loads(line) for line in (run_dir / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    roots = [e for e in events if e.get('event') == 'session_start' and e.get('parent_id') is None]
    if not roots:
        raise ValueError('Не найдена родительская сессия.')
    root = roots[0]
    root_id = root['session_id']
    steps = [e for e in events if e.get('event') == 'tool_call' and e.get('session_id') == root_id]
    observations = [{'action': e['action'], 'observation': e['observation']} for e in steps]
    completed = {e.get('session_id') for e in events if e.get('event') == 'session_end'}
    for start in events:
        if start.get('event') != 'session_start' or start.get('parent_id') != root_id or start.get('session_id') in completed:
            continue
        if start.get('agent') == 'web_researcher':
            sources = []
            for e in events:
                if e.get('event') != 'tool_call' or e.get('session_id') != start['session_id']:
                    continue
                if (e.get('action') or {}).get('tool') == 'read_page' and (e.get('observation') or {}).get('status') == 'ok':
                    page = e['observation']['data']
                    sources.append({'id': page.get('id'), 'title': page.get('title'), 'url': page.get('url'), 'published': page.get('published')})
            observations.append({'action': {'tool': 'web_researcher'}, 'observation': {'status': 'partial', 'data': {'facts': [], 'sources': sources, 'unconfirmed': ['Исследование прервано до формирования фактов.'], 'warnings': []}, 'limitations': ['Сессия исследователя прервана.']}})
    result = Result(status='partial', stop_reason='interrupted', session_id=root_id,
                    data='Запуск прерван; восстановлены доступные результаты.', observations=observations,
                    limitations=['Запуск прерван до завершения основного агента.'])
    (run_dir / 'result.json').write_text(result.model_dump_json(indent=2), encoding='utf-8')
    report, _ = save_report(result, root['task']['description'], run_dir)
    return report
