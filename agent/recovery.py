"""Восстановление частичного отчета из событий прерванного запуска."""
import json
from pathlib import Path

from agent.models import Result
from agent.reporting import save_report


def recover_run(run_dir):
    run_dir = Path(run_dir)
    lines = (run_dir / 'events.jsonl').read_text(encoding='utf-8').splitlines()
    events = []
    for index, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise

    roots = [e for e in events if e.get('event') == 'session_start' and e.get('parent_id') is None]
    if not roots:
        raise ValueError('Не найдена родительская сессия.')
    root = roots[0]
    root_id = root['session_id']
    finished = next((e.get('result') for e in reversed(events) if e.get('event') == 'session_end' and e.get('session_id') == root_id), None)
    if finished:
        result = Result.model_validate(finished)
        (run_dir / 'result.json').write_text(result.model_dump_json(indent=2), encoding='utf-8')
        return save_report(result, root['task']['description'], run_dir)[0]
    steps = [e for e in events if e.get('event') == 'tool_call' and e.get('session_id') == root_id]
    observations = [{'action': e['action'], 'observation': e['observation']} for e in steps]
    completed = {e.get('session_id'): e.get('result') for e in events if e.get('event') == 'session_end'}
    represented = {(step.get('observation') or {}).get('session_id') for step in observations}
    for start in events:
        if start.get('event') != 'session_start' or start.get('parent_id') != root_id or start.get('session_id') in represented:
            continue
        sid, role = start['session_id'], start.get('agent')
        if role not in {'data_analyst', 'web_researcher'}:
            continue
        if sid in completed:
            child = completed[sid]
        else:
            child_steps = [{'action': e['action'], 'observation': e['observation']} for e in events
                           if e.get('event') == 'tool_call' and e.get('session_id') == sid]
            child_result = Result(status='partial', stop_reason='interrupted', session_id=sid,
                                  observations=child_steps, limitations=['Сессия субагента прервана.'])
            if role == 'data_analyst':
                from agent.agents.base import EventLog
                from agent.agents.data_analyst import DataAnalyst
                from agent.models import Task
                child = DataAnalyst(None, EventLog(run_dir / 'events.jsonl')).finalize(
                    child_result, Task.model_validate(start['task'])).model_dump(mode='json')
            else:
                sources = []
                for step in child_steps:
                    if (step.get('action') or {}).get('tool') == 'read_page' and (step.get('observation') or {}).get('status') == 'ok':
                        page = step['observation']['data']
                        sources.append({'id': page.get('id'), 'title': page.get('title'), 'url': page.get('url'), 'published': page.get('published')})
                child = child_result.model_dump(mode='json')
                child['data'] = {'facts': [], 'sources': sources, 'unconfirmed': ['Исследование прервано до формирования фактов.'], 'warnings': []}
        observations.append({'action': {'tool': role}, 'observation': child})
    result = Result(status='partial', stop_reason='interrupted', session_id=root_id,
                    data='Запуск прерван; восстановлены доступные результаты.', observations=observations,
                    limitations=['Запуск прерван до завершения основного агента.'])
    (run_dir / 'result.json').write_text(result.model_dump_json(indent=2), encoding='utf-8')
    report, _ = save_report(result, root['task']['description'], run_dir)
    return report
