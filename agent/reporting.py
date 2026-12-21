"""Сборка автономного HTML из сохраненных результатов инструментов."""
import base64
import html
import io
from PIL import Image
import json
from pathlib import Path
from agent.chart_requirements import chart_requirement
from urllib.parse import urlparse


def _text(value):
    return html.escape(str(value if value is not None else "нет данных"), quote=True)


def _children(result, name):
    found = []
    for step in result.observations:
        if (step.get("action") or {}).get("tool") == name:
            child = step.get("observation")
            if isinstance(child, dict) and isinstance(child.get("data"), dict):
                found.append(child)
    return found


def _cell(value):
    if isinstance(value, (dict, list)):
        return _table(value)
    if isinstance(value, float):
        return _text(f"{value:.3f}".rstrip("0").rstrip("."))
    return _text(value)


def _table(value):
    if isinstance(value, dict):
        rows = ''.join(f'<tr><th>{_text(k)}</th><td>{_cell(v)}</td></tr>' for k, v in value.items())
        return '<table><tbody>' + rows + '</tbody></table>'
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        columns = list(dict.fromkeys(k for row in value for k in row))
        head = ''.join(f'<th>{_text(k)}</th>' for k in columns)
        rows = ''.join('<tr>' + ''.join(f'<td>{_cell(row.get(k))}</td>' for k in columns) + '</tr>' for row in value)
        return '<table><thead><tr>' + head + '</tr></thead><tbody>' + rows + '</tbody></table>'
    if isinstance(value, list):
        return '<ul>' + ''.join(f'<li>{_cell(v)}</li>' for v in value) + '</ul>'
    return _cell(value)


def build_report(result, question, run_dir):
    run_dir = Path(run_dir).resolve()
    analyses, researches = _children(result, "data_analyst"), _children(result, "web_researcher")
    limitations = list(result.limitations)
    sections = []
    sections.append(f'<h1>Аналитический отчет: EDA</h1><p><strong>Цель:</strong> {_text(question)}</p>')
    sections.append('<h2>Резюме</h2><p>Статус отчета: __REPORT_STATUS__. Расчеты выполнены инструментами; внешние сведения сформулированы моделью и требуют проверки по источникам.</p>')
    correlations = []
    for child in analyses:
        for calculation in child['data'].get('calculations', []):
            if calculation.get('description') == 'correlations' and isinstance(calculation.get('value'), list):
                correlations.extend(x for x in calculation['value'] if isinstance(x.get('pearson'), (int, float)))
    if correlations:
        strongest = sorted(correlations, key=lambda x: abs(x['pearson']), reverse=True)[:3]
        sections.append('<p>Наиболее выраженные вычисленные корреляции:</p><ul>' + ''.join(
            f'<li>{_text(x.get("x"))} / {_text(x.get("y"))}: r={x["pearson"]:.3f}, n={_text(x.get("count"))}</li>' for x in strongest) + '</ul>')
    sections.append('<h2>Данные и анализ</h2>')
    dataset_sources = []
    chart_types = set()
    chart_paths = set()
    requirement = chart_requirement(question)
    if requirement["error"]:
        limitations.append(requirement["error"])
    if not analyses:
        limitations.append('Результат анализа отсутствует.')
    for child in analyses:
        data = child['data']
        limitations.extend(child.get('limitations', []))
        for calculation in data.get('calculations', []):
            name, value = calculation.get('description', ''), calculation.get('value')
            calc_id = calculation.get("id")
            if len(analyses) > 1:
                calc_id = f"{child.get('session_id', 'session')}:{calc_id}"
            sections.append(f'<h3>Расчет {_text(calc_id)}: {_text(name)}</h3>')
            if name == 'overview' and isinstance(value, dict):
                metadata = value.get('metadata') or {}
                source_url = metadata.get('source')
                if source_url and urlparse(str(source_url)).scheme in {'http', 'https'} and urlparse(str(source_url)).hostname:
                    dataset_sources.append(str(source_url))
                sections.append(f'<p>Источник: {_text(metadata.get("source"))}; дата загрузки: {_text(metadata.get("downloaded_at"))}. Период: {_text(value.get("years"))}.</p>')
                for item in metadata.get('columns', []):
                    if item.get('unit'):
                        sections.append(f'<p>{_text(item.get("column"))}: {_text(item.get("unit"))}</p>')
                value = {k: v for k, v in value.items() if k != 'metadata'}
            sections.append(_table(value))
        for chart in data.get('charts', []):
            try:
                path = Path(chart['path']).resolve()
                if not path.is_relative_to(run_dir) or path.suffix.lower() != '.png':
                    raise ValueError('Недопустимый путь к изображению')
                if path in chart_paths:
                    continue
                blob = path.read_bytes()
                with Image.open(io.BytesIO(blob)) as img:
                    if img.format != 'PNG':
                        raise ValueError('Неверный формат изображения')
                    img.verify()
                image = base64.b64encode(blob).decode('ascii')
                chart_paths.add(path)
                chart_types.add(chart.get('type'))
                sections.append(f'<figure><img alt="{_text(chart.get("title"))}" src="data:image/png;base64,{image}"><figcaption>{_text(chart.get("title"))}: {_text(chart.get("description"))}</figcaption></figure>')
            except (OSError, ValueError, KeyError):
                limitations.append('Не удалось встроить график: ' + str(chart.get('title', 'без названия')))
    sections.append('<h2>Внешние сведения и связь с анализом</h2>')
    if not researches:
        limitations.append('Результат веб-исследования отсутствует.')
    source_list = []
    read_sources = []
    for child in researches:
        data = child['data']
        limitations.extend(child.get('limitations', []))
        limitations.extend(data.get('warnings', []))
        sources = {s.get('id'): s for s in data.get('sources', []) if urlparse(str(s.get('url', ''))).scheme in {'http', 'https'} and urlparse(str(s.get('url', ''))).hostname}
        for source in sources.values():
            if source not in read_sources:
                read_sources.append(source)
        for fact in data.get('facts', []):
            refs = fact.get('source_ids') or []
            if not refs or any(ref not in sources for ref in refs):
                limitations.append('Исключен факт без проверяемой ссылки на источник.')
                continue
            sections.append(f'<p>{_text(fact.get("description"))}</p><p><em>Связь с анализом, возможная гипотеза:</em> {_text(fact.get("relation"))}</p><ul>')
            for ref in refs:
                src = sources[ref]
                sections.append(f'<li><a href="{_text(src["url"])}">{_text(src.get("title"))}</a> ({_text(src.get("published"))})</li>')
                if src not in source_list:
                    source_list.append(src)
            sections.append('</ul>')
        for question_item in data.get('unconfirmed', []):
            limitations.append('Не подтверждено: ' + str(question_item))
    uncited = [s for s in read_sources if s not in source_list]
    if uncited:
        sections.append('<h3>Прочитанные страницы без сформированных фактов</h3><ul>' + ''.join(
            f'<li><a href="{_text(s["url"])}">{_text(s.get("title"))}</a></li>' for s in uncited) + '</ul>')
    if not requirement['error'] and not requirement['minimum'] <= len(chart_paths) <= requirement['maximum']:
        limitations.append(f"Количество графиков: получено {len(chart_paths)}, запрошено {requirement['minimum']}–{requirement['maximum']}.")
    if len(chart_types - {None, ''}) < 2:
        limitations.append('Менее двух встроенных графиков разных типов.')
    if len({s['url'] for s in source_list}) < 3:
        limitations.append('В отчете менее трех процитированных источников.')
    sections.append('<h2>Выводы и дальнейшее исследование</h2><p>Интерпретации и причинные объяснения требуют проверки по приведенным источникам. Корреляция не доказывает причинность; сравнение по странам и годам может отражать структуру выборки и временные тренды.</p>')
    sections.append('<h2>Ограничения</h2><ul>' + ''.join(f'<li>{_text(x)}</li>' for x in dict.fromkeys(limitations)) + ('<li>Ограничения субагентами не указаны.</li>' if not limitations else '') + '</ul>')
    sections.append('<h2>Источники</h2><ul>' + ''.join(f'<li><a href="{_text(url)}">Набор данных OWID</a></li>' for url in dict.fromkeys(dataset_sources)) + ''.join(f'<li><a href="{_text(s["url"])}">{_text(s.get("title"))}</a></li>' for s in source_list) + '</ul>')
    report_status = result.status if not any(x.startswith(('Не удалось встроить график:', 'Исключен факт без', 'Результат анализа отсутствует.', 'Результат веб-исследования отсутствует.', 'Менее двух встроенных', 'Количество графиков', 'Неоднозначное количество', 'Запрошенное количество', 'В отчете менее трех')) for x in limitations) else 'partial'
    document = '<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Аналитический отчет EDA</title><style>body{font:16px/1.5 sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#20242a}table{border-collapse:collapse;width:100%;overflow-wrap:anywhere}td,th{border:1px solid #ccc;padding:.4em;text-align:left}img{max-width:100%}figure{margin:2em 0}a{overflow-wrap:anywhere}</style></head><body>' + ''.join(sections) + '</body></html>'
    return document.replace('__REPORT_STATUS__', _text(report_status)), list(dict.fromkeys(limitations))


def save_report(result, question, run_dir):
    document, limitations = build_report(result, question, run_dir)
    path = Path(run_dir) / 'report.html'
    path.write_text(document, encoding='utf-8')
    return path, limitations
