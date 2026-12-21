"""Извлечение явного количества графиков без дополнительных вызовов модели."""
import re
import config

_WORDS = {'один': 1, 'одну': 1, 'два': 2, 'две': 2, 'три': 3, 'четыре': 4,
          'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9, 'десять': 10, 'одного': 1, 'двух': 2, 'трех': 3, 'трёх': 3, 'четырех': 4, 'четырёх': 4, 'пяти': 5, 'шести': 6, 'семи': 7, 'восьми': 8, 'девяти': 9, 'десяти': 10}
_NUM = r'(?:\d+|' + '|'.join(_WORDS) + r')'
_CHART = r'(?:график\w*|визуализац\w*|диаграмм\w*)'
_REVERSE = re.compile(_CHART + r'\s*[:=]?\s*(' + _NUM + r')(?!\w)', re.I)
_PATTERN = re.compile(r'(?<!\w)(?:(от|не менее|минимум)\s+)?(' + _NUM + r')(?:\s*(?:[-–—]|до)\s*(' + _NUM + r'))?\s*(?:различных\s+|разных\s+|содержательных\s+)?' + _CHART, re.I)


def chart_requirement(question):
    text = question.lower()
    matches = list(_PATTERN.finditer(text))
    reverse = list(_REVERSE.finditer(text))
    if reverse and not matches:
        value = reverse[0].group(1)
        value = _WORDS[value] if value in _WORDS else int(value)
        if len(reverse) > 1 or not 1 <= value <= config.MAX_CHARTS:
            return {'minimum': value, 'maximum': value, 'error': 'Неоднозначное количество графиков в запросе.'}
        return {'minimum': value, 'maximum': value, 'error': None}
    if len(matches) > 1:
        return {'minimum': 2, 'maximum': config.MAX_CHARTS, 'error': 'Неоднозначное количество графиков в запросе.'}
    if not matches and re.search(r'(?:\d+|одиннадцать|двенадцать|пятнадцать|двадцать)\s*(?:\w+\s+){0,2}' + _CHART + r'|' + _CHART + r'\s*[:=]?\s*\d+', question.lower()):
        return {'minimum': 2, 'maximum': config.MAX_CHARTS, 'error': 'Неоднозначное количество графиков в запросе.'}
    if not matches:
        return {'minimum': 2, 'maximum': config.MAX_CHARTS, 'error': None}
    m = matches[0]
    def number(s):
        return _WORDS[s] if s in _WORDS else int(s)
    minimum = number(m.group(2))
    maximum = number(m.group(3)) if m.group(3) else (config.MAX_CHARTS if m.group(1) else minimum)
    if minimum < 1 or minimum > maximum or maximum > config.MAX_CHARTS:
        return {'minimum': minimum, 'maximum': maximum, 'error': f'Запрошенное количество графиков вне допустимого диапазона 1–{config.MAX_CHARTS}.'}
    return {'minimum': minimum, 'maximum': maximum, 'error': None}
