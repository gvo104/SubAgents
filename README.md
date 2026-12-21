# Лабораторная № 3: EDA с субагентами

Программа принимает CSV и цель анализа, самостоятельно делегирует работу аналитику и веб-исследователю и сохраняет результаты в HTML. Поиск и внешние факты зависят от доступности сервисов; причинные объяснения требуют проверки.

## Окружение

```bash
conda create -n subagents-lab03 python=3.11 pip
conda activate subagents-lab03
pip install -r requirements.txt
cp .env.example .env
```

Заполните `.env`: для RouterAI — `router_ai_adress` и `router_ai_token`, для LiteLLM — `OPENAI_BASE_URL` и `OPENAI_API_KEY`. Для поиска Tavily, выбранного по умолчанию, укажите `tavily_api_key`; для альтернативного поиска SandBase — `SEND_BASE_API_KEY`. Значения не публикуйте. В `config.py` задаются `LLM_PROVIDER`, ID модели и `WEB_SEARCH_PROVIDER`. Для поиска через ddgs ключ не требуется.

## Входные данные

Источник — [Our World in Data Energy, legacy dataset](https://github.com/owid/energy-data). Данные не входят в репозиторий. Если используется отдельно приложенная папка `submission`, скопируйте входной CSV и codebook в корневую папку проекта `data/` (при необходимости сначала скопируйте `submission` из отдельного архива рядом с кодом):

```bash
mkdir -p data
cp submission/data/energy-deu-fra-pol-2010-2023.csv submission/data/owid-energy-codebook.csv data/
```

Либо скачайте полный CSV и codebook и подготовьте срез:

```bash
mkdir -p data
curl -fL -o data/owid-energy-data.csv https://owid-public.owid.io/data/energy/owid-energy-data.csv
curl -fL -o data/owid-energy-codebook.csv https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-codebook.csv
python - <<'PY'
import csv
fields = ['country', 'iso_code', 'year', 'electricity_generation', 'coal_share_elec', 'gas_share_elec', 'nuclear_share_elec', 'renewables_share_elec']
with open('data/owid-energy-data.csv', encoding='utf-8', newline='') as source, open('data/energy-deu-fra-pol-2010-2023.csv', 'w', encoding='utf-8', newline='') as target:
    reader = csv.DictReader(source)
    writer = csv.DictWriter(target, fieldnames=fields)
    writer.writeheader()
    for row in reader:
        if row['iso_code'] in {'DEU', 'FRA', 'POL'} and row['year'].isdigit() and 2010 <= int(row['year']) <= 2023:
            writer.writerow({name: row[name] for name in fields})
PY
```

После новой загрузки укажите ее фактическую дату в `OWID_METADATA` файла `config.py`. Стандартный путь к CSV задан там же; можно указать полный набор или другой CSV. Показатель выработки измеряется в ТВт·ч, доли — в процентах.

## Запуск

```bash
python main.py
```

Введите цель анализа, например:

- «Исследуй пропуски, распределения и корреляции для Германии, Франции и Польши за 2010–2023 годы; построй графики и найди внешние источники».
- «Сравни доли угля, газа, атомной и возобновляемой генерации в 2020 и 2023 годах и исследуй возможные причины различий».

Пользователь не выбирает субагентов. В `runs/<идентификатор>/` сохраняются `report.html` с встроенными изображениями, `manifest.json` без секретов, `result.json`, `events.jsonl` и PNG. При недоступности источников отчет остается частичным; программа завершится с ненулевым кодом.

Проверка без реальной модели и веб-сервисов:

```bash
python -m pytest -q
```

Если процесс был прерван до сохранения отчета, его можно восстановить по журналу без повторных вызовов модели и поиска (вместо примера укажите каталог своего запуска):

```bash
python -c 'from agent.recovery import recover_run; print(recover_run("runs/ID_ЗАПУСКА"))'
```

Восстановленный отчет помечается частичным, если основной агент не успел завершиться. При обычном завершении и ошибках вызовов отчет сохраняется автоматически; журнал содержит время вызовов. Принудительное завершение SIGKILL не позволяет программе выполнить обработчик, поэтому в таком случае используйте восстановление по журналу.
