from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import pandas as pd

from agent.tools.analysis import _read, _require, _numeric, _clean


def plot(path, output_dir, *, kind, x, y=None, group=None, title, x_label, y_label,
         description, countries=None, start_year=None, end_year=None):
    params = dict(kind=kind, x=x, y=y, group=group, title=title, x_label=x_label,
                  y_label=y_label, description=description, countries=countries,
                  start_year=start_year, end_year=end_year)
    try:
        if kind not in {"line", "bar", "hist", "scatter"}:
            raise ValueError("Неизвестный тип графика.")
        if not all(s and s.strip() for s in (x, title, x_label, y_label, description)):
            raise ValueError("Название, подписи и описание обязательны.")
        if kind != "hist" and not y:
            raise ValueError("Для графика требуется показатель y.")
        df = _read(path, countries, start_year, end_year)
        _require(df, [x] + ([y] if y else []) + ([group] if group else []))
        numeric = [x] if kind == "hist" else ([x, y] if kind in {"line", "scatter"} else [y])
        df, limits = _numeric(df, list(dict.fromkeys(numeric)))
        required = list(dict.fromkeys(numeric + ([x] if kind == "bar" else []) + ([group] if group else [])))
        df = df.dropna(subset=required)
        if df.empty:
            raise ValueError("Нет подходящих данных для графика.")
        fig = Figure(figsize=(8, 5), layout="constrained")
        ax = fig.subplots()
        groups = list(df.groupby(group, dropna=False)) if group else [(None, df)]
        if kind == "bar":
            keys = [x] + ([group] if group else [])
            values = df.groupby(keys, dropna=False)[y].mean()
            labels = [" / ".join(map(str, k)) if isinstance(k, tuple) else str(k) for k in values.index]
            ax.bar(labels, values.values)
            ax.tick_params(axis="x", labelrotation=30)
        else:
            for label, frame in groups:
                label = str(label) if group else None
                if kind == "line":
                    frame = frame.sort_values(x)
                    ax.plot(frame[x], frame[y], marker="o", label=label)
                elif kind == "scatter":
                    ax.scatter(frame[x], frame[y], label=label)
                else:
                    ax.hist(frame[x], bins="auto", alpha=.6, label=label)
            if group:
                ax.legend()
        ax.set(title=title, xlabel=x_label, ylabel=y_label)
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        filename = target / f"{kind}-{uuid4().hex}.png"
        fig.savefig(filename, dpi=120)
        return _clean({"status": "partial" if limits else "ok", "data": {"type": kind, "path": str(filename),
            "title": title, "description": description, "parameters": params, "rows": len(df)}, "limitations": limits})
    except (ValueError, KeyError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        return {"status": "error", "data": None, "limitations": [str(exc)]}
