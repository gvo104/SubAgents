"""Детерминированные операции EDA; результаты пригодны для JSON."""

from functools import wraps
from pathlib import Path
import math

import pandas as pd

import config


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None or value is pd.NA:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _operation(fn):
    @wraps(fn)
    def run(path, *args, **kwargs):
        params = {"path": str(path), **kwargs}
        try:
            data, limitations = fn(path, *args, **kwargs)
            return _clean({"status": "partial" if limitations else "ok", "parameters": params,
                           "data": data, "limitations": limitations})
        except (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            return {"status": "error", "parameters": _clean(params), "data": None,
                    "limitations": [str(exc)]}
    return run


def _read(path, countries=None, start_year=None, end_year=None):
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        raise ValueError("CSV не содержит записей.")
    if countries is not None:
        _require(df, ["iso_code"])
        df = df[df["iso_code"].isin(countries)]
    if start_year is not None or end_year is not None:
        _require(df, ["year"])
        if start_year is not None and end_year is not None and start_year > end_year:
            raise ValueError("Начальный год больше конечного.")
        years = pd.to_numeric(df["year"], errors="coerce")
        if start_year is not None:
            df = df[years >= start_year]
            years = years.loc[df.index]
        if end_year is not None:
            df = df[years <= end_year]
    if df.empty:
        raise ValueError("После фильтрации записей не осталось.")
    return df


def _require(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))


def _numeric(df, columns):
    _require(df, columns)
    result = df.copy()
    limits = []
    for col in columns:
        converted = pd.to_numeric(result[col], errors="coerce")
        invalid = int((result[col].notna() & converted.isna()).sum())
        if invalid:
            limits.append(f"{col}: нечисловых значений: {invalid}.")
        result[col] = converted
    return result, limits


def _metadata(path, columns):
    metadata = next((v for k, v in config.DATASET_METADATA.items() if Path(k).resolve() == Path(path).resolve()), None)
    if not metadata:
        return {}, ["Метаданные источника для файла не заданы."]
    result = {k: metadata.get(k) for k in ("source", "downloaded_at")}
    limits = [f"Не заданы метаданные: {k}." for k, v in result.items() if not v]
    codebook = metadata.get("codebook")
    try:
        book = pd.read_csv(codebook).fillna("")
        _require(book, ["column", "title", "description", "unit", "source"])
        result["columns"] = book[book["column"].isin(columns)].to_dict("records")
    except (OSError, ValueError, TypeError, pd.errors.ParserError):
        result["columns"] = []
        limits.append("Codebook недоступен или имеет неверный формат.")
    return result, limits


@_operation
def overview(path, *, countries=None, start_year=None, end_year=None):
    df = _read(path, countries, start_year, end_year)
    metadata, limits = _metadata(path, df.columns)
    columns = {}
    for name in df.columns:
        series = df[name]
        info = {"dtype": str(series.dtype), "missing": int(series.isna().sum()),
                "missing_percent": float(series.isna().mean() * 100)}
        if pd.api.types.is_numeric_dtype(series):
            info.update(min=series.min(), max=series.max())
        columns[name] = info
    data = {"rows": len(df), "column_count": len(df.columns), "columns": columns,
            "duplicate_rows": int(df.duplicated().sum()), "metadata": metadata}
    if "iso_code" in df:
        data["countries"] = sorted(df["iso_code"].dropna().astype(str).unique().tolist())
    if "year" in df:
        years = pd.to_numeric(df["year"], errors="coerce")
        data["years"] = {"min": years.min(), "max": years.max()}
    return data, limits


@_operation
def statistics(path, *, columns, countries=None, start_year=None, end_year=None):
    if not columns:
        raise ValueError("Укажите числовые столбцы.")
    df, limits = _numeric(_read(path, countries, start_year, end_year), columns)
    output = {}
    for col in columns:
        s = df[col].dropna()
        output[col] = {"count": int(s.count()), "mean": s.mean(), "median": s.median(),
                       "min": s.min(), "max": s.max(), "std": s.std(),
                       "q25": s.quantile(.25), "q75": s.quantile(.75)}
    return output, limits


@_operation
def grouped_statistics(path, *, columns, group_by, countries=None, start_year=None, end_year=None):
    if not columns or not group_by:
        raise ValueError("Укажите показатели и поля группировки.")
    df, limits = _numeric(_read(path, countries, start_year, end_year), columns)
    _require(df, group_by)
    if set(columns) & set(group_by):
        raise ValueError("Поля группировки и показатели должны различаться.")
    grouped = df.groupby(group_by, dropna=False)[columns].agg(["count", "mean", "median", "min", "max"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index().to_dict("records"), limits


@_operation
def compare_years(path, *, columns, group_by, year_from, year_to, percentage_columns=None, countries=None):
    if not columns or not group_by or year_from == year_to:
        raise ValueError("Укажите показатели, группы и два разных года.")
    percentage_columns = percentage_columns or []
    if not set(percentage_columns).issubset(columns):
        raise ValueError("Процентные показатели должны входить в columns.")
    df = _read(path, countries, min(year_from, year_to), max(year_from, year_to))
    _require(df, ["year", *group_by])
    df, limits = _numeric(df, ["year", *columns])
    if df.duplicated([*group_by, "year"]).any():
        raise ValueError("Для группы и года найдено несколько записей; сравнение неоднозначно.")
    first = df[df.year == year_from].set_index(group_by)
    last = df[df.year == year_to].set_index(group_by)
    combined = first[columns].join(last[columns], how="outer", lsuffix="_from", rsuffix="_to")
    if combined.empty:
        raise ValueError("Нет записей для выбранных лет.")
    records = []
    for index, row in combined.iterrows():
        keys = index if isinstance(index, tuple) else (index,)
        group = dict(zip(group_by, keys))
        for col in columns:
            a, b = row[f"{col}_from"], row[f"{col}_to"]
            records.append({"group": group, "column": col, "year_from": year_from, "year_to": year_to,
                            "from": a, "to": b, "difference": b - a,
                            "difference_unit": "percentage_points" if col in percentage_columns else "original"})
            if pd.isna(a) or pd.isna(b):
                limits.append(f"{col}: нет значения для одной из дат в группе {group}.")
    return records, limits


@_operation
def correlations(path, *, columns, countries=None, start_year=None, end_year=None):
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ValueError("Укажите не менее двух разных показателей.")
    df, limits = _numeric(_read(path, countries, start_year, end_year), columns)
    result = []
    for i, x in enumerate(columns):
        for y in columns[i + 1:]:
            pair = df[[x, y]].dropna()
            reason = None
            if len(pair) < 2:
                reason = "Недостаточно пар наблюдений."
            elif pair[x].nunique() < 2 or pair[y].nunique() < 2:
                reason = "Один из показателей постоянен."
            corr = None if reason else pair[x].corr(pair[y], method="pearson")
            result.append({"x": x, "y": y, "count": len(pair), "pearson": corr, "reason": reason})
            if reason:
                limits.append(f"{x}, {y}: {reason}")
    return result, limits
