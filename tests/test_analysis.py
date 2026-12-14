import json
from pathlib import Path

import pytest

import config
from agent.tools.analysis import overview, statistics, grouped_statistics, compare_years, correlations


@pytest.fixture
def dataset(tmp_path):
    p = tmp_path / "sample.csv"
    p.write_text("iso_code,year,x,y,constant\nAAA,2020,1,2,1\nAAA,2021,3,6,1\nBBB,2020,,bad,1\nBBB,2021,5,10,1\nBBB,2021,5,10,1\n", encoding="utf-8")
    return p


def test_overview_and_filters(dataset):
    result = overview(dataset)
    assert result["data"]["rows"] == 5
    assert result["data"]["duplicate_rows"] == 1
    assert result["data"]["columns"]["x"]["missing"] == 1
    assert overview(dataset, countries=["AAA"], start_year=2021)["data"]["rows"] == 1
    assert overview(dataset, countries=["ZZZ"])["status"] == "error"
    assert overview(dataset, start_year=2022, end_year=2020)["status"] == "error"
    json.dumps(result, allow_nan=False)


def test_stats_group_and_invalid(dataset):
    result = statistics(dataset, columns=["x", "y"])
    assert result["data"]["x"]["mean"] == 3.5
    assert result["data"]["x"]["q25"] == 2.5
    assert any("нечисловых" in s for s in result["limitations"])
    grouped = grouped_statistics(dataset, columns=["x"], group_by=["iso_code"])
    assert grouped["data"][0]["x_mean"] == 2
    assert statistics(dataset, columns=["absent"])["status"] == "error"
    json.dumps(result, allow_nan=False)


def test_comparison_and_pearson(dataset):
    result = compare_years(dataset, columns=["x"], group_by=["iso_code"], year_from=2020, year_to=2021, percentage_columns=["x"], countries=["AAA"])
    assert result["data"][0]["difference"] == 2
    assert result["data"][0]["difference_unit"] == "percentage_points"
    assert compare_years(dataset, columns=["x"], group_by=["iso_code"], year_from=2020, year_to=2021)["status"] == "error"
    corr = correlations(dataset, columns=["x", "y", "constant"])
    assert corr["data"][0]["count"] == 4
    assert corr["data"][0]["pearson"] == pytest.approx(1)
    assert corr["data"][1]["pearson"] is None
    assert correlations(dataset, columns=["x", "y"], countries=["AAA"], start_year=2020, end_year=2020)["data"][0]["reason"]
    json.dumps(corr, allow_nan=False)


def test_metadata_and_missing_codebook(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATASET_METADATA", {dataset: {"source": "example", "downloaded_at": "2026-01-01", "codebook": tmp_path / "missing.csv"}})
    result = overview(dataset)
    assert result["data"]["metadata"]["source"] == "example"
    assert any("Codebook" in s for s in result["limitations"])


def test_real_data():
    path = config.DATA_FILE
    full = config.ROOT / "data/owid-energy-data.csv"
    if not path.exists() or not full.exists():
        pytest.skip("Локальные данные OWID не загружены")
    result = overview(path)
    assert result["data"]["rows"] == 42
    assert len(result["data"]["countries"]) == 3
    comparison = compare_years(path, columns=["renewables_share_elec"], group_by=["iso_code"], year_from=2010, year_to=2023, percentage_columns=["renewables_share_elec"])
    values = {r["group"]["iso_code"]: r["difference"] for r in comparison["data"]}
    assert values["DEU"] == pytest.approx(37.79809, abs=1e-4)
    assert values["FRA"] == pytest.approx(13.25424, abs=1e-4)
    assert values["POL"] == pytest.approx(20.76652, abs=1e-4)
    assert overview(full, countries=["USA"], start_year=2000, end_year=2002)["data"]["rows"] == 3


def test_arbitrary_input_not_labeled_owid(tmp_path, monkeypatch):
    path = tmp_path / 'other.csv'
    path.write_text('value\n1\n', encoding='utf-8')
    monkeypatch.setattr(config, 'DATA_FILE', path)
    result = overview(path)
    assert result['data']['metadata'] == {}
    assert any('Метаданные источника' in item for item in result['limitations'])
