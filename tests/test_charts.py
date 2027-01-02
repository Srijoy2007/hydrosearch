import re
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
from hydrosearch.lab import charts

RESULTS = Path(__file__).parents[1] / "docs/results.md"


def test_every_typed_score_is_in_the_results():
    written = {float(n) for n in re.findall(r"\d+\.\d+|\d+", RESULTS.read_text())}
    for table in (charts.FINAL, charts.PLACES, charts.TRADE, charts.GAP, charts.MOVEMENT):
        for values in table.values():
            assert set(values) <= written


def test_draws_without_training_logs(tmp_path):
    charts.main(["--out", str(tmp_path / "out"), "--runs", str(tmp_path)])
    assert len(list((tmp_path / "out").glob("*.png"))) == 5


def test_draws_training_curves(tmp_path):
    for name in ["train_land", *(f"sonar_net{i}" for i in range(4))]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.csv").write_text(
            "epoch,found,water_found,land_found\n1,0.2,0.2,0.1\n2,0.5,0.4,0.3\n")
    charts.main(["--out", str(tmp_path / "out"), "--runs", str(tmp_path)])
    assert len(list((tmp_path / "out").glob("*.png"))) == 7
