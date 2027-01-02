import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hydrosearch.lab.lake import THRESHOLDS
from hydrosearch.lab.sonar_net import lake, network


def boxes(*rows):
    return np.array(rows, np.float32).reshape(-1, 5)


def test_a_box_on_the_diver_is_found_and_others_are_false():
    seen = [("lake", None, boxes([10, 10, 5, 5, 0.9], [50, 50, 5, 5, 0.3])),
            ("lake", None, boxes([80, 80, 5, 5, 0.9]))]
    counts = lake.add_up(seen, [np.array([12, 12]), np.array([12, 12])])
    assert counts[0].tolist() == [1, 2]
    assert counts[THRESHOLDS.index(0.5)].tolist() == [1, 1]


def test_near_counts_the_middle_of_the_box():
    found = boxes([10, 10, 10, 10, 0.9], [0, 0, 300, 300, 0.9])
    assert lake.count_near(found, np.array([30, 15]))[0].tolist() == [1, 1]
    assert lake.count_near(found, np.array([40, 15]))[0].tolist() == [0, 2]


def test_swap_gives_every_picture_another_point():
    assert lake.swap([1, 2, 3, 4]) == [3, 4, 1, 2]


def test_a_saved_network_is_scored_on_the_lake(library, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    net = network.SonarNet()
    torch.save({"net": net.state_dict(), "settings": {"no_settings": False}, "epoch": 4,
                "min_score": 0.3}, tmp_path / "best.pt")
    lake.main([str(tmp_path / "best.pt"), "--workers", "0", "--movement"])
    text = capsys.readouterr().out
    assert "epoch 4, 1 lake pictures" in text
    assert "at the UATD score: 0.00%" in text
