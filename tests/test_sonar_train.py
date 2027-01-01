import csv

import pytest

torch = pytest.importorskip("torch")
train = pytest.importorskip("hydrosearch.lab.sonar_net.train")

RUN = ["--batch", "1", "--workers", "0"]


def test_a_run_saves_and_resumes(library, tmp_path):
    out = tmp_path / "run"
    train.main(["--out", str(out), "--epochs", "2", *RUN])
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    with pytest.raises(SystemExit):         #NOTE: never overwrite
        train.main(["--out", str(out), "--epochs", "2", *RUN])
    with pytest.raises(SystemExit):         #NOTE: other settings
        train.main(["--out", str(out), "--epochs", "3", "--resume", *RUN])
    saved = torch.load(out / "last.pt", weights_only=True)
    torch.save(saved | {"epoch": 1}, out / "last.pt")
    train.main(["--out", str(out), "--epochs", "2", "--resume", *RUN])
    rows = list(csv.DictReader((out / "log.csv").read_text().splitlines()))
    assert [row["epoch"] for row in rows] == ["1", "2", "2"]


def test_the_average_follows_slowly():
    net, average = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    torch.nn.init.ones_(net.weight)
    torch.nn.init.zeros_(average.weight)
    train.follow(average, net, 100000)
    assert average.weight.mean().item() == pytest.approx(0.001, rel=0.01)


def test_only_people_are_scored():
    objects = torch.tensor([[0, 10, 20, 40, 60], [3, 1, 1, 9, 9]], dtype=torch.float32)
    assert train.people(objects).tolist() == [[10, 20, 30, 40]]


def test_low_memory_stops_the_run(monkeypatch):
    monkeypatch.setattr(train, "LEAST_FREE", 1e9)
    with pytest.raises(SystemExit):
        train.check_memory()
