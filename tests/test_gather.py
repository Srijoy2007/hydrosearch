import hashlib
import zipfile

import pytest

from hydrosearch.data import gather
from hydrosearch.data.fetch import Source


def pack(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)


def test_only_sonar_pictures_are_taken(tmp_path, monkeypatch):
    archive = tmp_path / "raw/a.zip"
    pack(archive, {"a/sonar/1.png": b"1", "a/camera/1.png": b"2", "a/samples.csv": b"3"})
    source = Source(url="", path="raw/a.zip", size=archive.stat().st_size, page="", licence="",
                    checksum="md5:" + hashlib.md5(archive.read_bytes()).hexdigest())
    wanted = gather.SETS["basin"].wanted
    monkeypatch.setitem(gather.SETS, "a", gather.Set("", True, (source,), wanted))
    assert gather.gather("a", tmp_path) == 1
    folder = tmp_path / "more_sonar/a/a"
    assert sorted(p.name for p in folder.iterdir()) == ["samples.csv", "sonar"]
    assert gather.gather("a", tmp_path) == 1


def test_a_path_outside_the_folder_is_refused(tmp_path):
    pack(tmp_path / "bad.zip", {"../sonar/1.png": b"1"})
    with pytest.raises(ValueError, match="unsafe"):
        gather.take(tmp_path / "bad.zip", "sonar", tmp_path / "out")


def test_the_german_lake_is_not_gathered():
    paths = [source.path for chosen in gather.SETS.values() for source in chosen.sources]
    assert not any("lake" in path or "diver_sonar" in path for path in paths)
