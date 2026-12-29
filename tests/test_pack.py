from pathlib import Path

from hydrosearch.lab.pack import files_to_pack
from hydrosearch.vision.detect import MODEL


def test_no_photos_or_videos_are_packed(monkeypatch):
    monkeypatch.chdir(Path(__file__).parents[1])
    names = set(files_to_pack())
    assert "src/hydrosearch/live/page.html" in names and "Start on Windows.bat" in names
    assert {n for n in names if n.startswith(("data/", "runs/"))} == {MODEL}
    assert not [n for n in names if n.lower().endswith((".jpg", ".png", ".mp4", ".avi", ".zip"))]
