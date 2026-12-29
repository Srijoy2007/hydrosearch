import json
import zipfile

import cv2
import numpy as np
import pytest

from hydrosearch.data import prepare as p


def photo(seed, size=(270, 480)):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (9, 16, 3), np.uint8)
    return cv2.resize(small, size[::-1], interpolation=cv2.INTER_NEAREST)


def jpg(image):
    return cv2.imencode(".jpg", image)[1].tobytes()


def test_boxes_are_read_and_cut_at_the_edge():
    assert p.read_boxes("2 0.5 0.5 0.2 0.4\n\n") == [[0.4, 0.3, 0.6, 0.7]]
    assert p.read_boxes("0 0.95 0.5 0.2 1.2") == [[0.85, 0.0, 1.0, 1.0]]
    assert p.read_boxes("0 0.5 0.5 0 0.4") == []
    assert p.read_boxes("") == []


def test_no_scene_or_swimmer_is_in_two_splits():
    scenes = [s for group in p.SPLITS.values() for s in group]
    assert len(scenes) == len(set(scenes)) == 25
    assert p.SPLIT_OF["drowning_dark"] != p.SPLIT_OF["drowning_white"]
    for (_, end, _), (start, _, _) in zip(p.SWIMMERS, p.SWIMMERS[1:]):
        assert end < start


@pytest.fixture
def raw(tmp_path):
    """A tiny copy of both datasets, with the same layout as the real ones."""
    root = tmp_path / "drowning" / "datasets"
    for number, split in ((7, "train"), (8, "val"), (52000, "train"), (66975, "train")):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        (root / "images" / split / f"frame_{number:05d}.jpg").write_bytes(jpg(photo(number)))
        (root / "labels" / split / f"frame_{number:05d}.txt").write_text("1 0.5 0.5 0.2 0.4")
    photos, labels = tmp_path / "photos.zip", tmp_path / "labels.zip"
    with zipfile.ZipFile(photos, "w") as a, zipfile.ZipFile(labels, "w") as b:
        for number in range(1, 41):
            # NOTE: Frames 11 and 21 are the same picture. Frame 31 has nobody in it.
            seed = 11 if number == 21 else number
            clip = "barbados_scuba_007_A"
            a.writestr(f"images/{clip}/{number:04d}.jpg", jpg(photo(seed, (1080, 1920))))
            b.writestr(f"yolo/test/{clip}_{number:04d}.txt", "" if number == 31 else "0 0.5 0.5 0.1 0.1\n")
        # NOTE: The real zip has one scene without labels. It must be skipped.
        a.writestr("images/wayzata_swimmer_001_A/0001.jpg", b"")
    return tmp_path


def test_whole_path_from_raw_files_to_clean_set(raw):
    frames = [*p.drowning_frames(raw / "drowning"),
              *p.vddc_frames(raw / "photos.zip", raw / "labels.zip")]
    assert len(frames) == 43, "the unclear frame 66975 must be left out"
    out = raw / "ready"
    index, dropped = p.prepare(frames, out, workers=2)
    assert dropped == {"same as the one before": 1}
    by_file = {x["file"]: x for x in map(json.loads, (out / "index.jsonl").open())}
    assert set(by_file) == {
        "train/drowning_dark_00007.jpg", "test/drowning_white_52000.jpg",
        "test/vddc_barbados_scuba_007_A_00001.jpg", "test/vddc_barbados_scuba_007_A_00011.jpg",
        "test/vddc_barbados_scuba_007_A_00031.jpg"}
    assert by_file["test/vddc_barbados_scuba_007_A_00031.jpg"]["boxes"] == []
    assert cv2.imread(str(out / "test/vddc_barbados_scuba_007_A_00001.jpg")).shape == (360, 640, 3)
    assert cv2.imread(str(out / "train/drowning_dark_00007.jpg")).shape == (270, 480, 3)
    assert "nobody" in p.summary(index)


def test_a_new_scene_must_be_given_a_split(raw):
    frame = p.Frame("vddc", "lake_scuba_001", "lake_scuba_001_A", 1, "", "")
    with pytest.raises(ValueError, match="lake_scuba_001"):
        p.prepare([frame], raw / "ready")
