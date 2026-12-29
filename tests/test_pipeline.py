import numpy as np
from samples import BOX, FAR, scene

from hydrosearch.live.pipeline import CANNOT_SEE, NOTHING_SEEN, PERSON, Seeker, merge
from hydrosearch.vision.detect import NO_BOXES


def test_cleaning_cannot_remove_a_raw_detection():
    for clean in (NO_BOXES, FAR, BOX):
        assert tuple(BOX[0, :4]) in [d.box for d in merge(BOX, clean)]


def test_merge_names_the_source():
    assert [d.source for d in merge(BOX, BOX)] == ["both"]
    assert [d.source for d in merge(BOX, FAR)] == ["raw", "clean"]
    assert [d.source for d in merge(NO_BOXES, FAR)] == ["clean"]


def test_closest_boxes_pair_first():
    # The first cleaned box overlaps the raw one enough, but the second fits it better.
    raw = np.array([[0, 0, 100, 200, 0.5]], np.float32)
    clean = np.array([[30, 0, 100, 200, 0.9], [0, 0, 100, 200, 0.6]], np.float32)
    same_person, other = merge(raw, clean)
    assert (same_person.source, other.source) == ("both", "clean")
    assert np.isclose(same_person.score, 0.6) and np.isclose(other.score, 0.9)


def test_raw_detection_survives_a_broken_cleaner():
    def broken(photo):
        raise RuntimeError("broken")
    result = Seeker(lambda photo: BOX, broken)(scene())
    assert result.status == PERSON


def test_bad_view_is_not_reported_as_nothing_seen():
    black = np.zeros((64, 64, 3), np.uint8)
    seeker = Seeker(lambda photo: NO_BOXES)
    assert seeker(black).status == CANNOT_SEE
    assert Seeker(lambda photo: NO_BOXES)(scene()).status == NOTHING_SEEN


def test_every_status_without_a_person_carries_the_warning():
    for status in (NOTHING_SEEN, CANNOT_SEE):
        assert "people may be missed" in status


def test_two_overlapping_people_are_both_kept():
    raw = np.array([[0, 0, 100, 200, 0.6]], np.float32)
    clean = np.array([[0, 0, 100, 200, 0.7], [30, 0, 100, 200, 0.65]], np.float32)
    assert len(merge(raw, clean)) == 2
