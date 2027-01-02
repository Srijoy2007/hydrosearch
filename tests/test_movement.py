import numpy as np

from hydrosearch.vision import movement, reader


def made(column):
    echo = np.zeros(reader.GRID, np.float32)
    echo[100:110, 400:410] = 6          #NOTE: never moves
    echo[200:210, column:column + 10] = 5
    valid = np.ones(reader.GRID, np.float32)
    return np.stack([echo, echo, echo * 0, echo * 0, valid])


def test_what_stands_still_disappears_and_what_moves_stays():
    cue = movement.Movement()
    for step in range(movement.EVERY * movement.LEAST):
        moved = cue(made(100 + 10 * step))
    assert moved is not None
    assert moved[0][105, 405] == 0 and moved[0][205, 100 + 10 * step + 5] > 4


def test_it_says_nothing_before_it_knows_the_background():
    assert movement.Movement()(made(100)) is None


def test_join_never_drops_or_lowers_a_raw_box():
    raw = np.array([[10, 10, 10, 10, 0.5], [200, 10, 10, 10, 0.3]], np.float32)
    moved = np.array([[12, 12, 10, 10, 0.2], [201, 10, 10, 10, 0.9], [400, 90, 9, 9, 0.4]], np.float32)
    joined = movement.join(raw, moved)
    assert np.allclose(joined[:, 4], [0.5, 0.9, 0.4]) and (joined[:2, :4] == raw[:, :4]).all()
    assert len(movement.join(raw[:0], moved)) == 3 and len(movement.join(raw, moved[:0])) == 2
