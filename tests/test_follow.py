import numpy as np

from hydrosearch.vision import follow


def picture(x, seed):
    echo = np.random.default_rng(seed).normal(0, 0.3, (200, 400)).astype(np.float32)
    echo[60:76, 100:116] += 7           #NOTE: never moves
    if x:
        echo[130:142, x:x + 12] += 3
    return echo


def watch(places):
    follower = follow.Follower()
    return [follower(picture(x, i), np.ones((200, 400), np.float32), i * 0.2)
            for i, x in enumerate(places)]


def test_a_moving_person_is_followed_not_the_bright_object():
    places = [60 + 4 * i for i in range(40)]
    seen = watch(places)
    assert seen[0] is None
    for x, spots in list(zip(places, seen))[10:]:
        assert np.hypot(spots[0, 0] - x - 6, spots[0, 1] - 136) < 20


def test_a_person_leads_more_than_empty_water():
    person, empty = watch([60 + 4 * i for i in range(40)]), watch([0] * 40)
    assert np.median([follow.lead(s) for s in person[10:]]) > \
        3 * np.median([follow.lead(s) for s in empty[10:]])
