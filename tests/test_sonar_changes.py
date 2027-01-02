import numpy as np

from hydrosearch.lab.sonar_net import changes
from hydrosearch.vision import reader

BOX = (0.4, 0.4, 0.5, 0.5)


def ping():
    echo = np.random.default_rng(0).rayleigh(4, (200, 512)).astype(np.float32)
    echo[80:100, 205:256] = 100
    return reader.Ping(echo, 10, 60, 512)


def test_only_the_object_fades():
    before, after = ping(), changes.fade(ping(), [BOX], [0.4])
    assert after.echo[85:95, 215:245].mean() < 0.5 * before.echo[85:95, 215:245].mean()
    assert np.allclose(after.echo[:70], before.echo[:70], rtol=1e-4)


def test_a_faded_object_is_still_brighter_than_the_background():
    after = changes.fade(ping(), [BOX], [changes.FAINTEST])
    assert after.echo[85:95, 215:245].mean() > 2 * np.median(after.echo)


def test_full_strength_changes_nothing():
    assert np.allclose(changes.fade(ping(), [BOX], [1]).echo, ping().echo, rtol=1e-4)


def test_roughen_makes_the_background_uneven():
    after = changes.roughen(ping(), 0.3, np.random.default_rng(0)).echo
    assert np.isfinite(after).all() and (after >= 0).all()
    assert np.log1p(after[:70]).std() > np.log1p(ping().echo[:70]).std()


def test_the_same_seed_gives_the_same_picture():
    photo = ping().echo
    one, two, other = (reader.read(photo, "uatd", 10, 512, changes.random_steps(
        [BOX], np.random.default_rng(seed))) for seed in (1, 1, 2))
    assert (one == two).all() and (one != other).any()


def test_a_picture_without_objects_works():
    steps = changes.random_steps([], np.random.default_rng(0))
    assert np.isfinite(reader.read(ping().echo, "uatd", 10, 512, steps)).all()


def test_scenery_lands_at_its_own_distance_and_direction():
    other = reader.Ping(np.ones((300, 256), np.float32), 15, 65, 256)
    other.echo[150:156, 160:166] = 200
    after = changes.lay_over(ping(), other, 1).echo - ping().echo
    row, column = np.unravel_index(after.argmax(), after.shape)
    angle = ((column + 0.5) / 512 * 2 - 1) * 60
    assert 149 <= row <= 156 and abs(angle - (163 / 256 * 2 - 1) * 65) < 2


def test_a_structure_brightens_one_part_and_keeps_the_person():
    before = ping()
    after = changes.add_structure(before, np.random.default_rng(1)).echo
    changed = after > before.echo
    assert 0.005 < changed.mean() < 0.6 and (after >= before.echo).all()


def test_a_structure_never_buries_the_person():
    before, boxes = ping(), [BOX]
    faint = reader.Ping(np.minimum(before.echo, 14), 10, 60, 512)
    for seed in range(60):
        after = changes.add_structure(faint, np.random.default_rng(seed), boxes).echo
        assert not changes.buries(faint.echo, after, boxes)
    assert changes.buries(faint.echo, faint.echo + 50, boxes)
