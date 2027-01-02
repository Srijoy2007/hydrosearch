import pytest

torch = pytest.importorskip("torch")
targets = pytest.importorskip("hydrosearch.lab.sonar_net.targets")

PERSON, BALL = 0, 1
BOX = [PERSON, 400, 200, 434, 220]      #NOTE: 1.7 x 1 metre


def test_the_peak_is_at_the_centre():
    made = targets.make([BOX])
    assert made.heat.shape == (len(targets.KINDS), 128, 224)
    assert made.heat[PERSON, 52, 104] == 1 and (made.heat == 1).sum() == 1
    assert 0 < made.heat[PERSON, 52, 107] < made.heat[PERSON, 52, 105] < 1
    assert (made.heat[BALL] == 0).all() and (made.weight == 1).all()


def test_a_box_is_kept_around_its_centre():
    made = targets.make([BOX])
    assert made.has_box.sum() == 9
    assert made.boxes[:, 52, 104].tolist() == BOX[1:]


def test_a_point_teaches_the_place_but_no_size():
    made = targets.make([[PERSON, 400, 200, 400, 200]])
    assert not made.has_box.any()
    assert made.heat[PERSON, 50, 100] == 1 and made.weight[PERSON, 50, 100] == 1
    assert made.weight[PERSON, 50, 102] == 0        #NOTE: unsure
    assert made.weight[PERSON, 50, 110] == 1
    assert (made.weight[BALL] == 0).all()


def test_close_objects_keep_their_own_peaks():
    other = [PERSON, 408, 200, 442, 220]
    made = targets.make([BOX, other])
    assert (made.heat[PERSON] == 1).sum() == 2
    assert made.boxes[:, 52, 104].tolist() == BOX[1:]
    assert made.boxes[:, 52, 106].tolist() == other[1:]


def test_two_points_do_not_hide_each_other():
    made = targets.make([[PERSON, 400, 200, 400, 200], [PERSON, 408, 200, 408, 200]])
    assert made.weight[PERSON, 50, 100] == 1 and made.weight[PERSON, 50, 102] == 1


def test_an_object_at_the_edge_stays_inside():
    made = targets.make([[BALL, 890, 506, 896, 512], [BALL, 896, 512, 896, 512]])
    assert (made.heat[BALL] == 1).sum() >= 1 and torch.isfinite(made.heat).all()


def test_a_batch_may_hold_an_empty_picture():
    made = targets.batch([torch.tensor([BOX]), torch.zeros((0, 5))])
    assert made.heat.shape == (2, len(targets.KINDS), 128, 224)
    assert (made.heat[1] == 0).all() and not made.has_box[1].any() and (made.weight[1] == 1).all()
