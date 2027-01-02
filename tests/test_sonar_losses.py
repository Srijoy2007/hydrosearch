import pytest

torch = pytest.importorskip("torch")
losses = pytest.importorskip("hydrosearch.lab.sonar_net.losses")
targets = pytest.importorskip("hydrosearch.lab.sonar_net.targets")

BOX = [0, 400, 200, 434, 220]


def perfect(made):
    heat = torch.where(made.heat == 1, 12.0, -12.0)
    return heat, made.boxes.clone()


def test_a_perfect_answer_costs_nothing():
    made = targets.batch([[BOX]])
    total, _ = losses.loss(*perfect(made), made)
    assert total < 1e-3


def test_missing_a_person_and_inventing_one_both_cost():
    made = targets.batch([[BOX]])
    missed, invented = perfect(made)[0], perfect(made)[0]
    missed[0, 0, 52, 104] = -12
    invented[0, 0, 20, 20] = 12
    assert losses.heat_loss(missed, made) > 10 and losses.heat_loss(invented, made) > 10


def test_a_near_miss_costs_less_than_a_far_one():
    made = targets.batch([[BOX]])
    near, far = perfect(made)[0], perfect(made)[0]
    near[0, 0, 52, 105] = far[0, 0, 52, 140] = 3
    assert losses.heat_loss(near, made) < losses.heat_loss(far, made) / 2


def test_ignored_cells_cost_nothing():
    made = targets.batch([[[0, 400, 200, 400, 200]]])
    heat = perfect(made)[0]
    before = losses.heat_loss(heat, made)
    heat[0, 0, 50, 102] = 12        #NOTE: unsure
    heat[0, 3, 90, 90] = 12         #NOTE: unlabelled kind
    assert losses.heat_loss(heat, made) == before


def test_a_worse_box_costs_more():
    made = targets.batch([[BOX]])
    costs = []
    for move in (0, 5, 15, 60):
        moved = made.boxes + torch.tensor([move, 0, move, 0])[None, :, None, None]
        costs.append(losses.box_loss(moved, made).item())
    assert costs == sorted(costs) and costs[0] < 1e-3 and costs[3] > 1


def test_a_picture_without_objects_is_safe():
    made = targets.batch([torch.zeros((0, 5))])
    heat = torch.full_like(made.heat, -5).requires_grad_()
    boxes = torch.zeros_like(made.boxes).requires_grad_()
    total, _ = losses.loss(heat, boxes, made)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(heat.grad).all()
    assert (boxes.grad == 0).all()
