import pytest

torch = pytest.importorskip("torch")
network = pytest.importorskip("hydrosearch.lab.sonar_net.network")

SMALL = (2, len(network.CHANNELS), 64, 96)
SETTINGS = torch.tensor([[0.4, 0.6, 0.5], [0.8, 1.0, 1.0]])


@pytest.fixture
def net():
    torch.manual_seed(0)
    return network.SonarNet().eval()


def test_the_outputs_have_one_cell_per_four(net):
    heat, boxes = net(torch.randn(SMALL), SETTINGS)
    assert heat.shape == (2, len(network.KINDS), 16, 24) and boxes.shape == (2, 4, 16, 24)
    assert heat.sigmoid().mean() < 0.02


def test_a_new_network_puts_a_one_metre_box_on_each_cell(net):
    boxes = net(torch.zeros(SMALL), SETTINGS)[1]
    left, top, right, bottom = boxes[0, :, 5, 7].tolist()
    assert (left + right) / 2 == pytest.approx(30, abs=0.5)
    assert (top + bottom) / 2 == pytest.approx(22, abs=0.5)
    assert right - left == pytest.approx(20, abs=1)


def test_every_weight_learns():
    torch.manual_seed(0)
    net = network.SonarNet().train()
    for _ in range(2):      #NOTE: FiLM starts zero
        with torch.no_grad():
            for block in (b for stage in net.stages for b in stage.blocks):
                block.adjust.weight.normal_(std=0.01)
        heat, boxes = net(torch.randn(8, *SMALL[1:]), SETTINGS.repeat(4, 1))
        (heat.square().mean() + boxes.square().mean()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_settings_can_be_switched_off():
    torch.manual_seed(0)
    for use in (True, False):
        net = network.SonarNet(use).eval()
        for stage in net.stages:
            for block in stage.blocks:
                torch.nn.init.normal_(block.adjust.weight)
        torch.nn.init.normal_(net.unknown)
        pictures = torch.randn(SMALL)
        same = torch.equal(net(pictures, SETTINGS)[0], net(pictures, SETTINGS * 2)[0])
        assert same != use


@pytest.mark.parametrize("part", ["ray", "yolox"])
def test_a_new_part_starts_closed_and_then_learns(net, part):
    new = network.SonarNet(parts=[part])
    new.load_state_dict(net.state_dict(), strict=False)
    pictures = torch.randn(SMALL)
    assert torch.allclose(new.eval()(pictures, SETTINGS)[0], net(pictures, SETTINGS)[0], atol=1e-6)
    new.train()(pictures, SETTINGS)[0].square().mean().backward()
    gates = [p for name, p in new.named_parameters() if "gate" in name or "ray" in name]
    assert gates and all(p.grad.abs().sum() > 0 for p in gates)


def test_the_borrowed_layers_stay_frozen():
    eyes = network.SonarNet(parts=["yolox"]).train().borrowed.eyes
    assert not any(p.requires_grad for p in eyes.parameters())
    assert not any(part.training for part in eyes.modules())


@pytest.mark.parametrize("degrees", [0, 30, 50])
def test_the_ray_looks_away_from_the_sonar(degrees):
    ray, cell = network.Ray(1), 0.2
    with torch.no_grad():
        ray.weights[network.LOOKS.index(2.2)] = 1
    turn = torch.tensor(degrees * torch.pi / 180)
    row, column = torch.meshgrid(torch.arange(128.0), torch.arange(224.0), indexing="ij")
    ahead, across = (row + 0.5) * cell, (column + 0.5 - 112) * cell
    def spot(reach):
        return ((ahead - reach * turn.cos()) ** 2 + (across - reach * turn.sin()) ** 2)
    x = (-spot(12.2) / 0.1).exp()[None, None]
    seen = (ray(x, cell) - x)[0, 0]
    place = divmod(int(seen.argmax()), 224)
    assert spot(10.0)[place].sqrt() < 0.2      #NOTE: 2.2 metres nearer


def test_blind_hides_the_range_and_the_settings():
    net = network.SonarNet(parts=["blind"]).eval()
    pictures = torch.randn(SMALL)
    other = pictures.clone()
    other[:, [network.CHANNELS.index("range"), network.CHANNELS.index("blur")]] += 1
    assert torch.equal(net(pictures, SETTINGS)[0], net(other, SETTINGS * 2)[0])


def test_empty_grid_far_away_does_not_change_the_answer(net):
    pictures = torch.zeros(1, SMALL[1], 128, 512)
    pictures[:, :, :, :64] = torch.randn(1, SMALL[1], 128, 64)
    wide = net(pictures, SETTINGS[:1])[0]
    short = net(pictures[..., :384], SETTINGS[:1])[0]
    assert torch.allclose(wide[..., :16], short[..., :16], atol=1e-4)


def test_find_gives_one_box_per_peak_inside_the_fan():
    heat = torch.full((1, len(network.KINDS), 16, 24), -20.0)
    heat[0, 0, 5, 7], heat[0, 0, 5, 8] = 3, 2       #NOTE: same person
    heat[0, 0, 12, 20] = 1
    heat[0, 0, 2, 20] = 5                           #NOTE: outside
    heat[0, 1, 9, 9] = 5                            #NOTE: ball
    pictures = torch.zeros(1, *SMALL[1:])
    pictures[0, -1] = 1
    pictures[0, -1, :16, 72:] = 0
    boxes = network.to_boxes(torch.zeros(1, 4, 16, 24))
    found = network.find(heat, boxes, pictures)[0]
    found = found[found[:, 4] > 0.01]
    assert found[:, :4].tolist() == [[28, 20, 4, 4], [80, 48, 4, 4]]
