import torch
from torch import nn
from torch.nn import functional as F

from hydrosearch.data.fetch import get
from hydrosearch.lab.sonar_net.pictures import KINDS
from hydrosearch.lab.sonar_net.targets import STRIDE
from hydrosearch.lab.yolox.darknet import CSPDarknet
from hydrosearch.vision.reader import CELL, CHANNELS, HIGH, LOW

WIDTHS = (32, 64, 128, 192)
BLOCKS = (1, 2, 3, 2)
JOINED = 96
SETTINGS, KNOWN = 3, 32
HIDE = 0.3              #NOTE: settings hidden
RARE = -4.6             #NOTE: 1% chance
USUAL_SIZE = 1.6        #NOTE: log, 1 metre
PEAK = 5                #NOTE: 1 metre
PARTS = ("ray", "yolox", "blind")       #NOTE: from EchoRay
LOOKS = (-0.5, 0.4, 0.8, 1.4, 2.2)      #NOTE: metres farther
BORROWED = 64           #NOTE: dark3 channels


#NOTE: each cell alone
class Norm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


#NOTE: shadow lies farther
class Ray(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(len(LOOKS), width))     #NOTE: starts closed

    def forward(self, x, cell):
        rows, columns = x.shape[2:]
        ahead = (torch.arange(rows, device=x.device)[:, None] + 0.5) * cell
        across = (torch.arange(columns, device=x.device)[None] + 0.5 - columns / 2) * cell
        reach = torch.hypot(ahead, across)
        total = x
        for look, weight in zip(LOOKS, self.weights):
            share = (reach + look).clamp(min=0) / reach
            place = torch.stack([across * share / (columns * cell / 2),
                                 ahead * share / (rows * cell / 2) - 1], dim=-1)
            seen = F.grid_sample(x.float(), place.expand(len(x), -1, -1, -1), align_corners=False)
            total = total + weight[:, None, None] * seen
        return total


#NOTE: first YOLOX layers
class Borrowed(nn.Module):
    def __init__(self, width, ready):
        super().__init__()
        eyes = CSPDarknet(0.33, 0.25, depthwise=True)
        if ready:
            saved = torch.load(get("yolox_nano_weights"), map_location="cpu",
                               weights_only=True)["model"]
            start = "backbone.backbone."
            eyes.load_state_dict({name.removeprefix(start): value for name, value in saved.items()
                                  if name.startswith(start)})
        self.eyes = nn.Sequential(eyes.stem, eyes.dark2, eyes.dark3).requires_grad_(False)
        self.colours = nn.Conv2d(len(CHANNELS), 3, 1)
        with torch.no_grad():       #NOTE: echo as grey
            self.colours.weight.zero_()
            self.colours.weight[:, CHANNELS.index("echo")] = 255 / (HIGH - LOW)
            self.colours.bias.fill_(-LOW * 255 / (HIGH - LOW))
        self.match = nn.Conv2d(BORROWED, width, 1)
        self.gate = nn.Parameter(torch.zeros(width))        #NOTE: starts closed

    def train(self, mode=True):
        super().train(mode)
        self.eyes.eval()        #NOTE: frozen averages
        return self

    def forward(self, pictures):
        return self.gate.tanh()[:, None, None] * self.match(self.eyes(self.colours(pictures)))


class Block(nn.Module):
    def __init__(self, width, ray=False):
        super().__init__()
        self.around = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = Norm(width)
        self.ray = Ray(width) if ray else None
        self.adjust = nn.Linear(KNOWN, 2 * width)       #NOTE: FiLM
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)
        self.mix = nn.Sequential(nn.Conv2d(width, 4 * width, 1), nn.GELU(),
                                 nn.Conv2d(4 * width, width, 1))

    def forward(self, x, known, cell):
        scale, shift = self.adjust(known)[:, :, None, None].chunk(2, dim=1)
        seen = self.norm(self.around(x))
        if self.ray:
            seen = self.ray(seen, cell)
        return x + self.mix((1 + scale) * seen + shift)


#NOTE: half the size
class Stage(nn.Module):
    def __init__(self, before, width, blocks, ray):
        super().__init__()
        self.shrink = nn.Sequential(nn.Conv2d(before, width, 3, stride=2, padding=1), Norm(width))
        self.blocks = nn.ModuleList(Block(width, ray and i == blocks - 1) for i in range(blocks))

    def forward(self, x, known, cell, extra=None):
        x = self.shrink(x)
        if extra is not None:
            x = x + extra
        for block in self.blocks:
            x = block(x, known, cell)
        return x


#NOTE: wide to fine
class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.match = nn.ModuleList(nn.Conv2d(width, JOINED, 1) for width in WIDTHS[1:])

    def forward(self, scales):
        joined = None
        for match, x in zip(reversed(self.match), reversed(scales)):
            x = match(x)
            if joined is not None:
                x = x + F.interpolate(joined, size=x.shape[2:], mode="bilinear",
                                      align_corners=False)
            joined = x
        return joined


def head(outputs, start):
    last = nn.Conv2d(JOINED, outputs, 1)
    nn.init.normal_(last.weight, std=0.001)
    last.bias.data = torch.tensor(start, dtype=torch.float32)
    return nn.Sequential(nn.Conv2d(JOINED, JOINED, 3, padding=1, groups=JOINED),
                         nn.Conv2d(JOINED, JOINED, 1), Norm(JOINED), nn.GELU(), last)


class SonarNet(nn.Module):
    def __init__(self, use_settings=True, parts=(), ready=False):
        super().__init__()
        self.blind = "blind" in parts
        self.use_settings = use_settings and not self.blind
        self.read_settings = nn.Sequential(nn.Linear(SETTINGS, KNOWN), nn.GELU(),
                                           nn.Linear(KNOWN, KNOWN))
        self.unknown = nn.Parameter(torch.zeros(KNOWN))
        before = (len(CHANNELS), *WIDTHS[:-1])
        #NOTE: ray from stage 2
        self.stages = nn.ModuleList(Stage(*sizes, "ray" in parts and i > 0)
                                    for i, sizes in enumerate(zip(before, WIDTHS, BLOCKS)))
        self.borrowed = Borrowed(WIDTHS[2], ready) if "yolox" in parts else None
        self.pyramid = Pyramid()
        self.heat = head(len(KINDS), [RARE] * len(KINDS))
        self.box = head(4, [0, 0, USUAL_SIZE, USUAL_SIZE])

    def know(self, settings):
        unknown = self.unknown.expand(len(settings), -1)
        if not self.use_settings:
            return unknown
        hidden = torch.rand(len(settings), 1, device=settings.device) < HIDE
        return torch.where(hidden & self.training, unknown, self.read_settings(settings))

    def forward(self, pictures, settings):
        if self.blind:
            keep = [name not in ("range", "blur") for name in CHANNELS]
            pictures = pictures * torch.tensor(keep, device=pictures.device)[:, None, None]
        extra = self.borrowed(pictures) if self.borrowed else None
        known, x, scales = self.know(settings), pictures, []
        for i, stage in enumerate(self.stages):
            x = stage(x, known, CELL * 2 ** (i + 1), extra if i == 2 else None)
            scales.append(x)
        x = self.pyramid(scales[1:])
        return self.heat(x), to_boxes(self.box(x))


#NOTE: older runs too
def build(settings, ready=False):
    return SonarNet(not settings["no_settings"], settings.get("parts", ()), ready)


#NOTE: left, top, right, bottom
def to_boxes(out):
    move, size = out.float().chunk(2, dim=1)
    rows, columns = out.shape[2:]
    row, column = torch.meshgrid(torch.arange(rows, device=out.device),
                                 torch.arange(columns, device=out.device), indexing="ij")
    middle = (torch.stack([column, row]) + 0.5 + move) * STRIDE
    half = size.clamp(-3, 5).exp() * STRIDE / 2
    return torch.cat([middle - half, middle + half], dim=1)


#NOTE: x, y, w, h, score
@torch.no_grad()
def find(heat, boxes, pictures, kind="person", most=50):
    chance = heat[:, KINDS.index(kind)].float().sigmoid()
    inside = F.max_pool2d(pictures[:, CHANNELS.index("valid")], STRIDE) > 0
    chance = chance * inside
    peak = chance == F.max_pool2d(chance[:, None], PEAK, stride=1, padding=PEAK // 2)[:, 0]
    scores, where = (chance * peak).flatten(1).topk(most)
    chosen = boxes.flatten(2).gather(2, where[:, None].expand(-1, 4, -1)).transpose(1, 2)
    found = torch.cat([chosen[..., :2], chosen[..., 2:] - chosen[..., :2], scores[..., None]], 2)
    return [some[some[:, 4] > 0].cpu().numpy() for some in found]
