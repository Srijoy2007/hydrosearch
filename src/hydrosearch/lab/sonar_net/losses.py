import math

import torch
from torch.nn import functional as F

SMALL = 1e-6


#NOTE: focal loss
def heat_loss(heat, targets):
    heat = heat.float()
    chance = heat.sigmoid()
    peak = targets.heat == 1
    hit = (1 - chance) ** 2 * F.logsigmoid(heat)
    #NOTE: near is cheaper
    miss = (1 - targets.heat) ** 4 * chance ** 2 * F.logsigmoid(-heat)
    total = -(torch.where(peak, hit, miss) * targets.weight).sum()
    return total / peak.sum().clamp(min=1)


#NOTE: CIoU
def box_loss(boxes, targets):
    made = boxes.float().permute(0, 2, 3, 1)[targets.has_box]
    true = targets.boxes.permute(0, 2, 3, 1)[targets.has_box]
    if len(true) == 0:
        return boxes.sum() * 0
    made_size, true_size = made[:, 2:] - made[:, :2], true[:, 2:] - true[:, :2]
    shared = (torch.minimum(made[:, 2:], true[:, 2:])
              - torch.maximum(made[:, :2], true[:, :2])).clamp(min=0).prod(dim=1)
    overlap = shared / (made_size.prod(dim=1) + true_size.prod(dim=1) - shared + SMALL)
    around = torch.maximum(made[:, 2:], true[:, 2:]) - torch.minimum(made[:, :2], true[:, :2])
    apart = (made[:, :2] + made[:, 2:] - true[:, :2] - true[:, 2:]) / 2
    distance = apart.square().sum(dim=1) / (around.square().sum(dim=1) + SMALL)
    #NOTE: width to height
    angles = [torch.atan(size[:, 0] / (size[:, 1] + SMALL)) for size in (made_size, true_size)]
    shape = 4 / math.pi ** 2 * (angles[0] - angles[1]) ** 2
    with torch.no_grad():
        share = shape / (1 - overlap + shape + SMALL)
    return (1 - overlap + distance + share * shape).mean()


def loss(heat, boxes, targets):
    parts = heat_loss(heat, targets), box_loss(boxes, targets)
    return sum(parts), parts
