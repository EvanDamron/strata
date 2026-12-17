"""Alignment heads of the vision-language models.

Each modality's pooled vector goes through a pre-projection, ``Linear-BatchNorm-GELU-Linear``
(width 2048), into the shared 768-d space. The LeVLJEPA models (Strata-CT, Strata-MR-Mean)
also have one predictor per modality, a depth-4 width-2048 MLP (``Linear-BatchNorm-GELU``
blocks and an output ``Linear``), trained to map one modality's pre-projection output onto
the other's. Layer indices follow the training code (torchvision ``MLP``, whose dropout
layers hold no weights), so state-dict keys match it. Inference only: BatchNorm uses its
running statistics, dropout is the identity.
"""
from __future__ import annotations

from torch import nn

JOINT_DIM = 768
WIDTH = 2048
PREDICTOR_DEPTH = 4


def pre_projection(in_dim: int, out_dim: int = JOINT_DIM, width: int = WIDTH) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.GELU(),
                         nn.Linear(width, out_dim))


def predictor(dim: int = JOINT_DIM, width: int = WIDTH, depth: int = PREDICTOR_DEPTH) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = dim
    for _ in range(depth):
        layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.GELU(), nn.Identity()]
        prev = width
    layers += [nn.Linear(prev, dim), nn.Identity()]
    return nn.Sequential(*layers)
