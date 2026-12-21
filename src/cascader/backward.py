"""Bottom-up parameter averaging followed by global mean shrinkage."""
from copy import deepcopy
from typing import Dict, Mapping

import torch
from torch import nn

from .trees import Node, RootedTree


@torch.no_grad()
def backward_pass(models: Mapping[Node, nn.Module], tree: RootedTree, *,
                  C: float, nu: float) -> Dict[Node, nn.Module]:
    """Return a copy of each forward model, with the CTL backward pass applied.

    Models must share an architecture and device. C is the weight of the
    children's mean and nu is the weight of the global post-smoothing mean.
    Only parameters are averaged. Each task retains its own buffers.
    """
    if not (0 <= C < 1 and 0 <= nu < 1):
        raise ValueError("C and nu must both be in [0, 1)")
    if set(models) != set(tree.nodes):
        raise ValueError("Provide one model for each tree node")
    result = {v: deepcopy(model) for v, model in models.items()}
    params = {v: dict(model.named_parameters()) for v, model in result.items()}
    children = tree.children
    if C:
        order = [tree.root] + [v for _, v in tree.edges]
        for v in reversed(order):
            kids = children.get(v)
            if kids:
                for name, value in params[v].items():
                    mean = torch.stack([params[u][name] for u in kids]).mean(0)
                    value.lerp_(mean, C)
    if nu:
        for name in params[tree.root]:
            mean = torch.stack([p[name] for p in params.values()]).mean(0)
            for p in params.values():
                p[name].lerp_(mean, nu)
    return result
