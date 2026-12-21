import pytest
import torch

from cascader import backward_pass, root_tree


@pytest.fixture
def example():
    tree = root_tree([(0, 1), (0, 2), (1, 3)], 0)
    models = {v: torch.nn.Linear(1, 1, bias=False) for v in tree.nodes}
    with torch.no_grad():
        for v, model in models.items():
            model.weight.fill_(4 * v)
    return models, tree


@pytest.mark.parametrize("C,nu,expected", [
    (0, 0, [0, 4, 8, 12]),
    (0.5, 0, [4, 8, 8, 12]),
    (0.5, 0.25, [5, 8, 8, 11]),
    (0, 0.5, [3, 5, 7, 9]),
])
def test_backward(example, C, nu, expected):
    models, tree = example
    result = backward_pass(models, tree, C=C, nu=nu)
    for v in tree.nodes:
        assert result[v].weight.item() == expected[v]
        assert result[v] is not models[v]
        assert models[v].weight.item() == 4 * v


def test_invalid_inputs(example):
    models, tree = example
    for C, nu in [(1, 0), (0, -0.1)]:
        with pytest.raises(ValueError):
            backward_pass(models, tree, C=C, nu=nu)
    with pytest.raises(ValueError):
        backward_pass({}, tree, C=0, nu=0)
