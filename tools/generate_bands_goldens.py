"""What PyTorch gives for the operations of a network with bands, for BandOpsTests. Needs torch, on the CPU.

    python tools/generate_bands_goldens.py

Every case has a seed of its own, so that a new one changes no other.
"""
import json, os
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'MintPlayer.AI.ReinforcementLearning.Tests', 'Fixtures', 'bands_golden.json')


def numbers(t):
    return [float(f'{v:.9g}') for v in t.detach().reshape(-1).tolist()]


def leaf(*shape):
    return torch.randn(*shape).requires_grad_()


def one_input(seed, shape, operation, **settings):
    """An operation without weights: its output, and the input gradient of a weighted sum of it."""
    torch.manual_seed(seed)
    x = leaf(2, *shape)
    y = operation(x)
    s = torch.randn_like(y)
    (y * s).sum().backward()
    return dict(shape=list(shape), x=numbers(x), seed=numbers(s), y=numbers(y), dx=numbers(x.grad), **settings)


def permute(seed, shape, order):
    return one_input(seed, shape, lambda x: x.permute(0, *[a + 1 for a in order]), order=list(order))


def cut(seed, shape, at, count):
    return one_input(seed, shape, lambda x: x[:, at:at + count], at=at, count=count)


golden = dict(
    permute=[permute(1, (3, 4), (1, 0)), permute(2, (3, 4, 5), (0, 2, 1)), permute(3, (3, 4, 5), (2, 0, 1)), permute(4, (2, 3, 4, 5), (3, 1, 0, 2))],
    slice=[cut(11, (4, 3, 5), 0, 2), cut(12, (4, 3, 5), 2, 2), cut(13, (5, 2, 3), 1, 3)],
)
with open(OUT, 'w') as f:
    json.dump(golden, f)
print(os.path.getsize(OUT), 'bytes')
