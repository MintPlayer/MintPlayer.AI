"""What PyTorch gives for the operations of a network with bands, for BandOpsTests. Needs torch, on the CPU.

    python tools/generate_bands_goldens.py

Every case has a seed of its own, so that a new one changes no other.
"""
import json, os
import torch, torch.nn.functional as F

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


def with_weights(seed, shape, sizes, operation, **settings):
    """An operation with weights, in the layout of this library: everything above, and the gradient of each weight."""
    torch.manual_seed(seed)
    x, weights = leaf(2, *shape), {name: leaf(*size) for name, size in sizes.items()}
    y = operation(x, **weights)
    s = torch.randn_like(y)
    (y * s).sum().backward()
    return dict(shape=list(shape), x=numbers(x), seed=numbers(s), y=numbers(y), dx=numbers(x.grad), **settings,
                **{name: numbers(w) for name, w in weights.items()}, **{'d' + name: numbers(w.grad) for name, w in weights.items()})


def bands(seed, channels, height, ins, outs):
    return with_weights(seed, (channels, height, sum(ins)), dict(weight=(sum(i * o for i, o in zip(ins, outs)),), bias=(sum(outs),)),
                        lambda x, weight, bias: band_linear(x, weight, bias, ins, outs), ins=ins, outs=outs)


def band_linear(x, weight, bias, ins, outs):
    parts, tables = x.split(ins, -1), weight.split([i * o for i, o in zip(ins, outs)])
    return torch.cat([p @ w.reshape(i, o) for p, w, i, o in zip(parts, tables, ins, outs)], -1) + bias


def network(seed, weights, x, out, forward):
    """A whole network: weights in the layout of this library, output, L1 loss with weights, and the gradient of every weight."""
    torch.manual_seed(seed)
    weights = {name: (0.5 * torch.randn(*size)).requires_grad_() for name, size in weights.items()}
    x, target, each = torch.randn(2, *x), torch.randn(2, *out), 1 + torch.rand(2, *out)
    y = forward(x, weights)
    loss = (each * (y - target).abs()).mean()
    loss.backward()
    return dict(n=2, inputs=[numbers(t) for t in (x, target, each)], output=numbers(y), loss=loss.item(),
                weights={n: numbers(w) for n, w in weights.items()}, gradients={n: numbers(w.grad) for n, w in weights.items()})


def mixer(seed, ins=[2, 5, 3], outs=[3, 6, 4], d=4, t=6, blocks=2):
    """Networks/MixerNet.cs."""
    b, each = len(ins), [d] * len(ins)
    weights = {'split.weight': (sum(ins) * d,), 'split.bias': (b * d,)}
    for i in range(blocks):
        weights |= {f'time{i}.weight': (d * 3, 2 * d), f'time{i}.bias': (2 * d,), f'bands{i}.weight': (b, b), f'bands{i}.bias': (b,)}
    weights |= {'join.weight': (sum(outs) * d,), 'join.bias': (sum(outs),)}

    def forward(x, w):
        y = band_linear(x, w['split.weight'], w['split.bias'], ins, each).reshape(-1, t, b, d).permute(0, 3, 2, 1)
        for i in range(blocks):
            kernel = w[f'time{i}.weight'].T.reshape(2 * d, d, 1, 3)
            y = y + F.glu(F.conv2d(y, kernel, w[f'time{i}.bias'], padding=(0, 1 << i), dilation=(1, 1 << i)), 1)
            y = y + (y.transpose(2, 3) @ w[f'bands{i}.weight'] + w[f'bands{i}.bias']).transpose(2, 3)
        return band_linear(y.permute(0, 3, 2, 1).reshape(-1, 1, t, b * d), w['join.weight'], w['join.bias'], each, outs)

    return network(seed, weights, (1, t, sum(ins)), (1, t, sum(outs)), forward)


def rms(x, gamma, dim, size):
    return F.normalize(x, dim=dim) * size ** 0.5 * gamma


def rms_norm(seed, shape):
    return with_weights(seed, shape, dict(gamma=(shape[0],)), lambda x, gamma: rms(x, gamma.reshape(-1, 1, 1), 1, shape[0]))


def band_rms_norm(seed, channels, height, sizes):
    def operation(x, gamma):
        return torch.cat([rms(p, g, -1, s) for p, g, s in zip(x.split(sizes, -1), gamma.split(sizes), sizes)], -1)
    return with_weights(seed, (channels, height, sum(sizes)), dict(gamma=(sum(sizes),)), operation, bands=sizes)


golden = dict(
    rms=[rms_norm(31, (4, 2, 3)), rms_norm(32, (1, 2, 5)), rms_norm(33, (7, 1, 4))],
    band_rms=[band_rms_norm(41, 2, 3, [1, 4, 2, 7]), band_rms_norm(42, 1, 2, [6])],
    gelu=one_input(51, (3, 4, 5), lambda x: F.gelu(3 * x)),
    mixer=mixer(101),
    bands=[bands(21, 2, 3, [1, 4, 2, 7], [3, 3, 3, 3]), bands(22, 1, 4, [3, 3], [1, 6]), bands(23, 2, 2, [5, 5, 5], [5, 5, 5])],
    permute=[permute(1, (3, 4), (1, 0)), permute(2, (3, 4, 5), (0, 2, 1)), permute(3, (3, 4, 5), (2, 0, 1)), permute(4, (2, 3, 4, 5), (3, 1, 0, 2))],
    slice=[cut(11, (4, 3, 5), 0, 2), cut(12, (4, 3, 5), 2, 2), cut(13, (5, 2, 3), 1, 3)],
)
with open(OUT, 'w') as f:
    json.dump(golden, f)
print(os.path.getsize(OUT), 'bytes')
