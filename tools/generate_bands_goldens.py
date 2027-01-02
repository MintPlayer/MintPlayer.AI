"""What PyTorch gives for the operations of a network with bands, for BandOpsTests. Needs torch, on the CPU.

    pip install torch rotary_embedding_torch
    python tools/generate_bands_goldens.py

Every case has a seed of its own, so that a new one changes no other.
"""
import json, os
import torch, torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding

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
    # The gradient of this loss is a sign. Closer to its target than 16 bits can tell, an answer would get either one.
    target = torch.where((y - target).abs() < 0.01, y.detach() + 0.1, target)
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


def attend(q, k, v, heads, rotary):
    """Attention along the last axis of [N, heads * size, rows, places]."""
    n, c, height, width = q.shape
    q, k, v = [p.reshape(n, heads, c // heads, height, width).permute(0, 1, 3, 4, 2) for p in (q, k, v)]
    if rotary:
        turn = RotaryEmbedding(dim=c // heads)
        q, k = turn.rotate_queries_or_keys(q), turn.rotate_queries_or_keys(k)
    return F.scaled_dot_product_attention(q, k, v).permute(0, 1, 4, 2, 3).reshape(n, c, height, width)


def attention(seed, heads, size, height, width, rotary):
    return one_input(seed, (3 * heads * size, height, width), lambda x: attend(*x.chunk(3, 1), heads, rotary), heads=heads, rotary=rotary)


def gate_heads(seed, heads, size, height, width):
    c = heads * size
    return one_input(seed, (c + heads, height, width), lambda x: x[:, :c] * x[:, c:].repeat_interleave(size, 1), heads=heads)


def mix(x, weight, bias=None):
    return F.conv2d(x, weight.T[:, :, None, None], bias)


def attention_net(seed, heads, size, ins=[2, 5, 3], outs=[3, 6, 4], d=4, t=6, blocks=2, times=4):
    """Networks/AttentionNet.cs. The last layer is here what it is in the published network: one layer with twice the numbers, and glu."""
    b, c, each, wide = len(ins), heads * size, [d] * len(ins), [times * d] * len(ins)
    table = lambda a, z: (sum(i * o for i, o in zip(a, z)),)
    weights = {'first.gamma': (sum(ins),), 'split.weight': table(ins, each), 'split.bias': (b * d,)}
    for i in range(blocks):
        for name in (f'time{i}', f'bands{i}'):
            weights |= {f'{name}_norm.gamma': (d,), f'{name}_q.weight': (d, c), f'{name}_k.weight': (d, c), f'{name}_v.weight': (d, c), f'{name}_gate.weight': (d, heads), f'{name}_gate.bias': (heads,),
                        f'{name}_back.weight': (c, d), f'{name}_second.gamma': (d,), f'{name}_widen.weight': (d, times * d), f'{name}_widen.bias': (times * d,),
                        f'{name}_narrow.weight': (times * d, d), f'{name}_narrow.bias': (d,)}
    weights |= {'last.gamma': (d,), 'hidden.weight': table(each, wide), 'hidden.bias': (sum(wide),), 'values.weight': table(wide, outs), 'values.bias': (sum(outs),), 'gates.weight': table(wide, outs), 'gates.bias': (sum(outs),)}

    def forward(x, w):
        norm = lambda y, name: rms(y, w[name + '.gamma'].reshape(-1, 1, 1), 1, d)

        def block(y, name):
            z = norm(y, name + '_norm')
            taken = attend(mix(z, w[name + '_q.weight']), mix(z, w[name + '_k.weight']), mix(z, w[name + '_v.weight']), heads, True)
            gates = mix(z, w[name + '_gate.weight'], w[name + '_gate.bias']).sigmoid().repeat_interleave(size, 1)
            y = y + mix(taken * gates, w[name + '_back.weight'])
            return y + mix(F.gelu(mix(norm(y, name + '_second'), w[name + '_widen.weight'], w[name + '_widen.bias'])), w[name + '_narrow.weight'], w[name + '_narrow.bias'])

        x = torch.cat([rms(p, g, -1, s) for p, g, s in zip(x.split(ins, -1), w['first.gamma'].split(ins), ins)], -1)
        y = band_linear(x, w['split.weight'], w['split.bias'], ins, each).reshape(-1, t, b, d).permute(0, 3, 2, 1)
        for i in range(blocks):
            y = block(y, f'time{i}')
            y = block(y.transpose(2, 3), f'bands{i}').transpose(2, 3)
        y = norm(y, 'last').permute(0, 3, 2, 1).reshape(-1, 1, t, b * d)
        y = band_linear(y, w['hidden.weight'], w['hidden.bias'], each, wide).tanh()
        sizes, parts = [i * o for i, o in zip(wide, outs)], []
        for p, i, o, v, g, vb, gb in zip(y.split(wide, -1), wide, outs, w['values.weight'].split(sizes), w['gates.weight'].split(sizes), w['values.bias'].split(outs), w['gates.bias'].split(outs)):
            both = torch.cat([v.reshape(i, o), g.reshape(i, o)], 1)
            parts.append(F.glu(F.linear(p, both.T, torch.cat([vb, gb])), -1))
        return torch.cat(parts, -1)

    return network(seed, weights, (1, t, sum(ins)), (1, t, sum(outs)), forward)


golden = dict(
    attention=[attention(61, 1, 4, 2, 5, False), attention(62, 2, 3, 3, 4, False), attention(63, 2, 4, 2, 7, True), attention(64, 3, 6, 1, 5, True)],
    gate=gate_heads(71, 2, 3, 2, 4),
    mix=with_weights(72, (3, 2, 4), dict(weight=(3, 2)), mix),
    attention4=attention_net(102, 2, 4),
    attention6=attention_net(103, 3, 6),
    rms=[rms_norm(31, (4, 2, 3)), rms_norm(32, (2, 2, 5)), rms_norm(33, (7, 1, 4))],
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
