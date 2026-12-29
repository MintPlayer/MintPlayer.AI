"""What PyTorch gives for the layers of a U-Net, for UNetOpsTests. Needs torch, on the CPU.

    python tools/generate_unet_goldens.py

Every case has a seed of its own, so that a new one changes no other. Weights are written in the layout of this
library: [out * kH * kW, in] for a transposed convolution, where PyTorch has [in, out, kH, kW].
"""
import json, os
import torch, torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'MintPlayer.AI.ReinforcementLearning.Tests', 'Fixtures', 'unet_golden.json')


def numbers(t):
    return [float(f'{v:.9g}') for v in t.detach().reshape(-1).tolist()]


def leaf(*shape):
    return torch.randn(*shape).requires_grad_()


def up(seed, n, ci, h, w, co, kh, kw, sh, sw, ph, pw):
    torch.manual_seed(seed)
    x, weight, bias = leaf(n, ci, h, w), leaf(ci, co, kh, kw), leaf(co)
    y = F.conv_transpose2d(x, weight, bias, (sh, sw), (ph, pw))
    s = torch.randn_like(y)
    (y * s).sum().backward()
    ours = lambda t: numbers(t.reshape(ci, -1).T)
    return dict(n=n, shape=[ci, h, w, co, kh, kw, sh, sw, ph, pw], x=numbers(x), weight=ours(weight), bias=numbers(bias), seed=numbers(s),
                y=numbers(y), dx=numbers(x.grad), dweight=ours(weight.grad), dbias=numbers(bias.grad))


def group(seed, groups):
    torch.manual_seed(seed)
    x, gamma, beta = leaf(2, 4, 3, 5), leaf(4), leaf(4)
    y = F.group_norm(x, groups, gamma, beta)
    s = torch.randn_like(y)
    (y * s).sum().backward()
    return dict(groups=groups, x=numbers(x), gamma=numbers(gamma), beta=numbers(beta), seed=numbers(s),
                y=numbers(y), dx=numbers(x.grad), dgamma=numbers(gamma.grad), dbeta=numbers(beta.grad))


def losses(seed):
    torch.manual_seed(seed)
    x, y, w = leaf(3, 4), torch.randn(3, 4), 1 + 4 * torch.rand(3, 4)
    y[0, 0] = x.detach()[0, 0]  # no difference at all
    l1, squared = lambda: (w * F.l1_loss(x, y, reduction='none')).mean(), lambda: (w * F.mse_loss(x, y, reduction='none')).mean()
    out = dict(x=numbers(x), y=numbers(y), w=numbers(w))
    for name, loss in (('l1', l1), ('squared', squared), ('sum', lambda: 0.5 * l1() + 3 * squared())):
        x.grad = None
        value = loss()
        value.backward()
        out[name], out['d' + name] = numbers(value)[0], numbers(x.grad)
    return out


golden = dict(
    up=[up(1, 2, 3, 4, 5, 2, 2, 2, 2, 2, 0, 0), up(2, 2, 2, 3, 4, 3, 4, 4, 2, 2, 1, 1), up(3, 1, 3, 4, 3, 2, 3, 2, 1, 3, 1, 0)],
    group=[group(11, 1), group(12, 2), group(13, 4)],
    losses=losses(21),
)
with open(OUT, 'w', newline='\n') as f:
    json.dump(golden, f, separators=(',', ':'))
print(os.path.getsize(OUT), 'bytes')
