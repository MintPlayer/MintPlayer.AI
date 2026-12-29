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


golden = dict(
    up=[up(1, 2, 3, 4, 5, 2, 2, 2, 2, 2, 0, 0), up(2, 2, 2, 3, 4, 3, 4, 4, 2, 2, 1, 1), up(3, 1, 3, 4, 3, 2, 3, 2, 1, 3, 1, 0)],
)
with open(OUT, 'w', newline='\n') as f:
    json.dump(golden, f, separators=(',', ':'))
print(os.path.getsize(OUT), 'bytes')
