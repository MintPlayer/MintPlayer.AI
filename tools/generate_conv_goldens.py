"""Reference numbers from PyTorch for the convolution layers and the note network (M76), so that the tests need no Python.

    python tools/generate_conv_goldens.py

Writes tests/MintPlayer.AI.ReinforcementLearning.Tests/Fixtures/conv_golden.json. Needs torch on the CPU only.
Weights are stored in the layout of this library: a convolution [in * kH * kW, out], a depthwise one [C, kH * kW],
where PyTorch has [out, in / groups, kH, kW].
"""
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(76)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'tests', 'MintPlayer.AI.ReinforcementLearning.Tests', 'Fixtures', 'conv_golden.json')


def flat(t):
    return [float(f'{v:.9g}') for v in t.detach().float().contiguous().flatten().tolist()]


def ours(name, t, depthwise):
    """The layout of this library."""
    if name.endswith('weight') and t.dim() == 4:
        return t.flatten(1) if depthwise else t.flatten(1).T
    return t


def conv_case(n, c_in, h, w, c_out, k, stride, pad, dilation, groups):
    layer = nn.Conv2d(c_in, c_out, k, stride, pad, dilation, groups)
    x = torch.randn(n, c_in, h, w, requires_grad=True)
    y = layer(x)
    seed = torch.randn_like(y)
    (y * seed).sum().backward()
    dw = groups > 1
    return dict(n=n, shape=[c_in, h, w, c_out, *k, *stride, *pad, *dilation], depthwise=dw, x=flat(x), weight=flat(ours('weight', layer.weight, dw)), bias=flat(layer.bias),
                seed=flat(seed), y=flat(y), dx=flat(x.grad), dweight=flat(ours('weight', layer.weight.grad, dw)), dbias=flat(layer.bias.grad))


def norm_case():
    n, c, h, w = 3, 4, 5, 6
    layer = nn.BatchNorm2d(c)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(c) + 1)
        layer.bias.copy_(torch.randn(c))
    steps = []
    for training in (True, True, False):
        layer.train(training)
        layer.zero_grad()
        x = (torch.randn(n, c, h, w) * 2 + 0.7).requires_grad_()
        y = layer(x)
        seed = torch.randn_like(y)
        (y * seed).sum().backward()
        steps.append(dict(training=training, x=flat(x), seed=flat(seed), y=flat(y), dx=flat(x.grad), dgamma=flat(layer.weight.grad), dbeta=flat(layer.bias.grad),
                          mean=flat(layer.running_mean), var=flat(layer.running_var)))
    return dict(n=n, channels=c, gamma=flat(layer.weight), beta=flat(layer.bias), steps=steps)


def bce_case():
    x = torch.cat([torch.randn(20) * 3, torch.tensor([0., 100., -100., 40.])]).reshape(2, 12).requires_grad_()
    y = torch.randint(0, 3, (2, 12)) / 2
    w = torch.rand(2, 12) * 9 + 1
    loss = F.binary_cross_entropy_with_logits(x, y, w)
    loss.backward()
    return dict(x=flat(x), y=flat(y), w=flat(w), loss=float(loss), dx=flat(x.grad))


class Block(nn.Module):
    def __init__(self, c, gap, wide):
        super().__init__()
        self.a = nn.Conv2d(c, c, (5, 5), padding=(2 * gap, 2), dilation=(gap, 1), groups=c)
        self.b = nn.Conv2d(c, c, (1, wide), padding=(0, wide // 2), groups=c)
        self.n = nn.BatchNorm2d(c)
        self.up = nn.Conv2d(c, 2 * c, 1)
        self.down = nn.Conv2d(2 * c, c, 1)

    def forward(self, x):
        return x + self.down(F.relu(self.up(self.n(self.a(x) + self.b(x)))))


class Net(nn.Module):
    """The network of Mintbeats, small."""
    def __init__(self, c, first, depth, keys, wide):
        super().__init__()
        self.norm = nn.BatchNorm2d(8)
        self.first = nn.Conv2d(8, first, (3, 5), padding=(1, 2))
        self.fn = nn.BatchNorm2d(first)
        self.keys = nn.Conv2d(first, c, (3, 9), stride=(1, 3), padding=(1, 3))
        self.place = nn.Parameter(torch.zeros(1, c, 1, keys))
        self.blocks = nn.ModuleList(Block(c, 1 << (i % 4), wide[i % 2]) for i in range(depth))
        self.out = nn.Conv2d(c, 14, 1)
        nn.init.constant_(self.out.bias, -4.0)

    def forward(self, x):
        y = self.keys(F.relu(self.fn(self.first(self.norm(x))))) + self.place
        for b in self.blocks:
            y = b(y)
        return self.out(F.relu(y))


def net_case(steps=3):
    n, c, first, depth, frames, bins, wide = 2, 6, 5, 4, 10, 24, (5, 9)
    net = Net(c, first, depth, bins // 3, wide)

    def state(tensors):
        return {k: flat(ours(k, v, '.a.' in k or '.b.' in k)) for k, v in tensors if 'num_batches' not in k}

    start = state(net.state_dict().items())
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    mean = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9), use_buffers=True)
    trace = []
    for s in range(steps):
        x = torch.randn(n, 8, frames, bins) * 1.5 - 0.5
        y = torch.randint(0, 3, (n, 14, frames, bins // 3)) / 2
        w = torch.rand_like(y) * 9 + 1
        lr = 2e-3 * (s + 1) / steps
        opt.param_groups[0]['lr'] = lr
        out = net(x)
        loss = F.binary_cross_entropy_with_logits(out, y, w)
        opt.zero_grad()
        loss.backward()
        grads = state((k, p.grad) for k, p in net.named_parameters())
        norm = float(nn.utils.clip_grad_norm_(net.parameters(), 0.5))
        opt.step()
        mean.update_parameters(net)
        trace.append(dict(x=flat(x), y=flat(y), w=flat(w), lr=lr, loss=float(loss), norm=norm, **(dict(out=flat(out), grads=grads) if s == 0 else {})))
    net.eval()
    x = torch.randn(n, 8, frames, bins)
    averaged = state((k[7:], v) for k, v in mean.state_dict().items() if k.startswith('module.'))
    return dict(n=n, channels=c, first=first, depth=depth, frames=frames, bins=bins, wide=wide, start=start, steps=trace, end=state(net.state_dict().items()), average=averaged,
                evalX=flat(x), evalY=flat(net(x)))


data = dict(
    torch=torch.__version__,
    convs=[
        conv_case(2, 3, 6, 9, 4, (3, 5), (1, 1), (1, 2), (1, 1), 1),
        conv_case(2, 2, 6, 12, 3, (3, 9), (1, 3), (1, 3), (1, 1), 1),
        conv_case(2, 2, 11, 8, 3, (3, 2), (2, 1), (2, 0), (2, 3), 1),
        conv_case(2, 3, 5, 4, 6, (1, 1), (1, 1), (0, 0), (1, 1), 1),
        conv_case(2, 3, 20, 7, 3, (5, 5), (1, 1), (16, 2), (8, 1), 3),
        conv_case(2, 3, 4, 10, 3, (1, 25), (1, 1), (0, 12), (1, 1), 3),
        conv_case(2, 3, 9, 11, 3, (3, 3), (2, 3), (1, 2), (1, 2), 3),
    ],
    norm=norm_case(), bce=bce_case(), net=net_case())
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', newline='\n') as f:
    json.dump(data, f, separators=(',', ':'))
print(round(os.path.getsize(OUT) / 1024), 'KB')
