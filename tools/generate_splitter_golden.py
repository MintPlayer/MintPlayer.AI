"""The small SplitterNet of the tests in PyTorch: weights, output, loss and gradients. Needs torch, on the CPU.

    python tools/generate_splitter_golden.py

The layers have the names and the order of Networks/SplitterNet.cs. A weight with more than one direction is written
turned, because this library has the inputs first.
"""
import json, os
import torch, torch.nn as nn, torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'MintPlayer.AI.ReinforcementLearning.Tests', 'Fixtures', 'splitter_golden.json')
C, LEVELS, H, W, PARTS, NECK, GROUPS, N = 4, 1, 8, 8, 2, 3, 2, 2


class Splitter(nn.Module):
    def __init__(self):
        super().__init__()
        ch, w = 2, W
        for i in range(LEVELS):
            c = C << i
            self.block(f'in{i}', nn.Conv2d(ch, c, 3, padding=1), c)
            self.block(f'down{i}', nn.Conv2d(c, 2 * c, 2, 2), 2 * c)
            ch, w = 2 * c, w // 2
        self.narrow = nn.Linear(w, NECK)
        self.block('wide', nn.Linear(NECK, w), ch)
        for i in reversed(range(LEVELS)):
            c = C << i
            self.block(f'up{i}', nn.ConvTranspose2d(2 * c, c, 2, 2), c)
            self.block(f'out{i}', nn.Conv2d(2 * c, c, 3, padding=1), c)
        self.tone, self.gate = nn.Conv2d(C, C, 1), nn.Conv2d(C, C, 1)
        for p in range(PARTS): setattr(self, f'part{p}', nn.Conv2d(C, 2, 1))

    def block(self, name, layer, c):
        setattr(self, name, layer)
        setattr(self, name + 'n', nn.GroupNorm(GROUPS, c))

    def run(self, name, x):
        return F.relu(getattr(self, name + 'n')(getattr(self, name)(x)))

    def forward(self, y, mix):
        skips = []
        for i in range(LEVELS):
            skips.append(self.run(f'in{i}', y))
            y = self.run(f'down{i}', skips[-1])
        y = y + self.run('wide', F.relu(self.narrow(y)))
        for i in reversed(range(LEVELS)): y = self.run(f'out{i}', torch.cat([self.run(f'up{i}', y), skips[i]], 1))
        y = torch.tanh(self.tone(y)) * torch.sigmoid(self.gate(y))
        return [torch.cat([s, s], 1) * mix for s in (torch.sigmoid(getattr(self, f'part{p}')(y)) for p in range(PARTS))]


def numbers(t):
    t = t.detach()
    return [float(f'{v:.9g}') for v in t.reshape(-1).tolist()]


def ours(t):
    return numbers(t.reshape(t.shape[0], -1).T if t.dim() > 1 else t)


torch.manual_seed(77)
net = Splitter()
with torch.no_grad():
    for name, p in net.named_parameters():
        if p.dim() == 1 and name.split('.')[0].endswith('n') and name != 'narrow.bias': p.add_(0.3 * torch.randn_like(p))  # not the plain 1 and 0
picture, mix = torch.randn(N, 2, H, W), torch.randn(N, 4, H, W)
parts = [torch.randn(N, 4, H, W) for _ in range(PARTS)]
weights = 1 + torch.rand(N, 4, H, W)
got = net(picture, mix)
loss = sum((weights * (g - p).abs()).mean() for g, p in zip(got, parts)) + 0.5 * (weights * (sum(got) - sum(parts)) ** 2).mean()
loss.backward()
golden = dict(n=N, inputs=[numbers(t) for t in (picture, mix, *parts, sum(parts), weights)], output=numbers(torch.cat(got, 1)), loss=loss.item(),
              weights={n: ours(p) for n, p in net.named_parameters()}, gradients={n: ours(p.grad) for n, p in net.named_parameters()})
with open(OUT, 'w', newline='\n') as f:
    json.dump(golden, f, separators=(',', ':'))
print(os.path.getsize(OUT), 'bytes', len(golden['weights']), 'weights', loss.item())
