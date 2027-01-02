"""The network of `graph-bench attention` in PyTorch, for the time and memory of one training step on the same card.

    python tools/bench_attention_torch.py [half] [batch] [steps]

It has the sizes of AttentionNetShape.Large in the tests: 62 bands, 517 moments, 5 blocks along time and bands, 4 heads of 32, batch 4 unless given.
PyTorch keeps more than the 6 GB of a small card can hold at batch 4; Windows then gives it ordinary memory, and a step takes many seconds.
"""
import statistics, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

D, HEADS, SIZE, MOMENTS, BLOCKS, WIDE = 128, 4, 32, 517, 5, 4
BATCH, STEPS = ([int(a) for a in sys.argv[1:] if a.isdigit()] + [4, 12][sum(a.isdigit() for a in sys.argv[1:]):])[:2]
BANDS = [4 * s for s, n in ((2, 24), (4, 12), (12, 8), (24, 8), (48, 8), (128, 1), (129, 1)) for _ in range(n)]
half = 'half' in sys.argv


class Rms(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.gamma, self.size = nn.Parameter(torch.ones(size)), size

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.size ** 0.5 * self.gamma


def turns(places):
    angle = torch.arange(places).float()[:, None] * 10000 ** (-torch.arange(0, SIZE, 2).float() / SIZE)
    return angle.cos().cuda(), angle.sin().cuda()


def turned(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, places):
        super().__init__()
        self.norm, self.second = Rms(D), Rms(D)
        self.qkv, self.gate, self.back = nn.Linear(D, 3 * HEADS * SIZE, bias=False), nn.Linear(D, HEADS), nn.Linear(HEADS * SIZE, D, bias=False)
        self.widen, self.narrow = nn.Linear(D, WIDE * D), nn.Linear(WIDE * D, D)
        self.turns = turns(places)

    def forward(self, x):  # [rows, places, D]
        y = self.norm(x)
        q, k, v = self.qkv(y).unflatten(-1, (3, HEADS, SIZE)).permute(2, 0, 3, 1, 4)
        taken = F.scaled_dot_product_attention(turned(q, *self.turns).type_as(v), turned(k, *self.turns).type_as(v), v)
        taken = taken * self.gate(y).sigmoid().transpose(1, 2).unsqueeze(-1)
        x = x + self.back(taken.transpose(1, 2).flatten(-2))
        return x + self.narrow(F.gelu(self.widen(self.second(x))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.split = nn.ModuleList(Rms(s) for s in BANDS), nn.ModuleList(nn.Linear(s, D) for s in BANDS)
        self.blocks = nn.ModuleList(nn.ModuleList((Block(MOMENTS), Block(len(BANDS)))) for _ in range(BLOCKS))
        self.last = Rms(D)
        self.ends = nn.ModuleList(nn.Sequential(nn.Linear(D, WIDE * D), nn.Tanh(), nn.Linear(WIDE * D, 2 * s), nn.GLU(-1)) for s in BANDS)

    def forward(self, x):  # [N, moments, tones]
        n = len(x)
        x = torch.stack([layer(norm(p)) for norm, layer, p in zip(self.first, self.split, x.split(BANDS, -1))], 1)  # [N, bands, moments, D]
        for time_block, band_block in self.blocks:
            x = time_block(x.flatten(0, 1)).unflatten(0, (n, -1))
            x = band_block(x.transpose(1, 2).flatten(0, 1)).unflatten(0, (n, -1)).transpose(1, 2)
        return torch.cat([end(p) for end, p in zip(self.ends, self.last(x).unbind(1))], -1)


torch.manual_seed(1)
net = Net().cuda()
optimizer, scaler = torch.optim.AdamW(net.parameters(), 1e-4, fused=True), torch.amp.GradScaler(enabled=half)
x, target = torch.rand(BATCH, MOMENTS, sum(BANDS)).cuda(), torch.rand(BATCH, MOMENTS, sum(BANDS)).cuda()
times = []
for step in range(STEPS):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast('cuda', torch.float16, enabled=half):
        loss = (net(x) - target).abs().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    loss.item()
    times.append((time.perf_counter() - start) * 1000)
print(f'{sum(p.numel() for p in net.parameters()):,} weights, batch {BATCH}, {"16" if half else "32"} bits: {statistics.median(times[STEPS // 4:]):.0f} ms per step, '
      f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GB in use, {torch.cuda.max_memory_reserved() / 2**30:.2f} GB taken')
