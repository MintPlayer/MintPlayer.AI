"""ONNX between PyTorch and this library, for OnnxNetworkTests. Needs torch and onnx.

    python tools/onnx_goldens.py make           a small note network as PyTorch exports it, well and badly
    python tools/onnx_goldens.py check X.onnx   ONNX's own checker and evaluator on what C# wrote of the same network

The network is that of conv_golden.json (generate_conv_goldens.py), with the weights after its three steps.
"""
import json, os, sys, warnings
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings('ignore')
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'MintPlayer.AI.ReinforcementLearning.Tests', 'Fixtures')
G = json.load(open(os.path.join(FIXTURES, 'conv_golden.json')))['net']
x = np.array(G['evalX'], np.float32).reshape(G['n'], 8, G['frames'], G['bins'])

if sys.argv[1] == 'check':
    import onnx
    from onnx.reference import ReferenceEvaluator
    model = onnx.load(sys.argv[2])
    onnx.checker.check_model(model, full_check=True)
    print('checker: fine;', sorted({n.op_type for n in model.graph.node}), {p.key: p.value for p in model.metadata_props})
    if len(sys.argv) == 3:
        got = ReferenceEvaluator(model).run(None, {'input': x})[0]
        print('largest difference with PyTorch', float(np.abs(got.ravel() - np.array(G['evalY'], np.float32)).max()), 'of', float(np.abs(got).max()))
    sys.exit()


class Block(nn.Module):
    def __init__(self, c, gap, wide):
        super().__init__()
        self.a = nn.Conv2d(c, c, (5, 5), padding=(2 * gap, 2), dilation=(gap, 1), groups=c)
        self.b = nn.Conv2d(c, c, (1, wide), padding=(0, wide // 2), groups=c)
        self.n, self.up, self.down = nn.BatchNorm2d(c), nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, c, 1)

    def forward(self, x): return x + self.down(F.relu(self.up(self.n(self.a(x) + self.b(x)))))


class Net(nn.Module):
    def __init__(self, c, first, depth, keys, wide):
        super().__init__()
        self.norm, self.first, self.fn = nn.BatchNorm2d(8), nn.Conv2d(8, first, (3, 5), padding=(1, 2)), nn.BatchNorm2d(first)
        self.keys = nn.Conv2d(first, c, (3, 9), stride=(1, 3), padding=(1, 3))
        self.place = nn.Parameter(torch.zeros(1, c, 1, keys))
        self.blocks = nn.ModuleList(Block(c, 1 << (i % 4), wide[i % 2]) for i in range(depth))
        self.out = nn.Conv2d(c, 14, 1)

    def forward(self, x):
        y = self.keys(F.relu(self.fn(self.first(self.norm(x))))) + self.place
        for b in self.blocks: y = b(y)
        return self.out(F.relu(y))


net = Net(G['channels'], G['first'], G['depth'], G['bins'] // 3, G['wide'])
state = net.state_dict()
for name, values in G['end'].items():
    v, shape = torch.tensor(values), state[name].shape
    if len(shape) == 4 and name != 'place' and '.a.' not in name and '.b.' not in name: v = v.reshape(-1, shape[0]).T
    state[name] = v.reshape(shape)
for i in range(3): state[f'blocks.{i}.n.bias'] = torch.zeros(G['channels'])  # equal numbers, which the exporter keeps once
net.load_state_dict(state)
net.eval()
with torch.no_grad(): y = net(torch.from_numpy(x))
json.dump([float(f'{v:.7g}') for v in y.ravel().tolist()], open(os.path.join(FIXTURES, 'note_net_pytorch.json'), 'w', newline='\n'), separators=(',', ':'))
common = dict(dynamo=False, opset_version=17, input_names=['input'], output_names=['output'])
torch.onnx.export(net, (torch.from_numpy(x),), os.path.join(FIXTURES, 'note_net_pytorch.onnx'), training=torch.onnx.TrainingMode.PRESERVE, do_constant_folding=False, **common)
torch.onnx.export(net, (torch.from_numpy(x),), os.path.join(FIXTURES, 'note_net_pytorch_fused.onnx'), **common)
import onnx
for n in ('note_net_pytorch', 'note_net_pytorch_fused'):
    m = onnx.load(os.path.join(FIXTURES, n + '.onnx'))
    print(n, os.path.getsize(os.path.join(FIXTURES, n + '.onnx')), 'bytes', len(m.graph.initializer), 'initializers', [(k.input[0], k.output[0]) for k in m.graph.node if k.op_type == 'Identity'])
