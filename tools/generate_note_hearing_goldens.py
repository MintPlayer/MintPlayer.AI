"""What PyTorch makes of the sound front end (src/MintPlayer.NoteHearing/pg/front.pg), for the tests.

    python tools/generate_note_hearing_goldens.py

The filters are made up, because those of Basic Pitch are not in this repository; both sides make them, and the sound,
with the same formulas. The code after that is the front of the network that was trained in Python.
"""
import json, pathlib
import numpy as np, torch, torch.nn.functional as F

HOP, PER, TONES, BINS, FRAMES, WINDOW = 256, 36, 309, 264, 172, 43844
HARM = [-36, 0, 36, 57, 72, 84, 93, 101]


def filters():
    i, c = np.arange(256)[:, None], np.arange(PER)[None]
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * i / 256)
    turn = 2 * np.pi * i * (0.12 + 0.0065 * c)
    n = np.arange(256) - 127.5
    low = 0.5 * np.sinc(n / 2) * (0.5 + 0.5 * np.cos(np.pi * n / 128))
    scale = 0.05 + 0.001 * np.arange(TONES)
    return np.concatenate([(hann * np.cos(turn)).ravel(), (hann * np.sin(turn)).ravel(), low, scale]).astype(np.float32)


def sound():
    t = np.arange(WINDOW)
    return (0.4 * np.sin(t * 0.0627) + 0.2 * np.sin(t * 0.2071 + 1) * np.exp(-t / 9000) + 0.05 * np.sin(t * 1.37) + 0.01 * np.sin(t * t * 0.00003)).astype(np.float32)


def picture(w, x, tilt):
    n = 256 * PER
    k = torch.from_numpy(np.concatenate([w[:n].reshape(256, PER).T, w[n:2 * n].reshape(256, PER).T]))[:, None]
    low, scale = torch.from_numpy(w[2 * n:2 * n + 256].copy())[None, None], torch.from_numpy(w[2 * n + 256:].copy())
    out, part = [], torch.from_numpy(x)[None, None]
    for o in range(9):
        if o: part = F.conv1d(F.pad(part, (127, 127)), low, stride=2)
        y = F.conv1d(F.pad(part, (128, 128), mode='reflect'), k, stride=HOP >> o)[..., :FRAMES]
        out.insert(0, (y[:, :PER] ** 2 + y[:, PER:] ** 2)[:, max(0, (o + 1) * PER - TONES):])
    db = 10 * torch.log10(torch.cat(out, 1) * scale[None, :, None] ** 2 + 1e-10) + torch.from_numpy(tilt)[None, :, None]
    db = ((torch.clamp(db - db.amax(), min=-80) + 40) / 20).transpose(1, 2)
    stack = db.new_full((1, 8, FRAMES, BINS), -2.0)
    for h, s in enumerate(HARM):
        a, b = max(0, -s), min(BINS, TONES - s)
        stack[:, h, :, a:b] = db[:, :, s + a:s + b]
    return stack.numpy().ravel()


w, x = filters().astype(np.float64), sound().astype(np.float64)
tilt = 6 * np.sin(np.arange(TONES) * 0.05)
STEP = 97  # a prime, so that every harmonic, frame and tone has its turn
out = {'step': STEP}
for name, t in (('plain', np.zeros(TONES)), ('tilted', tilt)):
    p = picture(w, x, t)
    out[name] = [round(float(v), 6) for v in p[::STEP]]
    print(name, p.size, p.min(), p.max(), p.mean(), 'at the bottom', (p == -2).mean())
path = pathlib.Path(__file__).parent.parent / 'tests/MintPlayer.AI.ReinforcementLearning.Tests/Fixtures/sound_picture_golden.json'
path.write_text(json.dumps(out, separators=(',', ':')) + '\n', newline='\n')
print(path.stat().st_size, 'bytes')
