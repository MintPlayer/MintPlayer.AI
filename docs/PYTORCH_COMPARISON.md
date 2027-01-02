# This library beside PyTorch

*Written on 2026-12-28, during M76, when the same network was trained in both, and brought up to date with M77 on 2026-12-29. Numbers
without another source are from [`prd/CONV_GRAPH_TRAINER_PRD.md`](prd/CONV_GRAPH_TRAINER_PRD.md) §10 and
[`prd/UNET_GRAPH_PRD.md`](prd/UNET_GRAPH_PRD.md) §10.*

**PyTorch is the better library, by a wide margin.** It was also the yardstick: the layers, the optimizer and the sound
front end here are tested against numbers that PyTorch produced. This library is the better *fit* for some things, and
those are the reason that it exists.

## Where PyTorch is better

| | PyTorch | This library |
|---|---|---|
| **Speed** (note network, batch 16, RTX 3060 Laptop) | 0.32 s per step in half precision, 0.40 s with TF32, 0.49 s in full 32 bits | 0.65 s as it comes. **With NVIDIA's libraries as an option about the same as PyTorch:** 0.37 s in half precision, 0.42 s with TF32, 0.49 s in 32 bits. All with a cool card; in a run of hours it slows down |
| **Memory** (the same step) | 2.2 GB in half precision, 3.7 GB in full | 1.9 GB and 3.7 GB for the intermediate results |
| **What trains on the GPU** | practically anything | networks of the operations that have kernels here, which now cover a U-Net and a network with attention in the shape of BS-RoFormer; `DeviceGraphTrainer` refuses others beforehand, and also what does not fit on the card |
| **Trust** | years of use by a huge number of people | a test suite of about 1,200 tests, one developer machine, and very few users |
| **Around it** | training on several GPUs, ready-made models, debugging tools | little of that, though a profile per kernel and half precision; several GPUs only play games side by side, while training uses one |

## Where this library fits better

- **All .NET.** Training and running need no Python and no install of gigabytes. (NVIDIA's libraries, for PyTorch's speed, are about
  one gigabyte. They are optional.)
- **One source for .NET and the browser.** Game rules, and for sound the front end, notes and score, are written once in
  Polyglot, so the two cannot drift apart.
- **Readable and changeable from top to bottom,** with the games, their training and the web demos in one place.
- **A stopped run of the note network continues exactly.** A test compares it to the last bit.

## What the scores say, and what they do not

With the *same weights*, both give the same scores, in every digit that was printed. That is the evidence that this
library calculates the network, the sound front end and the score correctly.

The network that was trained here reached the song scores of the PyTorch one in fewer steps. **That does not make this the
better library.** The learning rate followed another schedule, the practice examples were mixed with other random numbers,
and it was one run of each.

## "Vibe-coded"?

Much of this repository was written by an AI, so its worth depends on how it is checked. For the note network that was
against PyTorch, ONNX's own checker and evaluator, and the code of the existing app. That is a reason to trust it for this
network, not for everything that PyTorch can do.

## Which one to use

- **PyTorch** for quick experiments with new network designs, and when only the best network in the shortest time counts.
- **This library** to train and ship a chosen network within .NET and the browser, for the games, and to learn how it works.
- **Both:** ONNX carries the weights from one to the other, in both directions (`Core/Onnx/OnnxNetwork.cs`).
