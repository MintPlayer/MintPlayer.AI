# This library beside PyTorch

*Written on 2026-12-28, during M76, when the same network was trained in both. Numbers without another source are from
[`prd/CONV_GRAPH_TRAINER_PRD.md`](prd/CONV_GRAPH_TRAINER_PRD.md) §10.*

**PyTorch is the better library, by a wide margin.** It was also the yardstick: the layers, the optimizer and the sound
front end here are tested against numbers that PyTorch produced. This library is the better *fit* for some things, and
those are the reason that it exists.

## Where PyTorch is better

| | PyTorch | This library |
|---|---|---|
| **Speed** (note network, batch 16, RTX 3060 Laptop) | about 0.29 s per step, in half precision | 0.65 s per step in full precision with a cool card; about 0.85 s in a run of hours, when the card slows down to stay cool |
| **What trains on the GPU** | practically anything | networks of the few operations that have kernels here; `DeviceGraphTrainer` refuses others beforehand |
| **Trust** | years of use by a huge number of people | a test suite of about 1,200 tests, one developer machine, and very few users |
| **Around it** | half precision, training on several GPUs, ready-made models, debugging tools | little of that; several GPUs only play games side by side, while training uses one |

## Where this library fits better

- **All .NET.** Training and running need no Python and no install of gigabytes.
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
