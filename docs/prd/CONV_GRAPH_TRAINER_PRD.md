# PRD: convolution layers for a sound network, and training any network on the GPU (M76)

*2026-12-28 · issues [#69](https://github.com/MintPlayer/MintPlayer.AI/issues/69),
[#70](https://github.com/MintPlayer/MintPlayer.AI/issues/70) and
[#73](https://github.com/MintPlayer/MintPlayer.AI/issues/73), delivered in **one pull request** ·
branch `m76-conv-ops-graph-trainer` · investigated by a three-agent sweep*

**Status: planned. Nothing here has been built or measured yet.** Numbers marked *(est.)* are calculated
from the code and the layer sizes. The spikes in §6 replace them with measurements.

## 1. Summary

- **#69** adds the missing layers to the CPU autograd. That is the correctness reference, not the way to
  train this network: one step at batch 16 would hold about 17 GB of memory *(est.)*.
- **#70** records the network from that same autograd and compiles the recording into a fixed plan of
  kernels and buffers on the card. This is direction 2 of the issue. Spike S4 confirms or rejects it.
- **The chess and cube trainers do not change.**
- **Memory decides the kernel design.** Keeping every intermediate result takes about 16 GB *(est.)*. With
  buffer reuse, and without im2col for the 1x1 and depthwise layers, about 3.7 GB *(est.)*. The card has 6.

## 2. The reference network

The issue's table is a summary. The PyTorch script is the definition, and it lives only in a temporary
folder of another session, so what matters is written down here.

Input `[16, 8, 172, 264]` (batch, channels, time, pitch); output `[16, 14, 172, 88]`; 312,022 parameters.

```
BatchNorm(8)                                             <- not in the issue's table
Conv 8->24   3x5  pad (1,2)            BatchNorm  ReLU
Conv 24->80  3x9  stride (1,3) pad (1,3)
+ place [80,1,88], starts at zero
8 x block:   x + down(ReLU(up(BatchNorm(a(x) + b(x)))))
    a    depthwise 5x5, dilation (d,1), pad (2d,2), d = 1,2,4,8,1,2,4,8
    b    depthwise 1x25 or 1x49 in turn, pad (0,12) or (0,24)
    up   1x1 80->160;   down  1x1 160->80
ReLU                                                     <- not in the issue's table
Conv 80->14  1x1, bias starts at -4
```

- **Every convolution has a bias**, also those in front of a BatchNorm. There is no ReLU directly after the
  block's BatchNorm, and none after the residual addition.
- **Initial weights:** the PyTorch default, uniform within ±1/√fan_in for weights and biases.
- **Loss:** targets may be 0.5. Element weight `w` is `1+9y` for the 7 onset channels and `1+4y` for the 7
  frame channels. The mean per channel is weighted by shares `[4,1,1,1,1,1,1]` twice, divided by 20, times 10.
  This equals an ordinary mean over all elements with weight `7 · share · w`. **So #69's operator, a weight
  per element, is enough; no per-channel reduction is needed.**
- **Optimizer:** AdamW, lr 2e-3, weight decay 1e-2 on every parameter, betas 0.9/0.999, eps 1e-8; gradient
  clipping at a global norm of 1.0.
- **Learning rate:** 500 warm-up steps, then a cosine. It changes every step, so it is an argument of the step.
- **Running average:** decay 0.999, **including BatchNorm's running statistics**; the first update copies.
- **Measured in PyTorch** (RTX 3060 Laptop, half precision, batch 16): 3.2 steps/s and 2.23 GB peak in a
  synthetic check; about 0.41 s per step in a real run.

### Where the multiplications are *(est.)*

4.63 thousand million per example, which confirms the issue: 1x1 layers 67%, the 3x9 layer 17%, depthwise
13%, the rest 3%. The issue says "nearly all" are in the 1x1 layers. It is two thirds, so **the 3x9 and the
depthwise kernels matter too.**

## 3. What the code says today

| Finding | Where | Consequence |
|---|---|---|
| A result tensor keeps its parents and an **opaque closure**: no operation name, no attributes | `Tensor.cs:125` `MakeResult` | A recorder needs a descriptor per operation (§5.1) |
| **No test pins the output of `Conv2D` or the chess net.** Parity tests have tolerances of 2e-3 to 5e-3 | `ChessNetParityTests.cs:78`, `IlgpuBackendTests.cs:240,266` | "Exactly what it gives now" is unguarded. Write the guard first (M76.0) |
| The chess heads are 1x1 convolutions | `ConvResidualPolicyValueNet` | An automatic 1x1 shortcut inside `Conv2D` could change trained chess weights with CI green. **1x1 is a separate operation** |
| Modules have no train/eval mode and no place for untrained state | `Modules.cs:6` | BatchNorm needs both (§4.2) |
| Resident im2col takes a square kernel, one padding, stride 1 | `IlgpuBackend.cs:547,582` | New kernels for the general case |
| The GPU conv trainer computes its loss **on the host** and downloads the clipping norm every step | `DeviceConvResidualTrainer.cs:280` | "Only the loss comes out" is new ground |
| `exp`/`tanh` are deliberately kept off the device: they do not compile for CUDA without ILGPU.Algorithms | `GPU_RESIDENT_CONV_TRAINER_PRD.md:38,130` | The BCE loss needs `exp` and `log`. Spike S1, question Q1 |
| Parity tolerance is `rel · (1 + abs(g))`, 5e-3 for conv gradients | `IlgpuBackendTests.cs:295` | A gradient smaller than that passes **even if the device returns zero**. New tests use a relative norm (§7) |
| Coverlet breaks kernel compilation; only `*IlgpuBackend*` is excluded | `coverlet.runsettings` | New kernels go in a `partial` file of `IlgpuBackend`, not in a new class |
| ILGPU 1.5.3 is the newest release. It allocates synchronously, without a pool | NuGet; ILGPU source | Allocate once and slice (§5.3) |

The "24 times as fast" in #70 compares the resident trainer with the older GPU path that copied for each
operation, not with the CPU. It says nothing about this network.

## 4. Design, part 1: the layers (#69)

All in `Core/Numerics` and `Core/Nn`. Images stay rank 2, `[N, C·H·W]`, as `Conv2D` has them.

### 4.1 Operations

| Operation | Notes |
|---|---|
| `Conv2D(…, Conv2DShape)` | Stride, padding and dilation per direction. The old overload stays and must stay **bitwise equal**. Size computations become `checked`: `m·kk` silently overflows an int for the 3x9 layer from batch 219 |
| `DepthwiseConv2D` | A direct loop, weight `[C, kH·kW]`. Through im2col a 1x49 layer would need 3.8 GB |
| `Conv1x1` | A separate operation, no im2col |
| `BatchNorm2D` | See §4.2 |
| `AddChannelBias` | `[C,1,W]` onto `[N,C,H,W]`, gradient summed over N and H. The issue suggests a repeated parameter would do, but the library has no repeat operation either |
| `BceWithLogits(logits, targets, weights)` | Stable form; mean over the number of elements, not over the sum of the weights |

### 4.2 BatchNorm

Follow PyTorch: normalise with the biased variance, update the running variance with the **unbiased** one,
`running = 0.9·running + 0.1·batch`, eps 1e-5, start at mean 0 and variance 1.

- **Running statistics do not go into `Parameters()`.** That list decides checkpoint layout and the number of
  Adam moments, and the GPU trainers walk it by position. They get an `IHasBuffers` interface with
  `Buffers()`, which only new code asks for.
- **Mode:** a `Training` property on the module, like `NoisyLinear.NoiseEnabled`. `IModule` does not change.

### 4.3 Optimizer and running average

- **`AdamW` is a class of its own**, with its own checkpoint kind, so `Adam` and its version 1 files stay as
  they are. Order: weight decay on the parameter first, then the Adam step.
- **`WeightAverage`** covers `Parameters()` and `Buffers()`; the first update copies.
- `ClipGradNorm` already matches PyTorch, epsilon included.

### 4.4 The sound front end (#73)

From 43,844 samples to `[8, 172, 264]`. The steps are written out in #73; the reference is `Front` and the first
lines of `Net.forward` in the PyTorch script.

- **Preparation of data, not a layer.** Nothing in it is trained, so it stays outside the autograd and the graph, and
  runs on the CPU in parallel over the batch. It costs about 40 million multiplications per example, under 1% of the
  network *(est.)*.
- The filters and scales are an **argument**; the class does not know where they come from.
- **Not the same as `net.ts` in Spark:** that one scales between the softest and the loudest value, as Basic Pitch
  does. The new network clamps at 80 dB below the loudest. The new network's way is the one to follow.
- The optional offset per tone goes in before the loudest value is taken.

## 5. Design, part 2: the recorded graph (#70)

### 5.1 Recording

`MakeResult` gets an optional descriptor: the kind of operation and its attributes. `Tensor` exposes it with
its parents, read-only. No arithmetic changes, and an operation without a descriptor works as before.

- **Record at batch 1 and compile for batch 16.** Recording runs the operations on the CPU, and at 16 that
  would take many gigabytes. Only tensors that come from a declared input carry the batch dimension.
- The scale of the mean in the loss follows from the compiled batch, not from the recorded one.
- **An operation that is not supported fails when compiling**, with its name. It never falls back silently.

### 5.2 Compiling

`DeviceGraphTrainer.Compile(loss, inputs, parameters, buffers, batch, options)`:

1. Sort the graph in the order `Backward()` uses.
2. Emit forward steps, backward steps, clipping, AdamW and the running average.
3. Determine when each buffer is first and last used, and give it a place in one large allocation.

`Step(batchInputs, learningRate)` uploads the batch, runs the plan and returns the loss. The clipping factor is
computed and applied on the card. Reading the loss is optional per step, because a read waits for the card.

### 5.3 Memory

One allocation, cut into aligned slices. ILGPU's `Cast` silently truncates a misaligned offset, so the planner
asserts alignment. With `X = 16·172·88·80` floats = 77.5 MB:

| | Per block | Whole network *(est.)* |
|---|---|---|
| Keep everything, with gradients and im2col copies | 10X, doubled | about 16 GB |
| Keep only what the backward pass reads | 5X | 3.1 + 0.24 stem and head + 0.4 live gradients = **about 3.7 GB** |

The compiler reports its peak **before** it allocates, and a test holds it below a limit.

### 5.4 Kernels

- **1x1:** the existing GEMM with strides over NCHW, one launch per example. No copy.
- **Its weight gradient is the main speed risk.** The 80x160 result fills only 6 work groups, about 800 threads,
  each summing 242,176 rows *(est.)*. It needs a sum in parts, then a sum of the parts. The bias gradient has the
  same problem.
- **Depthwise:** a direct kernel, forward and both gradients.
- **3x9 and 3x5:** general im2col in slices of the batch, or a direct kernel. S3 decides.
- **New besides those:** BatchNorm, BCE, channel bias, AdamW, running average.
- New kernels are compiled on first use, so that the games do not start more slowly.

### 5.5 Stopping and continuing

One checkpoint with weights, BatchNorm statistics, both Adam moments, the **step count**, and the running
average with its own count, plus a signature of the graph so that a checkpoint of another network is refused.
The caller keeps its own data position and its place in the learning-rate schedule.

## 6. Spikes

Run them in this order, before M76.4. Throwaway code stays out of the pull request; results are recorded in §10.
**S1 to S4 need the card to themselves.** On 2026-12-28 a Mintbeats training run in another session was using it
(3.3 of 6 GB free), so they wait until the owner says that it is free. Timings next to another run would be
worthless anyway. S5, M76.0 to M76.3 and all CI tests need no card and can go first.

| | Question | Method | Decides |
|---|---|---|---|
| **S1** | Do `exp` and `log` compile and run on CUDA with ILGPU 1.5.3? | One BCE kernel with ILGPU.Algorithms, over the whole range of inputs, against .NET; the loss on the host (13.6 MB each way) for comparison | Whether D7 holds |
| **S2** | How fast is a 1x1 layer, and its weight gradient above all? | 80→160 at batch 16: today's GEMM against the sum in parts | The kernel for 67% of the work |
| **S3** | How fast are depthwise 5x5 (dilation 8) and 1x49, and the 3x9 layer? | Direct kernels; for 3x9 also im2col in slices | The other 30% |
| **S4** | **The trial #70 asks for:** one block both ways | *Recorded plan:* reused slices. *Device tensor:* the same kernels, a new buffer per operation, everything kept until the backward pass ends. This imitates F.1 without rewriting `Tensor`. Measure step time and peak memory | Direction 1 or 2; recorded at F.1 in `OPTIMIZATIONS.md` |
| **S5** | Does the memory estimate hold? | The planner's arithmetic on the full network, without a card | Whether half precision is needed at all |
| **S6** | *Only if S5 is above 5 GB, or if time is left:* does `Half` work in ILGPU kernels? | The 1x1 kernel in half precision, with loss scaling in mind | The optional item of #70 |

**When to stop and ask.** A lower bound: forward and backward are about 222 thousand million multiplications, or
about 0.22 s per step at the 2 TFLOP/s measured for the GEMM. **If S2 and S3 together predict more than 5 s per
step** (D8), stop after #69 and discuss with the owner before building the compiler. Measure again as soon as one
whole block trains, with the same limit.

## 7. Tests

- **Finite differences** for every operation, as in `GradCheckTests`. BatchNorm in both modes.
- **PyTorch fixtures:** small JSON files made by a new `tools/generate_conv_goldens.py` (CPU PyTorch is enough).
  Output, all gradients, BatchNorm statistics after two steps, three AdamW steps, and the running average. The
  script converts weight layouts: PyTorch has `[out, in/groups, kH, kW]`, ours is `[in·kH·kW, out]`.
- **`Conv2D` unchanged:** a frozen copy of today's code in the test project, compared **bitwise** for the output
  and all three gradients, on the shapes the chess net uses. Stored bytes would not do, because they differ
  between platforms.
- **Graph against autograd**, on ILGPU's CPU accelerator in CI: a small version of the whole network (all layer
  types, all dilations). Compare per parameter `‖g_device − g_cpu‖ / ‖g_cpu‖`, plus an absolute limit for
  gradients that really are zero. Compile at another batch size than the recording.
- **Buffer reuse:** the same step with and without reuse gives identical results. This finds overlapping slices.
- **Continuing:** 2N steps equal N steps, save, load, N steps.
- **Not covered by CI:** the CPU accelerator allows small work groups only, so the 16x16 GEMM path never runs there.
  The Bench tool therefore gets a parity check to run by hand on a real card.

As usual here: type-check and targeted tests along the way, the full suite once at the end.

## 8. Milestones

| | Content | Issue |
|---|---|---|
| **S1–S6** | Spikes; results in §10, the choice at F.1. Needed before M76.4, as soon as the card is free | #70 |
| **M76.0** | The bitwise guard on `Conv2D`, **before** touching it | #69 |
| **M76.1** | Operations of §4.1 and §4.2, finite differences, PyTorch fixtures | #69 |
| **M76.2** | `AdamW`, `WeightAverage`, their checkpoints | #69 |
| **M76.2b** | The sound front end (§4.4), with PyTorch fixtures: a tone, noise, silence, with and without offset | #73 |
| **M76.3** | Operation descriptors and the recorder | #70 |
| **M76.4** | Kernels, lifetimes and slices, `DeviceGraphTrainer` | #70 |
| **M76.5** | Save and continue | #70 |
| **M76.6** | ONNX: write and read (D3), checked with ONNX's own checker and against PyTorch | #69 |
| **M76.7** | Windows, notes and scoring in Polyglot, next to the front end (D5) | #73 |
| **M76.8** | Reading and mixing clips, the Mintbeats campaign in the Lab tool (D1, D2) | #70 |
| **M76.9** | The full network on the 3060: step time, memory, and the loss of a short run beside PyTorch; docs (`ARCHITECTURE.md`, `OPTIMIZATIONS.md`, `PLAN.md`, `PRD.md` §3) | all |
| **M76.10** | The note hearing library, its training, its tools and its tests moved to MintPlayer.Spark, `libs/music/note-hearing` (D6). Only the network stays here, as the example of the library's tests | #73 |

## 9. Scope

**Out:**

- Composing the clips and playing them through the instrument bank (D2).
- Comparing results with PyTorch training, which #69 calls a separate issue.
- Moving the chess and cube trainers to the new way, and fixing P.2 for them.
- Several GPUs; running the network in a browser.

### Decisions of the owner (2026-12-28)

These go before anything above that says otherwise.

| | Decision |
|---|---|
| **D1. Finished when** | Mintbeats really trains in C#: practice material, a campaign in the Lab tool, export for the browser. Python leads for now; in the end C# must be able to do the same. So a changed network must cost a new definition, not new kernels. The full comparison with PyTorch stays in #71 |
| **D2. Practice material** | C# reads the finished clips (`.pcm` and `.json`) and does the mixing itself: levels, sliding pitch, room, distortion, noise, tilt, targets. Making the clips stays in Node. Each set of clips gets a description with a version, and an unknown version is refused |
| **D3. Exchange** | **ONNX**, read and written from C#, between Python, C# and the browser. This changes the non-goal "ONNX export" of `PRD.md` §3 |
| **D4. Checkpoints** | `.ckpt` stays, for stopping and continuing and for the games. Mintbeats writes both at the same save, each with the step count |
| **D5. Score** | The full score in C#. The code is written **once, in Polyglot**: front end, windows, notes, scoring |
| **D6. Where that code lives** | First here, in a project without ties to the rest, checked against Python and against today's `notes.ts` and `score.ts`. Once correct, it moves to Spark as a published package, and this pull request switches to the package before it is merged. **Changed by the owner on 2026-12-28:** the training and its tests move along, so nothing here needs that package and nothing waits for it. Spark uses the packages of this repository instead |
| **D7. Loss on the card** | With **ILGPU.Algorithms**, pinned to the version of ILGPU. The chess and cube parity tests must pass with it switched on. The fallback is the loss on the host |
| **D8. When to stop** | A predicted or measured step above **5 s** (about 14 hours for 10,400 steps) |
| **D9. Half precision** | Only if memory runs short |

**Measured for D3** (PyTorch 2.9.1, a small copy of the network, CPU): exported in evaluation mode with
`training=PRESERVE` and without constant folding, one file holds the unfused network in a form that can run; every
number comes back bit for bit, and the output differs by at most 2.1e-7. Two traps, each of which needs a test:
the ordinary evaluation export **merges the first convolution with its BatchNorm**, so refuse such a file for
training; and tensors with equal values are stored once behind an `Identity`, so the reader must follow those.

## 10. Results of the spikes

All on the owner's RTX 3060 Laptop (6 GB), batch 16, with nothing else on the card, 2026-12-28.

| | Result | So |
|---|---|---|
| **S1** | `exp` and `log` of ILGPU.Algorithms run on CUDA. A million values up to ±1e30: the loss is off by 1.5e-6, its gradient by 1.4e-7, nothing is infinite. 0.27 ms for a batch on the card, 37.9 ms on the host | D7 holds |
| **S2** | 1x1, 80→160: 2.7 ms forward, 3.6 ms for the input gradient, 4.0 ms for the weight gradient, when that is summed in 176 parts (6.6 ms with 16, 4.7 with 688). Work groups of 80x64 are up to twice as fast as 64x64 | About 165 ms per step |
| **S3** | Direct kernels: 3.3 to 3.7 ms for 5x5 with gaps of 8, 4.5 to 5.0 ms for 1x49 | About 175 ms per step. The prediction for all was 0.5 s, so the compiler was built |
| **S4** | One block: **1,004 MB when buffers are given out again, 2,292 MB when each result has its own**, at the same 264 ms per step. The outcome is equal to the last bit | A recorded plan. A tensor on the device would need the second number for a whole network, see S5 |
| **S5** | The whole network: **3,716 MB** against 12,595 MB. The estimate was 3.7 GB | It fits in 6 GB, and only this way. Half precision is not needed (D9), so S6 was not run |

**The whole training step** first took 981 ms. A profile per kernel showed two that were slow for no good reason:

- Sums over an image gave each thread a row of its own to read. Neighbouring threads now read neighbouring numbers:
  312 → 32 ms for bias gradients, normalization and statistics together.
- The depthwise input gradient tested at each output whether a stride had skipped it, also without a stride:
  148 → 60 ms.

It now takes **648 ms** in the bench and 660 ms in the campaign, of which 1% is waiting for examples. PyTorch takes
about 290 ms, in half precision and with cuDNN's kernels. Most of what is left is the 3x5 and 3x9 convolutions and
their gradients (about 130 ms) and the 1x1 layers (about 200 ms).

**The same weights give the same scores.** The network that PyTorch trained for 13,775 steps, put in the C# campaign,
scores 86.1 (50 ms) and 87.0 (100 ms) on the unseen clips and 62.1 and 64.0 on the twelve songs: in every digit
what the Python and TypeScript scripts gave. On examples that C# mixed, its loss is 0.243, against 0.25 to 0.26 there.
So the front end, the network, the mixing, the notes and the score agree from start to end. One trap on the way:
matrix convolutions have their weights as `[inputs, outputs]` here and the other way round in PyTorch and ONNX.

## 11. Results of the training

A new network, trained from nothing with the C# campaign on the same card, 2026-12-28: 25,000 steps of 16 examples,
0.81 to 0.88 s per step. The table gives the F score within 50 ms / within 100 ms. "Basic Pitch" is
the network the app uses now. The PyTorch network had 13,775 steps, so that column says that the C# trainer reaches the
same level, not that it learns better.

| Test set | Basic Pitch | PyTorch, 13,775 steps | **C#, 25,000 steps** |
|---|---|---|---|
| Practice clips kept apart | 52.4 / 59.9 | 86.1 / 87.0 | **86.5 / 87.5** |
| Twelve songs | 47.5 / 53.4 | 62.1 / 64.0 | **63.7 / 65.2** |
| Guitar, melody | **84.4 / 86.4** | 75.9 / 78.6 | 76.6 / 79.5 |
| Guitar, chords | 74.0 / 75.1 | **78.3 / 80.5** | 77.4 / 79.8 |
| Singing | 62.8 / 71.0 | 71.1 / 79.7 | **71.4 / 79.8** |
| Control: recordings scored against the wrong notes | | | 4.5 / 8.0 |

- **It finds notes in recordings it never trained on**, and the control shows that the score does not come by chance.
- **It is worse than Basic Pitch on guitar melodies.** What it reports there is right (92% within 50 ms), but it finds
  only 66% of the notes. At step 6,860 this set scored 81.0 / 83.7, so longer training made it worse here.
- **The scores stopped rising around step 20,000.** More steps of the same kind will not help much.
- The twelve songs and the kept-apart clips were scored during the training as well. No step was picked by those
  scores: this is the network after the last step.
- The network is saved as `.ckpt` and as ONNX. ONNX's own checker accepts the file.
