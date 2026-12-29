# PRD: everything a U-Net needs to train on the card (M77)

*2026-12-29 · issues [#75](https://github.com/MintPlayer/MintPlayer.AI/issues/75) to
[#83](https://github.com/MintPlayer/MintPlayer.AI/issues/83), delivered in **one pull request** ·
branch `m77-unet-device-graph` · investigated by a three-agent sweep · builds on
[`CONV_GRAPH_TRAINER_PRD.md`](CONV_GRAPH_TRAINER_PRD.md) (M76)*

**Status: built; what was measured is in §10.** Numbers marked *(est.)* are calculated. The spikes
in §6 replace them with measurements. Findings come from reading the code; what was not checked says so.

## 1. Summary

Mintbeats will train a network that splits music into voice, bass, drums and the rest. The network is a U-Net whose
answer is a mask. The nine issues are what this library lacks for that
(#83 was added while the plan was discussed):

| Issue | What | Size | Depends on |
|---|---|---|---|
| #75 | `ConcatChannels` | small | |
| #76 | `ConvTranspose2D` | medium | |
| #77 | `WidthLinear`: connects all frequencies of one moment | medium | |
| #78 | `Mul`, `Sigmoid`, `Tanh` | small | |
| #79 | L1 and squared loss, weighted sum of losses | medium | |
| #80 | `GroupNorm` | medium | |
| #81 | Gradients of several small batches in one step | small | #80 to be useful |
| #83 | Several inputs in ONNX and in `CreateForward` | small | #75, #78 |
| #82 | Profile; NVIDIA's libraries, half precision | large | all the others, for the U-Net profile |

- **Every operation goes through the same five places** (§4.1). The work is mostly repetition of a known pattern.
- **#82 is the only real risk.** The aim is PyTorch's speed. Its fast kernels are NVIDIA's closed libraries, which C# can
  call too (§4.10). The measurements are always delivered; each way is built only if S7 shows that it pays (D1).
- **The note network must give exactly what it gives now**, to the last bit, on the same machine (§7).

## 2. The network that proves it

The issues ask for several "small U-Nets". There will be **one**, `SplitterNet`, next to `NoteNet` in the test project.
It uses every new operation, and its full-size version serves the profile (S6) and the memory plan (S5).

```
picture [N, 2, H, W]                                    loudness, left and right: what the network reads
mix     [N, 4, H, W]                                    plain spectrum, re L, re R, im L, im R: what is masked

Conv 2->C  3x3                     GroupNorm  ReLU  --------------.  skip
Conv C->2C 2x2 stride 2            GroupNorm  ReLU                |
x + WidthLinear(W/2 -> B -> W/2)   GroupNorm  ReLU                |
ConvTranspose 2C->C 2x2 stride 2   GroupNorm  ReLU                |
ConcatChannels(up, skip)  2C  <-----------------------------------'
Conv 2C->C 3x3                     GroupNorm  Tanh  *  Sigmoid gate     Mul of two results
per part p:  s = Sigmoid(Conv1x1 C->2)                                  a share for left and right
             part = ConcatChannels(s, s) * mix                          Mul with an input
output = the parts together, 4 per part                                 ConcatChannels
loss = sum of L1(part p) + factor * SquaredLoss(sum of the parts)
```

**One head per part, on purpose.** The error for the sum of all parts needs that sum inside the graph. No issue asks for
an operation that cuts channels apart, so with all parts in one result it could not be formed. Separate heads need only
`Add`. For ONNX, which has one output here, `ConcatChannels` puts the parts together at the end.

**The share is repeated, not the mix.** A share counts for the real and the imaginary number of its spot. #83 proposes to
repeat the mix with `ConcatChannels` as well, for all parts at once. **That does not work today:** an operation on inputs
alone is not recorded (`Tensor.cs`, `MakeResult`), so the graph and the ONNX writer would refuse its result. With one head
per part, only the share has to be repeated, and that comes from the network.

Full size for the measurements: H = 256, W = 512, batch 4. C and the depth follow from S5.

## 3. What the code says today

G = `IlgpuBackend.Graph.cs`, D = `DeviceGraph.cs`, T = `DeviceGraphTrainer.cs`.

| Finding | Where | Consequence |
|---|---|---|
| **The hint of #76 is right except for the bias.** `ConvInputLayout` never adds one; `ConvForwardLayout` always does | G:119, G:70 | As forward pass the first lacks the bias. As input gradient the second would add a wrong one and may read past its end. Both need a switch |
| **The hint of #77 is right except for the bias.** `StridedLayout` fits all three products, but its bias is per row and this one is per column | G:41 | The bias is a step of its own (§4.4) |
| `NormBackward` uses one index for gamma and for the variance | G:384 | Not usable for GroupNorm as it is: there gamma is per channel and the variance per example and group (§4.6) |
| `RowsOf` divides a sum depending on the batch size | D:445 | Rounding would differ between batch sizes. GroupNorm must not use it that way, because #80 asks that an example does not depend on its batch |
| A loss writes its gradient with `_grads[x] = …`, not with `Give` | D:247 | **With two losses on one prediction the second would silently erase the first** |
| A loss must be the root, and there is one `Loss` slot | D:236, D:70, T:117 | §4.7 |
| `Allocate` refuses a result that does not divide by the recorded batch | D:90 | A sum of losses has length 1 and must not go through it when recorded with a larger batch |
| `Forward` releases only `Parents[0]`; operations with two data inputs release the other themselves | D:314, D:257 | `Mul` and `ConcatChannels` must do the same |
| Gradients are overwritten, never cleared, and a parameter is used in one place | G:226, D:212 | The sum of #81 needs its own buffer, as the issue suspected |
| An operation on inputs alone is not recorded | `Tensor.cs:134` | `Mul(x, y)` of two inputs is refused by the graph. Correct, but the message should say why |
| ONNX: sizes come from the first parent; one node per operation; numbers are floats only; one input, one output | `OnnxNetwork.cs:84-90,140-148` | §4.8, §4.11 |
| **The graph on the card takes several inputs already**; only `CreateForward` and `DeviceGraphForward.Run` pass on one | D:39, T:171, T:209 | #83 is small |
| In ONNX `Node`, an operation without a case is written as **`Add`** | `OnnxNetwork.cs:121` | Becomes an exception |
| The switches of `UnaryOp` have no default | `IComputeBackend.cs:229-248` | A forgotten case would silently do nothing. They get a default that throws |
| The names `t{values.Count}` in a file are fixed by a byte-for-byte test | `OnnxNetworkTests.cs:39` | Extra nodes and values get names derived from their tensor, without counting along |
| Two tests use `Tanh` as **the** operation that is refused | `OnnxNetworkTests.cs:93`, `DeviceGraphTrainerTests` | They change to one that stays refused (`Square`) |
| **Nothing here runs an ONNX file.** `Read` reads weights; evaluation is a Python script made for the note network, not run in CI | `tools/onnx_goldens.py` | "The same output from its ONNX file" (#75, #76, #77) cannot be tested today. S1, D2 |
| CI runs the graph on ILGPU's CPU accelerator, never on a card | `DeviceGraphTrainerTests.cs:16` | "The card matches the CPU" is checked by hand with `MINTPLAYER_TEST_GPU=1` |
| **The bench and the training of the note network moved to MintPlayer.Spark** | `libs/music/note-hearing/MintPlayer.NoteHearing.Training` | #82's "same loss after 500 steps" cannot run from this repository alone (D3) |

## 4. Design

### 4.1 The five places of an operation

1. **CPU:** the method on `Tensor` with its gradient, in `TensorImageOps.cs` (or `TensorOps.cs` for `Mul`).
2. **Description:** a `sealed record … : TensorOp`, given to `MakeResult`.
3. **Card:** `Count` (who reads what, until when), `Forward` and `Backward` in `DeviceGraph`, kernels in the partial
   `IlgpuBackend`, because coverage skips only that class.
4. **ONNX:** weights and their names, the size of the result, the node or nodes.
5. **Tests:** finite differences, a PyTorch fixture where asked, graph against autograd, ONNX.

A layer is added where there are weights: `ConvTranspose2DLayer`, `WidthLinearLayer`, `GroupNorm`.

### 4.2 `ConcatChannels` (#75)

`ConcatOp(ChannelsA, ChannelsB, Height, Width)`. One new kernel copies a block per example from one spacing to another.
It runs twice forward and twice backward. Nothing is read in the backward pass, so both inputs are free at once.
`x.ConcatChannels(x)` works, because `Give` adds.

### 4.3 `ConvTranspose2D` (#76)

- **`ConvTranspose2DShape`** is a type of its own, because `Conv2DShape.OutH` is the formula of the ordinary convolution.
  Its `Mirror` is the ordinary convolution that goes the other way: from the large picture to the small one.
- **Weight `[out·kH·kW, in]`**, which is what the mirror has. Transposed, that is ONNX's and PyTorch's
  `[in, out, kH, kW]`, so the existing `turned` handling in `OnnxNetwork` fits.
- **CPU:** im2col and its inverse as in `Conv2D`, with the roles exchanged.
- **Card**, all with the geometry of the mirror:

| | Kernel | Change |
|---|---|---|
| Forward | `ConvInputLayout` | optional bias, per row |
| Input gradient | `ConvForwardLayout` | bias off |
| Weight gradient | `ConvWeightLayout`, input and gradient exchanged | none |
| Bias gradient | `SumRows` and `SumChannels` over the **large** picture | sizes |

- **First weights** as PyTorch: uniform within ±1/√(out·kH·kW). PyTorch counts the *outputs* here, unlike for `Conv2D`.
- 4x4 with stride 2 and padding 1 gives exactly twice the size, as does 2x2 with stride 2.

### 4.4 `WidthLinear` (#77)

`WidthLinearOp(Channels, Height, Width, OutWidth)`, weight `[W, W2]`, bias `[W2]`. All three products use
`StridedLayout` with one part per example and `C·H` rows; the weight gradient is cut in pieces and added up with
`SumParts`, as for 1x1.

- **Bias forward:** `AddOffset` fits as it is (height `C·H`, one channel). S3 compares that with a layout that adds the
  bias per column, which saves a pass over memory.
- **Bias gradient:** `OffsetBackward` fits too, but with W2 = 64 it keeps only 64 threads busy, each adding up `N·C·H`
  numbers one by one. S3 decides whether it needs a sum in two steps.
- One product is about 1.07 thousand million multiplications for the sizes in the issue, so a step is three times that,
  **about 3 ms** at the rate M76 assumed *(est.)*.

### 4.5 `Mul`, `Sigmoid`, `Tanh` (#78)

- `Sigmoid` joins `UnaryOp`. Both activations read **their own result** in the backward pass, exactly like `ReluOp`, and
  change the gradient in place.
- **`Mul` keeps a side only if the other side needs a gradient.** With the mix as one side, the mask is free right after
  the forward pass, and the mix gets no gradient and no memory for one.
- With two gradients, the first is written to a new place **before** the second overwrites `d`. Then `x.Mul(x)` is right
  without a special case.
- The kernel `tanh` on CUDA was not tested in M76 (only `exp` and `log`). Checked at the start of M77.3; it can be made
  from `exp` if needed.

### 4.6 `GroupNorm` (#80)

`GroupNormOp(Groups, Channels, Pixels, Epsilon)`; biased variance, eps 1e-5, as PyTorch. The number of channels must
divide by the groups.

- **Forward:** the existing kernels, with `N·G` "channels" of `C/G·H·W` pixels, then `ScaleShift` per real channel.
- **Backward:** the gradients of gamma and beta per channel, as BatchNorm. For the input: multiply by gamma, two sums per
  example and group, then one new kernel.
- **Independent of the batch:** `RowsOf` gets the number of images as an argument, and GroupNorm passes 1. The outcome
  for one example should then be equal to the last bit in any batch.
- No running statistics, so no `Training` property and nothing in `Buffers()`.

### 4.7 Losses (#79)

- **`L1Loss(target, weights)` and `SquaredLoss(target, weights)`** have the form of `BceWithLogits`: mean over the number
  of elements, not over the sum of the weights. One op record and one kernel each.
- **A sum is an operation of its own:** `Tensor.SumLosses((loss, factor), …)` with `LossSumOp(factors)`. An `Add` with a
  factor would also exist for ordinary results, where the graph would have to refuse it. A sum of losses is only allowed
  as the root, and only losses go into it.
- The factor goes into the gradient kernel. The gradient reaches the prediction with `Give`, which fixes the erasing
  of §3.
- **Each loss apart:** the losses lie next to each other on the card. `Step` still returns the total. A property
  `LastLosses` gives the separate values of the last step that read its loss, without a second wait for the card.
- With one loss, the kernels and their order stay as they are, so the outcome does too.
- Targets and weights stay ordinary inputs, matched by position. Two losses may share a target.

### 4.8 ONNX

| Operation | Nodes | Needs |
|---|---|---|
| `ConcatChannels` | `Concat`, axis 1 | channels added up |
| `ConvTranspose2D` | `ConvTranspose` | `strides`, `pads`, `kernel_shape`, own result size |
| `WidthLinear` | `Transpose` of the weight, `MatMul`, `Add` | last size W2 |
| `Mul`, `Sigmoid`, `Tanh` | the same name | nothing |
| `GroupNorm` | `Reshape`, `InstanceNormalization`, `Reshape`, then `Unsqueeze` of the scale and `Mul`, the same of the shift and `Add` | 64-bit integers for the sizes `[0, G, -1]` and `[0, C, H, W]`; scale 1 and bias 0 of `[G]` |

`Node` becomes a function that may write several nodes. Losses are never exported.

**Weights go both ways between PyTorch and this library** (S1). Exported as for the note network, PyTorch keeps the names
and its own sizes: `[C]` for the scale and shift of a GroupNorm, `[W2, W]` for a `Linear`. It adds an `Unsqueeze` or a
`Transpose` behind them. We write the same, so the weights have the same name and size in both files. The weight of
`WidthLinear` is therefore turned in the file, as that of a convolution is.

### 4.9 Several batches in one step (#81)

`Step(IReadOnlyList<IReadOnlyList<float[]>> batches, float learningRate, bool readLoss = true)`. One call instead of
`Accumulate` and `Update`, so that there is never a half-finished step that a checkpoint would have to hold.

1. For each batch: upload, run, add the gradients to a buffer of their own and the losses to another, both on the card.
2. Multiply both by 1/K.
3. Norm, clipping, AdamW, running average and `StepCount`, once.

The buffers are made at the first call with more than one batch. **One batch takes today's path**, with no added work.
BatchNorm's statistics move K times; the documentation of the method says so, and that K small batches cannot equal a
large one then.

### 4.10 Speed (#82): as fast as PyTorch

**The owner's aim (2026-12-29): a speed similar to PyTorch's.** Research of the same day, from the source of PyTorch and
of ILGPU 1.5.3 (shallow clones in `C:\Repos`), NVIDIA's documentation and reviews. **Measured afterwards: §10, S7. What follows is corrected where the measurements
differ.**

**PyTorch has no fast convolution kernels of its own to copy.** For these layers it calls NVIDIA's closed libraries: cuDNN
for convolutions (`cudnnConvolutionForward`, `…BackwardData`, `…BackwardFilter` in `native/cudnn/Conv_v7.cpp`), cuBLAS for
matrix products. These use the tensor cores of the card. Those are out of reach of an ordinary ILGPU kernel:

| Way to multiply | Rate on this generation, against ordinary 32-bit |
|---|---|
| 16-bit in ordinary cores | 1x: no faster ([Wccftech's table of the RTX 3080](https://wccftech.com/review/nvidia-geforce-rtx-3080-10-gb-ampere-graphics-card-review/2/)) |
| Tensor cores, 16-bit with sums in 32 | 2x (the same table) |
| Tensor cores, 16-bit with sums in 16 | 4x ([AnandTech](https://www.anandtech.com/show/16057), the same table) |

**But 16 bits is not needed for the tensor cores.** Both libraries can take 32-bit numbers and round them to 19 bits (TF32)
on the way into the cores. So the memory of the graph stays as it is, and no scaling of the loss is needed.

**Three ways, in the order in which they are tried:**

| | Way | For | Known |
|---|---|---|---|
| **A** | **cuBLAS** for matrix products | 1x1 and `WidthLinear`, about 200 of the 648 ms | It takes memory and a stream that exist already. ILGPU.Algorithms, which we use since M76, has bindings, `Hgemm` included. The CUDA 13.1 toolkit on the owner's computer has the library (`cublas64_13.dll`); whether ILGPU 1.5.3 finds that version is not checked, and a binding of our own is a few lines. 32 and 16 bits |
| **B** | **cuDNN** for convolutions, called from C# | 3x3, 3x9, transposed and depthwise, about 300 ms | It is a C library, so C# can call it. The owner's PyTorch installs have version 9; the toolkit does not. It is large: about 1 GB of files |
| **C** | Better kernels of our own | whatever is left, and every computer without those libraries | ILGPU allows inline assembly (`CudaAsm.EmitRef`), so packed 16-bit instructions are possible. By the table that brings no more arithmetic than 32 bits |

**A alone cannot reach PyTorch:** if the 1x1 layers became free, 448 ms would remain, against 290. Depthwise, the sums and
the rest have to become faster too, so B or C is needed as well.

- **Optional, and off by default.** The libraries are looked for at run time. Without them, or on another make of card, our
  own kernels run as they do now. With them the last digits differ, so the bitwise guard of §7 holds for the default.
- **NVIDIA's files do not go in our packages.** The licence of cuDNN allows distribution only as part of an application
  that meets its conditions, and forbids use that would put it under an open-source licence (clause 2.5,
  [licence](https://docs.nvidia.com/cudnn/reference/eula)). The user installs them, or points to those of PyTorch.
- **Half precision is an option of its own** (D6), see §4.12. It is not needed for the speed: on top of the libraries it saves
  about 40 ms of about 420 *(est. from S7)*.
- **TF32 rounds the numbers that go in**, so a product is off by about 3e-4, where 32 bits give 1e-6. PyTorch does this by
  default in convolutions. The option says so.
- **Profile first**, still: `new IlgpuBackend(preferCpu, profile: true)` and `TakeProfile()`, off by default (built on the backend, because the
  context of ILGPU has to be made for it). It marks **each kernel launch**, because one
  step of the list launches up to seven. Launches pass through `Kernel(key, …)`, so the key can be the label.

### 4.11 Several inputs (#83)

- **`OnnxNetwork`** gets a constructor with a list of inputs, each with a name and `[channels, height, width]`. The present
  one calls it with one input named `input`, and gives the same file, byte for byte.
- **`CreateForward`** takes a list of inputs and `Run` one array for each. The present forms stay.
- **Refused, with a name:** an input that the output does not use, and a tensor that is neither an input nor a weight. The
  second message also says that an operation on inputs alone leaves no trace, because that is the likely cause.
- Several *outputs* are not needed: the parts lie side by side in one.

### 4.12 Half precision, for who asks for it (#82)

`DeviceTrainingOptions.HalfPrecision`, off by default. What it is for is **memory**: PyTorch's step takes 2.2 GB with it and
3.7 without (S7), and the pictures of a splitter are large.

| 16 bits | 32 bits |
|---|---|
| intermediate results and their gradients; what a normalization keeps | weights, their gradients, the moments, the running average, statistics, sums, losses, and the inputs as they are uploaded |

- **One set of kernels.** A kernel gets the kind of its numbers as a type argument, and ILGPU compiles it for each kind. So with
  the option off the same instructions run as now, and the hash of §7 has to stay the same.
- **The loss is scaled**, because the gradient of one of millions of elements is too small for 16 bits. The weight gradients are
  divided by the scale again before the norm is taken. If the norm is not finite, the step is skipped and the scale halved;
  after 2,000 good steps in a row it is doubled. These are PyTorch's rules.
- **A step then always waits for the card**, to know whether it was good.
- **The scale is part of the training state**, so that a stopped run still continues exactly. Files of version 1 can still be read.
- An input that a layer reads is converted on the card; a loss reads the 32-bit numbers. **An input above 65,504 does not fit in
  16 bits.** For a spectrum that depends on how it is scaled, so the documentation says it.

## 5. Decisions

Defaults that the plan follows unless the owner says otherwise.

| | Question | Default, and why |
|---|---|---|
| **D1** | When is the speed good enough? | When a step of the note network takes **at most 1.25 times PyTorch's**, measured one after the other on the same cool card, both in the same precision. Each of the ways of §4.10 is built only if S7 predicts that it makes the step at least 20% shorter |
| **D2** | How is an ONNX file run in a test? | **Decided by the owner (2026-12-29):** `Microsoft.ML.OnnxRuntime` 1.31.1, the version of the browser, as a dependency of the **test project only** (152 MB to download). It is what the browser uses as well, so it tests the real thing. The published packages stay free of it. S1 confirms |
| **D3** | Where do the bench and the 500 steps of the note network run? | **Decided by the owner (2026-12-29): in a temporary copy inside this repository.** Steps below the table |
| **D4** | Is an operation to cut channels apart added? | No, no issue asks for it, and one head per part does without (§2) |
| **D5** | What does the file of the splitter give back? | **Decided by the owner (2026-12-29): the finished parts, from two inputs** (#83), the picture and the mix. So the multiplication exists once, for training and browser. The plan had assumed one picture for both |
| **D6** | Is half precision built, although the speed does not need it? | **Decided by the owner (2026-12-29): yes, as an option**, so that whoever uses the library decides. It replaces the outcome of D1 for half precision |

**The temporary copy (D3).** `MintPlayer.NoteHearing` and `MintPlayer.NoteHearing.Training` from
`MintPlayer.Spark/libs/music/note-hearing`, 111 KB of source without `bin` and `obj`:

1. Copy both to `temp-note-hearing/` in the root and add that folder to `.git/info/exclude` **first**, so that it can never
   be committed. It is not added to the solution.
2. In the copy only, replace the two package references by project references to `Core` and `Ilgpu` of this branch.
3. Run with `--data` on a new, empty folder, and `--clips` and `--filters` on the existing files in Spark's `data/notes`.
   **Never leave out `--data`:** the default would write over the finished network and its log.
4. The same seed twice, 500 steps, as now and with the faster option. Compare the losses; they go in §10.
5. Remove the folder, the new data folder and the line in `.git/info/exclude`.

Not tried yet: whether the copy builds without Spark's `Directory.Build.props`.

## 6. Spikes

Throwaway code stays out of the pull request; the results go in §10. **S2, S3, S4, S6 and S7 need the RTX 3060 to
themselves**: look first whether another job is using it. S1 and S5 need no card.

| | Question | Method | Decides |
|---|---|---|---|
| **S1** | Can the tests run our ONNX files? | OnnxRuntime on today's `note_net_ours.onnx`, against the stored PyTorch output; a hand-written file with the five nodes of GroupNorm. Check the size of the package and that coverage still works. Look at the names PyTorch gives `Linear` and `GroupNorm` | D2; what `Read` can promise |
| **S2** | Is a transposed convolution fast with the exchanged layouts? | 64→32 channels to 256x512, 2x2 stride 2 and 4x4 stride 2, batch 4: forward and both gradients, beside the ordinary convolution of the same sizes | Keep the layouts, or a direct kernel. **Limit: twice the time of its mirror** |
| **S3** | What does `WidthLinear` cost? (asked in #77) | C = 32, H = 256, W = 512, W2 = 64 and back, batch 4. Both ways for the bias, both for its gradient | The bias design; the number for #77 |
| **S4** | Are the sums of GroupNorm exact enough, and how long do they take? | 1 group over 32x256x512 (4 million numbers per sum) against 64-bit sums; time against BatchNorm | Two steps or three. **Limit: relative error 1e-5** |
| **S5** | What fits in 6 GB? | `IntermediateBytes` of the full `SplitterNet` for several C, depths and batches. The planner knows this before it allocates | The size used in S6; whether batches of 2 to 6 are the right guess |
| **S6** | Where does the time go? | The profiler of §4.10 on the note network and on `SplitterNet`; also the step time with profiling on against off | Item 1 of #82; which kernels S7 and item 4 look at |
| **S7a** *(done)* | How fast is cuBLAS? | The 1x1 product and `WidthLinear`, forward and both gradients, in 32 and 16 bits, on ILGPU's memory and stream, beside our kernels | Way A |
| **S7b** *(done)* | How fast is cuDNN, called from C#? | 3x3, 3x9, depthwise 5x5 and 1x49, and 2x2 transposed, forward and both gradients, 32 and 16 bits, with the files of a PyTorch install | Way B |
| **S7c** *(done)* | What does PyTorch take per layer? | The same layers and the whole note network in PyTorch, 32 and 16 bits, on the same day | The aim of D1, and which layers are behind |
| **S7d** *(done by building it, D6)* | Does `Half` work as storage in an ILGPU kernel, and is it faster? (S6 of M76) | The 1x1 and one 3x3 product with 16-bit storage and 32-bit sums | Whether half precision also makes sense without the libraries |

S2 to S4 run together with their milestone, because their kernels are the spike. **When to stop and ask:** if S2 misses
its limit with a direct kernel as well, or if S5 says that no useful splitter fits at batch 2.

## 7. Tests

- **The note network unchanged.** Before any change to the graph: a command in the Bench tool that trains the
  full-size `NoteNet` for a few steps on fixed random numbers and prints a hash of all weights. Run on `master` and on
  the branch, on the CPU accelerator and on the card. A stored hash in CI would not do, because results differ between
  machines. In CI, the byte-for-byte ONNX test and the PyTorch comparison stay.
- **Finite differences** per operation; also `x.Mul(x)`, one side without a gradient, `x.ConcatChannels(x)`, and L1 away
  from 0 (its kink) plus a separate check that the gradient at 0 is 0.
- **PyTorch fixtures** in a new file, `unet_golden.json`, by a new script. Adding cases to `generate_conv_goldens.py`
  could shift the random numbers of the existing ones. ConvTranspose with different strides per direction, GroupNorm
  with 1, 4 and C groups, both losses with weights, and the gradients of the whole `SplitterNet`.
- **Graph against autograd** for the whole `SplitterNet`, compiled at another batch than recorded, relative norm 1e-4 per
  parameter as in M76. **With and without buffer reuse: equal to the last bit.**
- **A result with two readers**, one of them the concatenation; **two losses on one prediction**, the bug of §3.
- **GroupNorm:** one example alone and in two different batches, compared bitwise, on the CPU and through the graph.
- **Several batches:** 4 of 2 against 1 of 8 without BatchNorm, within a tolerance; a list with one batch against the old
  `Step`, bitwise; save and continue in between.
- **ONNX:** write, run and compare the whole `SplitterNet` with its two inputs, also through `CreateForward`; write and read back every kind of weight. `Conv2D` with
  stride 2 and then `ConvTranspose2D` gives the first size back.
- **By hand on the card:** all of the above with `MINTPLAYER_TEST_GPU=1`, because CI has no card and its work groups are
  smaller.

Type-check along the way; the full suite once, at the end.

## 8. Milestones

Each milestone goes through all five places of §4.1 before the next begins. All land in the one pull request.

| | Content | Issue | Spikes |
|---|---|---|---|
| **M77.0** ✅ | The hash command on `master`'s code; OnnxRuntime in the tests; the defaults that throw in `UnaryOp` and ONNX `Node`; the refusal tests to `Square` | | S1 |
| **M77.1** ✅ | `ConcatChannels` | #75 | |
| **M77.2** ✅ | `ConvTranspose2D` | #76 | S2 |
| **M77.3** ✅ | `Mul`, `Sigmoid`, `Tanh` | #78 | |
| **M77.4** ✅ | `WidthLinear` | #77 | S3 |
| **M77.5** ✅ | `GroupNorm` | #80 | S4 |
| **M77.6** ✅ | L1, squared loss, sum of losses, `LastLosses` | #79 | |
| **M77.7** ✅ | Several inputs; `SplitterNet` as a whole: fixture, graph, reuse, ONNX | #83, #75–#80 | S5 |
| **M77.8** ✅ | Several batches in one step | #81 | |
| **M77.9** ✅ | The profiler, and the profile of both networks | #82.1 | S6 |
| **M77.10** ✅ | cuBLAS and cuDNN with TF32, as an option; the whole step beside PyTorch's | #82.4 | S7 |
| **M77.10b** ✅ | Half precision, as an option (§4.12) | #82.2–3 | |
| **M77.11** ✅ | The hash again, all tests on the card, the full suite once; docs: `ARCHITECTURE.md` §9 and its table of changes, `PYTORCH_COMPARISON.md`, `OPTIMIZATIONS.md`, `PLAN.md`, the results in §10 | all | |

M77.1 to M77.6 do not depend on each other, except that M77.7 needs them all.

## 9. Scope

**Out:**

- The splitter itself: its practice material, sound front end, training and scores. That is Mintbeats' work.
- An operation to cut channels apart (D4); several outputs in ONNX.
- Making the picture and the mix from sound: Mintbeats writes that once in Polyglot, for training and browser (#83).
- Dilation and output padding in `ConvTranspose2D`; recurrent layers and attention.
- Weight decay that skips normalizations: AdamW treats all parameters alike, as in M76.
- The chess and cube trainers. They do not use this graph.

**A known limit, not solved here:** a training state recognises its network by the sizes of its weights only
(`DeviceGraphTrainer.cs:47`). Two networks that differ only in the number of groups look the same. A stricter signature
would refuse the checkpoints of the note network that exist now.

## 10. Results of the spikes

| | Result | So |
|---|---|---|
| **S1** (2026-12-29) | ONNX Runtime 1.31.1 runs the file of the small note network in the test project and gives our output (relative difference below 1e-5). The planned nodes of GroupNorm, written by hand, differ from PyTorch by 4.8e-7 in ONNX's evaluator and in ONNX Runtime 1.32.0. PyTorch 2.11 keeps the names of all weights; only sizes and the direction of a `Linear` need a node | D2 holds, and `Read` can take the new layers from PyTorch too |

| **S2** (2026-12-29) | 2x2 with stride 2, 64→32 to 256x512, batch 4, with our exchanged kernels: 3.6 ms forward, 1.3 for the input gradient, 2.3 for the weight gradient; cuDNN 1.2, 0.7 and 0.8. 4x4 was not measured | The exchanged layouts are kept: a step costs what the mirror costs, because it is the same three kernels |
| **S3** (2026-12-29) | `WidthLinear` 512→64, C = 32, H = 256, batch 4: 2.2 ms forward, 2.6 input gradient, 2.5 weight gradient; back to 512: 1.2, 1.3 and 1.4. Bias forward 0.1 and 0.5 ms. **Bias gradient 4.3 and 3.1 ms**, more than any product. cuBLAS with TF32: 0.3 to 0.5 ms per product | `AddOffset` is kept for the bias; its gradient gets a sum in two steps, as feared in §4.4 |
| **S4** (2026-12-29, after M77.5 instead of with it) | One group over 32x256x512 against 64-bit sums. Numbers around 0: output off by 2e-7. **Around 100: off by 1.6e-4, over the limit**, where PyTorch in 32 bits has 8e-6: small differences got lost in the sum of large numbers. 5.7 ms against 2.3 for BatchNorm | The first number of each group is now subtracted before adding up. Around 100: 1.9e-7, around 3: 1.2e-6, and 4.6 ms. The gradient of `beta` can still be off by 4e-4 of itself where it is the small remainder of a sum that cancels; PyTorch has 4e-5 there |
| **S5** (2026-12-29) | Intermediate results of `SplitterNet`, 256x512, 4 parts, 3 levels, batch 4: 466 MB with 8 channels, 851 with 16, 1,204 with 24, 1,556 with 32. In proportion to the batch. A fourth level adds 3% | It fits in 6 GB with room to spare; a wider network is possible, and half precision doubles that |
| **S6** (2026-12-29) | Marks on the card cost nothing measurable: 642 against 644 ms. Note network: ordinary products about 220 ms, depthwise 182, convolutions about 150, no other kernel above 28. U-Net (16 channels, batch 4): 161 ms, of which the sums of rows 27 and convolutions about 75 | The libraries help both. After them, the sums of `GroupNorm` and the biases are the largest of the U-Net |
| **S7** (2026-12-29) | See the tables below | Ways A and B are built with TF32; half precision as an option (D6) |

**The guard of M77.0**, made with the code of `master`, each twice with the same outcome. On the card, full size:
`92134D5BA6A0C5A6B5FB0D3294E4F9738368B884382F82963658BF3D59E2A6C7`. On the CPU accelerator, small:
`7B36478E5A0C7BC37C758EDBE5B80BE3803F234364306CC6033B2C1385DB17C8`. Both count on the owner's computer only.

### M77.10: the libraries built in, measured

`graph-bench`, same card, middle of 9 steps, loss read every step. PyTorch's numbers are those of S7.

| Whole training step | Our kernels | Libraries, 32 bits | Libraries, TF32 |
|---|---|---|---|
| Note network, batch 16 | 642 ms | 489 ms (PyTorch 491) | **419 ms** (PyTorch 403) |
| `SplitterNet`, 16 channels, 256x512, batch 4 | 159 ms | 98 ms | **94 ms** |

- **The target of 1.25x PyTorch is met**: 1.04x with TF32, equal in 32 bits.
- What is left of the note network is mostly our own depthwise kernels (180 ms), which are faster than cuDNN's.
- `new DeviceTrainingOptions(Libraries: new(folder))`. With `FullPrecision: true` the gradients agree with ours within 1e-4, with
  TF32 within 1e-2. If the libraries or the card are missing, the trainer says so instead of quietly running slower.
- The tests need `MINTPLAYER_NVIDIA_LIBRARIES` (the folder) and an NVIDIA card. Elsewhere, CI included, they show up as skipped.

### M77.10b: half precision, measured

`graph-bench … half`, the same day and card:

| | 32 bits | 16 bits | Libraries, TF32 | Libraries, 16 bits | PyTorch, 16 bits |
|---|---|---|---|---|---|
| Note network, batch 16 | 648 ms, 3,716 MB | 601 ms, **1,895 MB** | 427 ms | **373 ms** | 319 ms |
| `SplitterNet`, batch 4 | 164 ms, 851 MB | 154 ms, **455 MB** | 96 ms | **76 ms** | not measured |

- The memory halves, and the libraries make it faster as well: 1.17x PyTorch in the same precision.
- With the option off both hashes of M77.0 are the same as before. The kernels now take the kind of number as a type argument; the
  versions before and after differ by no more than about 2% in time, in both directions, as the card warms up.
- **ILGPU's CPU accelerator cuts a number off to 16 bits where a card rounds it** (`HalfExtensions.ConvertFloatToHalf`). Errors
  that all point the same way do not cancel: the gradient of one bias was off by 38% there, against less than 3% on the card. So
  on that accelerator the kernels round before they convert (`SmallOnCpu`), and it now stays below 3% too.

### D3: the real note training, 500 steps

The training of MintPlayer.Spark on a temporary copy against this branch, seed 1 each time, one run after the other. The copy
is removed.

| | Mean loss of 500 steps | Per step, with a warm card (83 °C) |
|---|---|---|
| No options | 0.7036 | 816 ms |
| NVIDIA's libraries, TF32 | 0.7036 | 581 ms |
| The same with half precision | 0.7036 | 487 ms |

After 500 of 25,000 steps the network hears no notes yet in any of the three (all scores are 0), so this compares the loss only.

### S7: beside PyTorch

RTX 3060 Laptop, nothing else on the card, middle of 13 or 15 runs. PyTorch 2.11 (CUDA 12.8), with cuBLAS 12.8 and cuDNN
9.19; our C# calls the same two files. **Milliseconds for forward + input gradient + weight gradient:**

| Layer (batch 16 unless said) | Ours | PyTorch, 32 bits | Library from C#, TF32 | Library from C#, 16 bits |
|---|---|---|---|---|
| 1x1, 80→160 | 12.2 | 8.7 | **3.5** (cuBLAS) | 1.7 |
| 3x9, 24→80, stride 1,3 | 90.1 | 28.6 | **23.5** (cuDNN) | 11.7 |
| 3x5, 8→24 | 29.3 | 7.2 | **7.0** (cuDNN) | 23.5 |
| 3x3, 64→64, batch 4 | 24.5 | 6.5 | **4.9** (cuDNN) | 2.4 |
| 2x2, stride 2, 32→64, batch 4 | 7.3 | 3.2 | **2.7** (cuDNN) | 2.9 |
| depthwise 5x5, gaps of 8 | **9.8** | 11.2 | 10.3 | 10.5 |
| depthwise 1x49 | **16.4** | 18.3 | 44.5 | 17.5 |

| Whole step of the note network | 32 bits | TF32 | Half precision |
|---|---|---|---|
| PyTorch | 491 ms | 403 ms | 319 ms, 2.2 GB |
| Ours | about 650 ms | **about 420 ms *(est.)*** | about 380 ms *(est.)* |

- **With the libraries the step comes within the 1.25 of D1**, compared in the same precision *(est.: today's step minus what
  the 1x1, 3x9 and 3x5 layers save)*.
- **The splitter gains more:** a U-Net consists of 3x3 layers, and those become five times as fast.
- **Our depthwise kernels are already faster than NVIDIA's**, and stay. They take about 180 ms of the step *(est.)*, so a better
  one would be the next gain, for everybody and without a library.
- An earlier version of this plan said that our product reaches a fifth of what the card can do. That compared with a
  theoretical peak. cuBLAS in 32 bits is 1.5 times as fast as ours, not five times.
- The outputs were compared with ours: equal up to 1e-6 in 32 bits, and up to 3e-4 with TF32.

**For the binding:** cuDNN 9 writes **48 bytes** per algorithm record, not the 32 of its visible fields; too small a record
corrupts memory without a message. Its default setting is TF32; 32 bits is `CUDNN_FMA_MATH` (3). With 16-bit data the type
of the convolution and its constants stay 32 bits. In cuBLAS, TF32 is `CUBLAS_COMPUTE_32F_FAST_TF32` (77).
