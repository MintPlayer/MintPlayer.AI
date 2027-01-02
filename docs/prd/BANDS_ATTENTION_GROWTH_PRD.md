# PRD: bands, attention and growth for networks on the card (M78)

*2027-01-02 · issues [#86](https://github.com/MintPlayer/MintPlayer.AI/issues/86) to
[#93](https://github.com/MintPlayer/MintPlayer.AI/issues/93), delivered in **one pull request** ·
branch `m78-bands-attention-growth` · investigated by a three-agent sweep · builds on
[`UNET_GRAPH_PRD.md`](UNET_GRAPH_PRD.md) (M77)*

**Status: planned, nothing built.** Numbers marked *(est.)* are calculated; the spikes in §6 replace them. Findings come from
reading the code, and nothing was run. What was not checked says so.

## 1. Summary

Mintbeats compares two designs for a new music splitter: `mixer`, with only convolutions, and `attention`, a small BS-RoFormer.
Both cut a sound into 62 bands. The issues are what this library lacks to train them, and two things that the present splitter
ran into.

| Issue | What | Size | Needed by |
|---|---|---|---|
| #86 | The recorded network stays in memory (11 GB) | medium | every large network |
| #87 | `Permute`, and `Reshape` in the graph | medium | both designs |
| #88 | `SliceChannels` | small | both designs |
| #89 | `BandLinear` | medium | both designs |
| #90 | `RmsNorm` | small | `attention` |
| #91 | `Gelu` | small | `attention` |
| #92 | `Attention`, with rotary positions | **large** | `attention` |
| #93 | Net2Net for convolutions | medium | Mintbeats' `SplitGrowth.cs` |

- **#86 comes first.** Recording without computing touches every operation, so the new ones are then written for it at once.
- **#92 is the only real risk**, in time and in memory. It comes last, so that all else is finished whatever it brings.
- **The note network must give exactly what it gives now**, to the last bit, on the same machine (§7).
- Five issue texts need a correction or an addition; §3 lists them.

## 2. The networks that prove it

Two small networks go into the test project next to `NoteNet` and `SplitterNet`. Together they use every new operation.

```
MixerNet                                              AttentionNet
sound [N, 1, T, W]        W = all bands in a row      the same start and end
BandLinear  W -> B*D      every band to D numbers
Reshape     [T, B, D]     Permute -> [D, B, T]        channels x bands x time
x + gate(conv along T)    SliceChannels: a * sig(b)   x + Attention along T   (RmsNorm before, a gate for each head)
Permute     [D, T, B]                                 Permute, the same
x + WidthLinear over B                                x + Attention along B
                                                      x + Conv1x1, Gelu, Conv1x1 (RmsNorm before)
Permute back, Reshape
BandLinear  B*D -> W2     every band to its answer
loss = L1
```

Full size, for the measurements: D = 128, B = 62, T = 517, batch 4, 4 heads of 32 numbers. The issue does not say how many
numbers a head has; 32 is an assumption. Mintbeats' trials may change these sizes.

**Growth (#93) is proved with a third:** a small U-Net with skip connections, in the tests only, because `SplitterNet` cannot
change its depth.

## 3. What the code says today

D = `DeviceGraph.cs`, T = `DeviceGraphTrainer.cs`, G = `IlgpuBackend.Graph.cs`, N = `IlgpuBackend.Nvidia.cs`, O = `OnnxNetwork.cs`.

### Corrections to the issues

| Issue | What it says | What the code says |
|---|---|---|
| **#86** | The dictionaries hold the recorded tensors | **Not only they.** The steps do as well: a lambda in `Forward` captures `node` (D:337), and C# keeps one object for all variables that the lambdas of a method share. `order` in the constructor is held in the same way. Clearing the dictionaries alone frees nothing |
| **#88** | The gradients of several slices have to be added up | True, **but there is a worse case**: memory on the card is never cleared and is given out again. When one half is not used, its part of the gradient would hold numbers of another layer |
| **#89** | In ONNX, one `Concat` for all bands | **WebGPU refuses 62 inputs in one step** (Mintbeats PRD §7.4, *measured* there). It has to be joined in groups of at most 6 |
| **#90** | Places with only zeros give a finite gradient | With the formula as given, that gradient is `√C · gamma · g / 1e-12`. That fits in 32 bits but destroys the training, and overflows in 16 (D2) |
| **#93** | Whoever reads a copied channel divides its weights by the number of copies | Only if it **adds channels up**. Depthwise layers, norms and `WidthLinear` work per channel: they copy, or need nothing. The running statistics of `BatchNorm2D` have to grow too, which the issue does not mention |

### Findings that shape the design

| Finding | Where | Consequence |
|---|---|---|
| After the constructor only places in memory and factors are read, never a recorded tensor; the trainer reads only weights and statistics | D:108-145, T:231-263 | The graph can let go of all others |
| The caller still holds its output, for `CreateForward` and ONNX | T:209 | Letting go in the graph is not enough for it. Recording without computing is |
| An operation has already computed when it calls `MakeResult` | `Tensor.cs:131` | The shortcut belongs at the start of each operation. 15 of them describe themselves |
| `Length` is `Data.Length`; `SumLosses` reads the values of its losses | `Tensor.cs:33`, `TensorUNetOps.cs:218` | `Length` has to come from the shape |
| `BatchNorm2D` moves its running statistics **while it is recorded**, and the trainer uploads them afterwards | `TensorImageOps.cs:202`, T:70 | Without computing, training starts with other statistics. So it is an option, or the note network changes |
| Image operations take `[N, C·H·W]` and get the sizes as arguments | `CheckRank2` | On the card and the CPU, a new division of the same numbers needs nothing at all. Only ONNX knows real sizes |
| ONNX takes the sizes of an operation from its first parent, unchecked | O:110-120 | An operation that divides its input differently gives a wrong file. The writer has to insert a `Reshape` (§4.3) |
| A gradient belongs to one tensor and may be changed in place; a value is never changed in place | D:511, D:558, D:843 | Sharing memory between `Reshape` and its input is safe, if their readers are counted together |
| Layouts for `Product` are small structs without arrays; the graph holds no table of whole numbers | G:240 | A table for the bands would need a kernel of its own (§4.5) |
| The output of `StridedLayout` has no gaps between its rows | G:96 | A band writes into part of a row, so it needs a layout that allows a gap |
| `SumRows(Squares)` with a width of `channels` already adds up channels per place, in 32 bits also in 16-bit mode | G:334-344 | Half of `RmsNorm` exists |
| Activations overwrite the gradient from **their own result** | D:558-568 | The gradient of GELU needs its **input**, so that one is kept instead |
| ILGPU has `erf` only through `LibDevice`, which needs a CUDA installation. I found none in ILGPU.Algorithms | G:195 | A formula of our own, for the CPU too, because .NET has none |
| The cuBLAS call takes many products at once, but the factor is fixed at 1 and all three sides have one kind of number | N:77-83 | Attention in 16 bits wants a factor `1/√d` and a 32-bit outcome |
| ONNX is written in opset 17 | O:18 | `Gelu` (20), `RMSNormalization` and `Attention` (23) are too new. `ReduceL2` still has its axes as an attribute. *From memory; S7 checks* |
| `SplitGrowth` resets the moments of AdamW, and grows the weights and their average with the same seed | `SplitCampaign.cs:136-155` (Spark) | Ours has to be repeatable from a seed |
| No layer with a residual block exists in the library | | "Deeper" is a helper for the last norm of a block, not a block |

## 4. Design

### 4.1 The places of an operation

The five of M77 (CPU, description, card, ONNX, tests), and now a sixth: **recording without numbers** (§4.2). `RmsNorm` and
`BandLinear` have weights, so they get a layer class. Existing kernels are not changed; new ones get a key of their own.

### 4.2 Memory of the recording (#86)

Both ideas of the issue, because each solves what the other does not.

**1. The graph lets go** of the recording, for everybody and without an option.
- Steps are made in methods that get places in memory and settings, never a `Tensor`.
- The dictionaries and the list of losses are emptied at the end of the constructor.
- A test holds a weak reference to an intermediate result and checks that it is gone. Without that test, the next lambda that
  happens to use `node` would bring the leak back unseen.

**2. Recording without computing**, for who asks for it:

```csharp
using (GradMode.ShapesOnly())
    (loss, inputs) = net.Record();
```

- Every operation checks its sizes as always, and then returns a result with a shape, a description and parents, but without numbers
  and without a backward function.
- `Tensor.Length` comes from the shape. `Data` and `Backward()` of such a result throw and say why.
- An operation that does not describe itself throws in this mode, with its name.
- **Inputs, weights and statistics keep their numbers**, so the trainer and ONNX work as they do now.
- `BatchNorm2D` leaves its statistics alone. That is more correct than now, but different, and so a reason for the option.

Expected for the U-Net of the issue: **10.9 GB becomes about the size of its weights and inputs**, and the peak of 7 GB for each
recording goes too. Measured in M78.1.

### 4.3 `Reshape` and `Permute` (#87)

**`Reshape`** describes itself with `ReshapeOp(sizes of one sample)` when the batch stays in front. Otherwise it works as now, and the
graph refuses it. On the card it takes no step:

- its result has the **same place** as its input, and both share one count of readers;
- if it is the output, the place is kept until the end;
- its gradient is handed on with `Give`;
- of an input or a weight it stays refused, as every operation on inputs alone.

**Image operations stay as they are**, with `[N, C·H·W]` and sizes as arguments (D3). So between two of them a `Reshape` is
hardly ever needed in C#. For ONNX, **the writer inserts a `Reshape` itself** wherever an operation divides its input differently from
the file. That also closes the hole of §3. For the networks that exist now it inserts nothing, and the byte-for-byte test
guards that.

**`Permute(shape, order)`** with `PermuteOp(shape, order)`, for two to four axes behind the batch. One new kernel, which calculates
for each place where its number comes from. The gradient is the same kernel with the opposite order. ONNX: `Transpose`.

### 4.4 `SliceChannels` (#88)

`SliceOp(From, Count, Channels, Height, Width)`. Forward is `CopyBlocks`, as it is. Backward:

1. If the input has no gradient yet: take a place for the **whole** of it, **clear it**, and copy the block in.
2. If it has one: add the block to it, with one new kernel, `AddBlocks`. So two slices cost no second full gradient.

The input is not needed in the backward pass. ONNX: `Slice`.

### 4.5 `BandLinear` (#89)

`BandLinear(weight, bias, inSizes, outSizes, channels, height)`. One weight tensor of length `Σ in·out`, block behind block and each
block `[in, out]` as in `WidthLinear`; one bias of `Σ out`. Each block starts as a layer of its own: uniform within ±1/√in.

**One step in the graph, which launches one product for each block.** Each needs only other offsets:

| | Way | For and against |
|---|---|---|
| **A** (planned) | A loop over the blocks within one step, with `Product` and a layout that allows gaps, or cuBLAS | No new kernel, and cuBLAS works. 62 launches in each direction |
| B | One kernel with a table of offsets | One launch, but a new kernel, a table on the card, and no cuBLAS |
| C | Blocks made equally large with zeros | One cuBLAS call, but about eight times the calculation *(est.)* |

S2 measures A against B. The bias and its gradient use the kernels of `WidthLinear`.

*Calculated:* the bands of the issue have 524,800 weights instead of 32.5 million, which is the factor 62 of the issue. There are 1.1
thousand million multiplications in each direction for batch 4, so about 3 ms with our kernels *(est. from S3 of M77)*. The way back to tones
is five times that.

ONNX: for each block `Slice`, `MatMul` and `Add`, then `Concat` in groups of at most 6. The file keeps one weight and one
bias, so that `Read` gives them back; slices of the weight are constants that a runtime works out once.

### 4.6 `RmsNorm` (#90)

`RmsNormOp(Channels, Pixels, Epsilon)`, with one `gamma` for each channel.

- **Forward:** the squares of each place with the existing `SumRows`, in 32 bits; then one new kernel.
- **Backward:** the gradient of gamma as in `GroupNorm`; for the input one sum per place and one new kernel.
- **A place with a norm below 1e-12 gives a gradient of zero** (D2).
- **ONNX:** `ReduceL2`, `Max`, `Div`, `Mul`. In a file that is converted to 16 bits, 1e-12 becomes 0 and a silent place gives `0/0`.
  Mintbeats already calculates this norm in 32 bits in its export. The documentation says that these steps have to stay so.

### 4.7 `Gelu` (#91)

- `erf` by formula 7.1.26 of Abramowitz and Stegun, with an error of at most 1.5e-7 *(from memory; S4 measures it)*. If PyTorch's
  fixture asks for more, the CPU gets a more exact one, and the error of the card is written down.
- The gradient is `Φ(x) + x·φ(x)`, from the input, which is kept for it.
- ONNX: `Div`, `Erf`, `Add`, `Mul`, `Mul`.

### 4.8 `Attention` (#92)

```csharp
q.Attention(k, v, heads, channels, height, width, rotaryBase: 10_000f)   // null: no positions
```

**Attention goes along the width, each row apart**, with the numbers of a head in the channels: `[heads·d, rows, places]`. That is how
`Conv1x1` and `RmsNorm` leave them, so attention along time needs no `Permute`, and along the bands one before and one
after. Q, K and V have equal sizes; nothing else is asked.

**The table is made in pieces: one example and one head at a time.** For cuBLAS each of those is one call, with all rows as its parts.

| One piece, for the sizes of the issue | Along time | Along the bands |
|---|---|---|
| Table | 62 × 517² = 16.6 million numbers | 517 × 62² = 2.0 million |
| In 32 bits | 66 MB | 8 MB |
| Backward needs two of them | **133 MB** | 16 MB |

So the memory for tables **does not grow with the batch, the heads or the number of layers**; kept whole, five layers would take
2.7 GB in 16 bits. When one piece is still too large, its rows are divided too. Q, K and V are kept for the backward
pass: 98 MB per layer in 16 bits *(est.)*.

**Forward**, per piece: turn Q and K, `S = Q·Kᵀ/√d`, softmax per query, `Y = P·V`.

**Backward**, per piece, with `P` calculated again:

```
dV = Pᵀ·dY
G  = dY·Vᵀ
dS = P ∘ (G − sum over keys of P ∘ G)
dQ = dS·K/√d      dK = dSᵀ·Q/√d      then both turned back
```

**Time** *(est., from the speeds measured in M77)*: seven products per layer and step, each of 8.5 thousand million multiplications along time.
**About 130 ms per layer with our kernels, 17 to 28 ms with cuBLAS**; along the bands an eighth of that. With five layers of
each, a step takes about 0.7 s with ours and 0.1 to 0.2 s with the libraries. So for training this network, the libraries are close to necessary.

**Softmax** takes the largest score of a row off first. Tables and sums have 32 bits in 16-bit mode too, unless S5 shows that it costs
too much. The factor `1/√d` goes into the product, before anything can overflow.

**Rotary positions** turn neighbouring pairs, (0,1), (2,3), …, by `place · base^(−2i/d)`. That is what the published networks do
(*read* in Mintbeats' export of BS-RoFormer). There is another custom that pairs the first half with the second, so the
documentation names ours. `d` has to be even.

**ONNX:** `Reshape`, `Transpose`, the turning with tables of cosines and sines as constants, `MatMul`, `Softmax`, `MatMul` and back. A table of
more than 128 MB for one example is cut into groups of rows, because a browser's graphics interface refuses larger pieces *(from memory)*.
Mintbeats had to do the same by hand, 8 bands at a time.

### 4.9 Growing convolution networks (#93)

**A map says where each channel of the larger network comes from:**

```csharp
var map  = ChannelMap.Widen(from: 32, to: 48, group: 8);    // whole groups, copied in turn
var both = ChannelMap.Concat(map, other);                   // after ConcatChannels
Net2Net.Widen(oldConv, newConv, @in: map, @out: next, noise: 0.05f, rng);
Net2Net.Widen(oldNorm, newNorm, map);
Net2Net.Quiet(blockNorm, 0.01f);                            // the last norm of a new block
```

| Layer | Channels out | Channels in |
|---|---|---|
| `Conv2D`, `Conv1x1`, `ConvTranspose2D` | copied, with noise | **divided by the number of copies** |
| Depthwise | filter and bias copied, with noise | the same channels: not divided |
| `GroupNorm`, `BatchNorm2D` with its statistics, `RmsNorm` | copied, without noise | |
| `WidthLinear`, `BandLinear` | taken over as they are | |

- **Noise** only on copies, never on the first of them, and not on a bias or norm, as in `SplitGrowth`.
- **`GroupNorm`:** the map has to copy whole groups; otherwise `Widen` refuses. After a concatenation, no group may lie across the border.
- **`RmsNorm` stays the same only if every channel is copied equally often** (twice as wide, for instance), because its sum runs over all
  channels. `Widen` refuses other maps.
- **Attention** grows by whole heads, with `group: d`.
- **The outcome depends on the seed only**, so that the weights and their average can be grown alike.
- The functions for `Linear` stay as they are. What to do with the moments of AdamW remains the caller's choice; the documentation says that
  Mintbeats starts them again.

## 5. Decisions

The plan follows these unless the owner says otherwise. **D5 and D6 are the ones to look at.**

| | Question | Default, and why |
|---|---|---|
| **D1** | Are #90 to #92 built now? Their texts say that they can wait for the comparison of the designs | **Yes**: the owner asked for all eight in one pull request (2027-01-02). They come last |
| **D2** | What is the gradient of `RmsNorm` at a place with only zeros? | **Zero.** PyTorch's formula multiplies by 10¹² there, which would ruin a step. Everywhere else ours is PyTorch's |
| **D3** | Do image operations also accept `[N, C, H, W]`? | No. They take sizes as arguments, and the ONNX writer puts a `Reshape` where it is needed |
| **D4** | When is attention fast enough? | The issue asks only to write the time down. **Stop and ask above twice PyTorch's step**, with the libraries, in the same precision, on the same cool card |
| **D5** | `SplitGrowth.cs` and `RecordedGraph` are in MintPlayer.Spark, which takes this library from NuGet. Are they replaced in this task? | **Not in this pull request**, because the package must be published first. That `SplitGrowth` *can* be replaced is proved on a temporary copy, as in D3 of M77. Replacing it is a change in Spark, after the release |
| **D6** | In a published BS-RoFormer each band is normalized **before** its first layer, over the numbers of that band alone. #90 normalizes over channels, so it cannot do that. Is a norm per band added? | **No**, no issue asks for it, and a network of our own can do without. But **loading a published BS-RoFormer would need it**, and that is the reason that #91 gives for GELU |
| **D7** | Is recording without computing the normal way? | No, an option. It changes the starting statistics of a network with `BatchNorm2D` |

## 6. Spikes

Throwaway code stays out of the pull request; the results go in §10. **S2, S3, S5 and S6 need the RTX 3060 to themselves.** On
2027-01-02 it was fully in use by a Python process, probably Mintbeats' trials, so look first. S1, S4 and S7 need no card.

| | Question | Method | Decides |
|---|---|---|---|
| **S1** | What really holds the recorded tensors? | Weak references to the results of `SplitterNet`, before and after: dictionaries emptied, and then the steps without `node` | Whether §4.2 (1) is complete, before all steps are rewritten |
| **S2** | `BandLinear`: a loop or one kernel? | 62 bands to 128 and back, 517 rows, batch 4: ways A and B, forward and both gradients, and A with cuBLAS | Way A or B. **A stays if it takes at most 1.5 times as long as B** |
| **S3** | What does `Permute` cost, and can attention read channels that lie far apart? | 128×62×517, batch 4, all orders that the networks use; one attention product with the numbers as they lie, and with them moved together first | The kernel; whether §4.8 works without moving numbers |
| **S4** | How exact are our `erf` and a small `RmsNorm`? | `erf` against 64 bits, from −10 to 10; `RmsNorm` in 16 bits with places that are silent or nearly so, and how many steps the loss scale then skips | The formula; whether 16 bits need a higher limit than 1e-12 |
| **S5** | What does attention cost, in which precision? | One layer along time and one along the bands, forward and backward: our kernels, cuBLAS in TF32, and 16 bits with tables in 32 and in 16. Does cuBLAS accept 16-bit input with a 32-bit outcome? | The precision of the tables; the numbers that the issue asks for |
| **S6** | And PyTorch? | The same layers and the whole `AttentionNet` in PyTorch, 32 and 16 bits, time and peak of memory, on the same day | D4 |
| **S7** | Does ONNX Runtime accept the planned steps in opset 17? | Files written by hand: `Slice`, `ReduceL2` with attributes, `Softmax`, `Erf`, a `Reshape` with five axes, an unknown batch | §4.3 to §4.8 for ONNX |

S1, S4 and S7 can run at once and come first. S2 and S3 go with their milestones, because their kernels are the spike. **S5 comes before the rest of
#92 is built.**

**When to stop and ask:** if S5 and S6 show that attention misses D4, or if `AttentionNet` in full size does not fit in 6 GB at batch 4
in 16 bits.

*To do before S6:* the two Python installations that I tried have a PyTorch without CUDA, or none. M77 used one with CUDA (2.11), which still has to be
found.

## 7. Tests

- **The note network unchanged:** `graph-hash` on `master` and on the branch, on the CPU accelerator and on the card. The byte-for-byte ONNX
  test, the bits of `Conv2D` and the versions of the checkpoints stay as they are.
- **The shared test of M77** (`OnDeviceAndInOnnx`: autograd, graph, memory reuse on and off, ONNX written, run and read back) also gets
  finite differences, 16 bits, and a recording without numbers, which has to give **the same bits** as an ordinary one (without `BatchNorm2D`).
- **Memory that was never written:** a test fills the memory of the graph with NaN before a step. Any gradient that is not
  cleared shows at once. This is for #88, but guards every operation.
- **PyTorch fixtures** in a new file, `bands_golden.json`, by a new script, one seed for each case. Limits as in M77: 1e-5 or better on the
  CPU, 1e-4 for gradients on the card, 3e-2 in 16 bits.

| | Also |
|---|---|
| #86 | Weak references; memory in use after recording the U-Net; `Data` of an empty result throws |
| #87 | There and back gives the same bits; a `Reshape` with two readers, before an activation, of a result that is also read itself, and as the output; an operation that divides its input differently, through ONNX |
| #88 | Both halves joined again; one half unused; two slices that overlap |
| #89 | One block against `WidthLinear`, bitwise on the CPU; sizes from 1 to 516; more than 6 and more than 36 blocks, for the joining |
| #90 | Only zeros, in 32 and 16 bits; numbers of which the sum of squares does not fit in 16 bits |
| #92 | Against `scaled_dot_product_attention`, with and without positions; one head, one place, one row; **pieces of different sizes give the same**; scores that would overflow in 16 bits |
| #93 | Every layer widened by 2 and by 1.5; depthwise; `BatchNorm2D` while training and while used; skip connections of two widths; deeper with factor 0; no noise: the same output within 1e-5; the same seed: the same weights; after growing with noise, the loss does not jump and goes on falling |

- **By hand on the card:** all of it with `MINTPLAYER_TEST_GPU=1`, and with the libraries.

Type-check along the way; the full suite once, at the end.

## 8. Milestones

All land in the one pull request. An operation goes through all places of §4.1 before the next begins.

| | Content | Issue | Spikes |
|---|---|---|---|
| **M78.0** | Guards: the hashes of `master`; the wider shared test; the NaN test on today's operations; the first three spikes | | S1, S4, S7 |
| **M78.1** | The graph lets go; `GradMode.ShapesOnly()`; memory before and after | #86 | |
| **M78.2** | `Reshape`, `Permute`, and the sizes in ONNX | #87 | S3 |
| **M78.3** | `SliceChannels` | #88 | |
| **M78.4** | `BandLinear` and its layer | #89 | S2 |
| **M78.5** | `MixerNet` as a whole: fixture, graph, 16 bits, ONNX. **Everything for the `mixer` design is ready** | #87–#89 | |
| **M78.6** | `ChannelMap`, wider and deeper; the small U-Net; the temporary copy of Mintbeats' training | #93 | |
| **M78.7** | `RmsNorm` | #90 | |
| **M78.8** | `Gelu` | #91 | |
| **M78.9** | `Attention`: CPU and fixture, then the card, positions, the libraries, 16 bits, ONNX | #92 | S5 |
| **M78.10** | `AttentionNet` as a whole; `graph-bench` for both networks; memory and time beside PyTorch | #90–#92 | S6 |
| **M78.11** | The hashes again, all tests on the card, the full suite once; docs: `ARCHITECTURE.md` §9 and its table of changes, `PYTORCH_COMPARISON.md`, `PLAN.md`, the results in §10 | all | |

M78.1 comes before all others. M78.2 to M78.4 and M78.6 to M78.8 do not depend on each other, except that `Widen` for `RmsNorm` and `BandLinear`
needs those layers. M78.9 needs only M78.1 for itself; `AttentionNet` needs them all.

## 9. Scope

**Out:**

- The new splitter itself: the choice of the design, its training and its scores. That is Mintbeats' work.
- Changes in MintPlayer.Spark (D5), and a norm for each band (D6).
- Masks, dropout, and queries and keys of different lengths in attention; a cache for generating text.
- Growing the moments of AdamW; growth on a schedule for convolution networks (`GrowthPlateau` can already say when).
- A network's file split for the browser, or in 8 or 4 bits. Mintbeats does that in Python.
- The chess and cube trainers. They do not use this graph.

**A known limit, not solved here:** a training state recognises its network by the sizes of its weights only. Two networks that differ only in
their heads, in positions, or in the order of their axes look the same.

## 10. Results of the spikes

*None yet.*
