# PRD: bands, attention and growth for networks on the card (M78)

*2027-01-02 · issues [#86](https://github.com/MintPlayer/MintPlayer.AI/issues/86) to
[#93](https://github.com/MintPlayer/MintPlayer.AI/issues/93), delivered in **one pull request** ·
branch `m78-bands-attention-growth` · investigated by a three-agent sweep · builds on
[`UNET_GRAPH_PRD.md`](UNET_GRAPH_PRD.md) (M77)*

**Status: built, and checked on the processor and on the card (2027-01-02). The rules of D4 that block the merge are met; the speed has an issue of its own, #96.** Numbers marked *(est.)* are calculated; the spikes in §6 replace them. Findings come from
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
| #90 | `RmsNorm`, and with it `BandRmsNorm` (D6) | small | `attention` |
| #91 | `Gelu` | small | `attention` |
| #92 | `Attention`, with rotary positions | **large** | `attention` |
| #93 | Net2Net for convolutions | medium | Mintbeats' `SplitGrowth.cs` |

- **#87, #88 and #89 come first** (owner, 2027-01-02), because both designs need them. Recording without computing (#86) touches every
  operation, so those three are changed once more when it comes.
- **A published BS-RoFormer must be loadable** (D6). Converting a real file and training one at full size are not part of this.
- **#92 is the only real risk**, in time and in memory. It comes last, so that all else is finished whatever it brings.
- **The note network must give exactly what it gives now**, to the last bit, on the same machine (§7).
- Five issue texts need a correction or an addition; §3 lists them.

## 2. The networks that prove it

Two small networks go into the test project next to `NoteNet` and `SplitterNet`. Together they use every new operation.
`AttentionNet` has the shape of a published BS-RoFormer, made in PyTorch and compared here.

```
MixerNet                                              AttentionNet
sound [N, 1, T, W]        W = all bands in a row      sound [N, 1, T, W]
BandLinear  W -> B*D      every band to D numbers     BandRmsNorm, BandLinear W -> B*D
Reshape     [T, B, D]     Permute -> [D, B, T]        the same: channels x bands x time
x + gate(conv along T)    SliceChannels: a * sig(b)   x + Attention along T
Permute     [D, T, B]                                 x + Conv1x1, Gelu, Conv1x1 (RmsNorm before)
x + WidthLinear over B                                Permute, and the same two along B
Permute back, Reshape                                 Permute back, RmsNorm, Reshape
BandLinear  B*D -> W2     every band to its answer    BandLinear, Tanh, then a GLU for each band:
loss = L1                                             BandLinear (values) * Sigmoid(BandLinear (gates))
```

**Attention in `AttentionNet`**, as published: `RmsNorm`; Q, K and V by `Conv1x1` **without bias**; positions on Q and K; the outcome of each
head times a gate `Sigmoid(Conv1x1)`, one number for each head and place, **with** bias; and a last `Conv1x1` without bias.

- **The bands are unequal**, and there are **two versions with different heads** (for instance 2 heads of 8 and 3 of 6), so that 4 × 32 is
  nowhere fixed. Heads times their size differs from D, as in the published network (8 × 64 and 256).
- **The gate of each head** counts for all numbers of that head. `GateHeads` multiplies with it without repeating it first (§4.10).
- **The GLU is per band:** the last layer of a published network makes twice the numbers for each band, and the second half of *that band* is
  the gate. Two `BandLinear`s give the same, so no operation is added. Whoever converts a file splits that weight in two.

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
| Every layer has a bias: three parents on the CPU, on the card and in ONNX. The layout of our own product can already do without | `TensorImageOps.cs:16`, D:297-332, O:62, G:87 | Q, K and V of a published network have none. A bias kept at zero gives the same output, but training would move it (§4.8) |
| rotary_embedding_torch 0.9.2 pairs neighbours: 0 with 1, 2 with 3, over the whole size of a head; places count from 0; base 10,000 | `rotate_half` and `apply_rotary_emb`, *read* | That is the custom we follow |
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
recording goes too. Measured in M78.5.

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

### 4.6 `RmsNorm` and `BandRmsNorm` (#90)

`RmsNormOp(Channels, Pixels, Epsilon)`, with one `gamma` for each channel.

- **Forward:** the squares of each place with the existing `SumRows`, in 32 bits; then one new kernel.
- **Backward:** the gradient of gamma as in `GroupNorm`; for the input one sum per place and one new kernel.
- **A place with a norm below 1e-12 gives a gradient of zero** (D2).
- **ONNX:** `ReduceL2`, `Max`, `Div`, `Mul`. In a file that is converted to 16 bits, 1e-12 becomes 0 and a silent place gives `0/0`.
  Mintbeats already calculates this norm in 32 bits in its export. The documentation says that these steps have to stay so.

**`BandRmsNorm(gamma, sizes, channels, height)`** (D6) is the same along the width, within each band apart: `x / ‖x in the band‖ · √size · gamma`, with one
`gamma` for each number that goes in, and the size of **that band** under the root (8 to 516). `BandRmsNormOp` has the sizes, as `BandLinear` has. It
goes through the bands in one step of the graph, in the way that S2 chooses for `BandLinear`. Gradient at silence, 32-bit sums and ONNX steps are as above.

### 4.7 `Gelu` (#91)

- `erf` by formula 7.1.26 of Abramowitz and Stegun, with an error of at most 1.5e-7 *(from memory; S4 measures it)*. If PyTorch's
  fixture asks for more, the CPU gets a more exact one, and the error of the card is written down.
- The gradient is `Φ(x) + x·φ(x)`, from the input, which is kept for it. Its result is not kept but made again (§4.10).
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

**Rotary positions** turn neighbouring pairs, (0,1), (2,3), …, by `place · base^(−2i/d)`, over the whole size of a head, on Q and K only. That is
what the published networks do (*read* in rotary_embedding_torch 0.9.2 and in Mintbeats' export). There is another custom that pairs the
first half with the second, so the documentation names ours, and a fixture is made with that package. `d` has to be even.

**A layer without a bias:** `Conv1x1(weight, null, …)` and `Conv1x1Layer(…, bias: false)`. The result then has two parents, the card takes no step
for the bias or its gradient, and ONNX writes a `Conv` with two inputs. Only `Conv1x1` gets this, because only those layers need it. With a
bias everything runs as now, to the last bit.

**ONNX:** `Reshape`, `Transpose`, the turning with tables of cosines and sines as constants, `MatMul`, `Softmax`, `MatMul` and back. A table of
more than 128 MB for one example is cut into groups of rows, because a browser's graphics interface refuses larger pieces *(from memory)*.
Mintbeats had to do the same by hand, 8 bands at a time.

**Too large is refused at the start** (rule 5 of D4). Today the memory of the graph is taken at the first step (T:203), and nothing compares it with the
card. The constructor will:

1. add up weights, gradients, moments, average, intermediate results and tables;
2. compare that with the **free memory of the card itself**, and throw with all of these sizes if it does not fit;
3. **take all of it at once**, so that no other program can take it between the check and the first step;
4. look at the free memory again: it must have gone down by about as much.

Trying to take it is not enough. On Windows a request that is too large can succeed with ordinary memory. A trial of the owner in PyTorch seemed to do
that: steps took seconds instead of 0.4 s, without an error. I could find no function for free memory in ILGPU 1.5.3, so this takes one call to CUDA of our
own. It holds for every network, and for `CreateForward`. Because making a trainer now takes the memory, **working out the sizes alone** becomes a
function of its own, for `graph-bench memory` and for the early total of §4.10.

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

### 4.10 Keeping less for the way back

The table of attention is not the largest thing. One result of 128 × 62 × 517 for batch 4 takes 33 MB in 16 bits, and a block keeps many. The
feed-forward layers, with 4 times the channels as in the published code, keep the most. *Calculated* for the network of rule 4 in D4:

| | As in §4.6 to §4.8 alone | With the savings below |
|---|---|---|
| Kept by 5 blocks | 5.3 to 5.9 GB | **3.6 to 4.3 GB** |
| Tables | 0.13 | 0.13 |
| The two ends: bands, GLU, loss | about 0.8 | about 0.8 |
| Weights, gradients, moments, average (7.7 million weights) | about 0.15 | about 0.15 |
| Gradients on their way | not calculated | not calculated |

The range depends on whether `RmsNorm` has to keep its input as well as its result.

- **GELU is made again.** Only its input is kept. On the way back the layer behind it gets the result again, **from the same stored 16-bit numbers and with the
  same kernel**, so the same bits.
- **The gate of a head is kept once**, not 32 times: `GateHeads(gate, heads, channels, height, width)`, a product in which one number counts for a whole head. An
  operation like the others, with its place in ONNX (`Reshape`, `Mul`, `Reshape`).
- **The result must be the same to the last bit** as when everything is kept, in 32 and in 16 bits. An internal switch keeps everything, for that test.

**The limit is 5.5 GB for everything together** (owner). By this calculation it is close, so the total is worked out as soon as the operations describe
themselves, without the card. **If batch 4 does not fit, the rule becomes batch 2 with the gradients of two batches added up** (#81). Nothing in this network normalizes
over the batch, so that is the same gradient except for rounding. Both totals go in §10. Recomputing whole blocks is
[#94](https://github.com/MintPlayer/MintPlayer.AI/issues/94) and not part of this.

## 5. Decisions

The plan follows these unless the owner says otherwise.

| | Question | Default, and why |
|---|---|---|
| **D1** | Are #90 to #92 built now? Their texts say that they can wait for the comparison of the designs | **Yes**: the owner asked for all eight in one pull request (2027-01-02). They come last |
| **D2** | What is the gradient of `RmsNorm` at a place with only zeros? | **Zero.** PyTorch's formula multiplies by 10¹² there, which would ruin a step. Everywhere else ours is PyTorch's |
| **D3** | Do image operations also accept `[N, C, H, W]`? | No. They take sizes as arguments, and the ONNX writer puts a `Reshape` where it is needed |
| **D4** | What does attention have to do before this is merged? | **Decided by the owner (2027-01-02): correct, safe and within the memory; speed does not block.** The rules are below the table |
| **D5** | Who replaces `SplitGrowth.cs` and `RecordedGraph` in MintPlayer.Spark, and when? | **Decided by the owner (2027-01-02): this pull request is built and merged first, and a new version released. Right after that, the work in MintPlayer.Spark moves to that version in its own pull request.** Nothing is changed in Spark from here. That `SplitGrowth` can be replaced is proved on a temporary copy, as in D3 of M77 |
| **D6** | Must a published BS-RoFormer be loadable? | **Decided by the owner (2027-01-02): yes.** So a norm per band, `Conv1x1` without bias, a GLU per band and the positions of rotary_embedding_torch, proved with a small network of that shape from PyTorch: the same output and gradients. This goes further than the eight issues ask. Converting a real file and training Mega 53 at full size stay out |
| **D7** | Is recording without computing the normal way? | No, an option. It changes the starting statistics of a network with `BatchNorm2D` |
| **D8** | How do 5 blocks fit? | **Decided by the owner (2027-01-02): by keeping less per layer** (§4.10), tested with a feed-forward of 4 times the channels. Recomputing whole blocks is #94 |

**For whoever moves MintPlayer.Spark to the new version (D5):** `RecordedGraph` has to go **in the same change**. It reads the private fields
`<Data>k__BackingField` and `_backwardFn` of `Tensor` by name, and throws `MissingFieldException` when #86 removes one. `GradMode.ShapesOnly()` takes its place. `SplitGrowth`
can go at the same time, with `ChannelMap`, `Net2Net.Widen` and `Net2Net.Quiet`. The trainer now takes its memory when it is made.

**The rules of D4. These block the merge; if one cannot be met, stop and ask:**

1. Output and gradients match PyTorch in 32 and in 16 bits, within the limits of §7, which are written down before anything is built.
2. The same answer on every path, within those limits: with and without NVIDIA's libraries, on the CPU, and for pieces of any size, also
   when the last one is smaller.
3. Safe in 16 bits: large scores do not overflow in the softmax. Tested with extreme values, not only with random ones.
4. A whole training step of a network with 5 blocks (time and bands, feed-forward of 4 times the channels, batch 4, 62 bands, 517 moments, 4 heads of 32,
   16 bits) takes **at most 5.5 GB** of the 6 GB card, **measured**; if batch 4 cannot, then batch 2 with two batches added up (§4.10). The table is never kept whole, so what is kept grows with the length of the sound and not with its square.
5. What does not fit says so **before the training starts**, with the sizes in the message, and the memory is taken when the trainer is made. It never quietly uses a smaller batch, another
   precision or an approximation.

**Speed does not block:**

- A whole training step is measured next to PyTorch, on the same card and with the same sizes, with and without NVIDIA's libraries. All numbers go in §10.
- Slower than twice PyTorch: one round on the slowest kernel, then merge, and file an issue with the measurements and the command that repeats
  them. It says: *"Must be solved or consciously accepted by the owner before a long training with attention begins."*
- Correctness is never given up for speed.
- The operation, its description and the saved files say nothing about how it is calculated (pieces, libraries, precision of the tables), so that a faster
  kernel can replace it later.

## 6. Spikes

Throwaway code stays out of the pull request; the results go in §10. **S2, S3, S5 and S6 need the RTX 3060 to themselves. Since 2027-01-02 it is assigned
to the work in MintPlayer.Spark, so they wait until the owner gives it free**, as do `graph-hash` on the card and all tests with `MINTPLAYER_TEST_GPU=1`. S1, S4, S7 and S8 need
no card.

| | Question | Method | Decides |
|---|---|---|---|
| **S1** | What really holds the recorded tensors? | Weak references to the results of `SplitterNet`, before and after: dictionaries emptied, and then the steps without `node` | Whether §4.2 (1) is complete, before all steps are rewritten |
| **S2** | `BandLinear`: a loop or one kernel? | 62 bands to 128 and back, 517 rows, batch 4: ways A and B, forward and both gradients, and A with cuBLAS | Way A or B. **A stays if it takes at most 1.5 times as long as B** |
| **S3** | What does `Permute` cost, and can attention read channels that lie far apart? | 128×62×517, batch 4, all orders that the networks use; one attention product with the numbers as they lie, and with them moved together first | The kernel; whether §4.8 works without moving numbers |
| **S4** | How exact are our `erf` and a small `RmsNorm`? | `erf` against 64 bits, from −10 to 10; `RmsNorm` in 16 bits with places that are silent or nearly so, and how many steps the loss scale then skips | The formula; whether 16 bits need a higher limit than 1e-12 |
| **S5** | What does attention cost, in which precision? | One layer along time and one along the bands, forward and backward: our kernels, cuBLAS in TF32, and 16 bits with tables in 32 and in 16. Does cuBLAS accept 16-bit input with a 32-bit outcome? | The precision of the tables; the numbers that the issue asks for |
| **S6** | And PyTorch? | The same layers and the whole `AttentionNet` in PyTorch, 32 and 16 bits, time and peak of memory, on the same day | Whether the issue about speed (D4) is needed |
| **S7** | Does ONNX Runtime accept the planned steps in opset 17? | Files written by hand: `Slice`, `ReduceL2` with attributes, `Softmax`, `Erf`, a `Reshape` with five axes, an unknown batch | §4.3 to §4.8 for ONNX |
| **S8** | Do 5 blocks fit in 5.5 GB? | The sizes alone, for the network of rule 4, batch 4 and batch 2. No card, as soon as all operations describe themselves | Batch 4, or batch 2 twice (§4.10) |

S1, S4 and S7 can run at once and come first. S2 and S3 go with their milestones, because their kernels are the spike. **S5 comes before the rest of
#92 is built.**

**When to stop and ask:** if one of the five rules of D4 cannot be met. Speed alone is no reason.

*For S6:* PyTorch 2.11.0 with CUDA 12.8, the version of M77, is in uv's cache on the owner's computer, as is rotary_embedding_torch 0.9.2.

## 7. Tests

- **The note network unchanged:** `graph-hash` on `master` and on the branch, on the CPU accelerator and on the card. The byte-for-byte ONNX
  test, the bits of `Conv2D` and the versions of the checkpoints stay as they are.
- **The shared test of M77** (`OnDeviceAndInOnnx`: autograd, graph, memory reuse on and off, ONNX written, run and read back) also gets
  finite differences, 16 bits, and, from #86 on, a recording without numbers, which has to give **the same bits** as an ordinary one (without `BatchNorm2D`).
- **Memory that was never written:** a test fills the memory of the graph with NaN before a step. Any gradient that is not
  cleared shows at once. This is for #88, but guards every operation.
- **PyTorch fixtures** in a new file, `bands_golden.json`, by a new script, one seed for each case. **The limits, set beforehand**, as the
  relative distance to PyTorch in 32 bits:

| | Output | Gradients |
|---|---|---|
| CPU | 1e-5 | 1e-5 |
| Card, 32 bits, our kernels or the libraries in full precision | 1e-5 | 1e-4 |
| Card, libraries with TF32 | 1e-3 | 1e-2 |
| 16 bits, every path | 1e-2 | 3e-2 |

  These are the limits of M77, where those paths existed; 1e-3 for the output with TF32 is new.

| | Also |
|---|---|
| #86 | Weak references; memory in use after recording the U-Net; `Data` of an empty result throws |
| #87 | There and back gives the same bits; a `Reshape` with two readers, before an activation, of a result that is also read itself, and as the output; an operation that divides its input differently, through ONNX |
| #88 | Both halves joined again; one half unused; two slices that overlap |
| #89 | One block against `WidthLinear`, bitwise on the CPU; sizes from 1 to 516; more than 6 and more than 36 blocks, for the joining |
| #90 | Only zeros, in 32 and 16 bits; numbers of which the sum of squares does not fit in 16 bits; `BandRmsNorm` with one band against `RmsNorm` after a `Permute`, and with bands from 1 to 516 |
| #92 | Against `scaled_dot_product_attention`, without positions and with those of rotary_embedding_torch; `Conv1x1` without bias, also after a training step; one head, one place, one row; pieces of every size give the same, also with a smaller last one, for which the size can be set from the tests only; **extreme scores** in 16 bits: above 65,504 before the softmax, all equal, one far above the rest, and very negative ones |
| Memory | Keeping less against keeping everything: output and gradients **bit for bit the same**, in 32 and 16 bits; a network that is too large throws when the trainer is made, with the sizes; after making one, the first step takes no more memory |
| `AttentionNet` | Output and all gradients as PyTorch's, for two different heads and unequal bands; the GLU per band against PyTorch's one layer and `glu` |
| #93 | Every layer widened by 2 and by 1.5; depthwise; `BatchNorm2D` while training and while used; skip connections of two widths; deeper with factor 0; no noise: the same output within 1e-5; the same seed: the same weights; after growing with noise, the loss does not jump and goes on falling |

- **By hand on the card:** all of it with `MINTPLAYER_TEST_GPU=1`, and with the libraries.

Type-check along the way; the full suite once, at the end, **with the filter of CI**: `dotnet test -c Release --filter "Category!=Slow&Category!=Determinism"`.

**Observation (2027-01-02):** the suite was first started without that filter, beside a training on the same computer, and stopped after 24 minutes. Its log had
been silent since the fourth minute, while the tests kept about two processors busy. The likely reason is the tests marked `Slow`, which train
whole agents; that no test hung was not shown, because the run was stopped. The test step of CI on `master` takes 2.5 minutes. The classes that
this work touches, 127 tests, took 48 seconds in two parts side by side.

## 8. Milestones

All land in the one pull request. An operation goes through all places of §4.1 before the next begins.

| | Content | Issue | Spikes |
|---|---|---|---|
| **M78.0** | Guards: the hashes of `master`; the wider shared test; the NaN test on today's operations; the first three spikes | | S1, S4, S7 |
| **M78.1** | `Reshape`, `Permute`, and the sizes in ONNX | #87 | S3 |
| **M78.2** | `SliceChannels` | #88 | |
| **M78.3** | `BandLinear` and its layer | #89 | S2 |
| **M78.4** | `MixerNet` as a whole: fixture, graph, 16 bits, ONNX. **Everything for the `mixer` design is ready** | #87–#89 | |
| **M78.5** | The graph lets go; `GradMode.ShapesOnly()`, for the three new operations too; memory before and after | #86 | |
| **M78.6** | `ChannelMap`, wider and deeper; the small U-Net; the temporary copy of Mintbeats' training | #93 | |
| **M78.7** | `RmsNorm`, `BandRmsNorm`, and growing for `RmsNorm` | #90, D6 | |
| **M78.8** | `Gelu` | #91 | |
| **M78.9** | `Conv1x1` without bias; `GateHeads`; keeping less; taking the memory at the start; the sizes of 5 blocks; `Attention`: CPU and fixture, then the card, positions, the libraries, 16 bits, ONNX | #92, D4, D6, D8 | S5, S8 |
| **M78.10** | `AttentionNet` as a whole, with two kinds of heads; `graph-bench` for both networks; memory and time beside PyTorch | #90–#92 | S6 |
| **M78.11** | The hashes again, all tests on the card, the full suite once; docs: `ARCHITECTURE.md` §9 and its table of changes, `PYTORCH_COMPARISON.md`, `PLAN.md`, the results in §10 | all | |

The order of M78.1 to M78.3 is the owner's. Operations after M78.5 are written for recording without numbers at once.

## 9. Scope

**Out:**

- The new splitter itself: the choice of the design, its training and its scores. That is Mintbeats' work.
- Changes in MintPlayer.Spark (D5); converting the file of a published network, and training one at full size (D6).
- Layers without a bias other than `Conv1x1`.
- Recomputing whole blocks ([#94](https://github.com/MintPlayer/MintPlayer.AI/issues/94)).
- Masks, dropout, and queries and keys of different lengths in attention; a cache for generating text.
- Growing the moments of AdamW; growth on a schedule for convolution networks (`GrowthPlateau` can already say when).
- A network's file split for the browser, or in 8 or 4 bits. Mintbeats does that in Python.
- The chess and cube trainers. They do not use this graph.

**A known limit, not solved here:** a training state recognises its network by the sizes of its weights only. Two networks that differ only in
their heads, in positions, or in the order of their axes look the same.

## 10. Results of the spikes

| | Result | So |
|---|---|---|
| **S1** (2027-01-02, after M78.5 instead of before it) | Weak references to every recorded result of the note network, the U-Net and `MixerNet`, with a training graph and a graph for use, in 32 and in 16 bits: after compiling and a garbage collection **none is alive**. It took both: the dictionaries emptied, and no lambda that uses a tensor | §4.2 (1) is complete. The test stays (`RecordingTests`) |
| **S4** (2027-01-02) | `Gelu` with formula 7.1.26 in double: at most 2.1e-7 off between −10 and 10, its gradient 7.0e-8. In 32 bits within the 1e-5 of the output | The formula stays, one for the processor and the card |
| **S7** (2027-01-02, with the real writer instead of files by hand) | ONNX Runtime takes all planned steps in opset 17, for any batch, and gives the same within 1e-5; attention also with its rows in groups, down to one | §4.3 to §4.8 as planned |
| **S8** (2027-01-02, without a card) | The network of rule 4 with 10.8 million weights and 62 bands of 8 to 516 numbers, 16 bits. **Batch 4: 4.02 GB for everything**, of which 3.77 for results and tables (0.12 for the tables). Batch 2: 2.13 GB. With everything kept: 6.17 and 3.20 GB | **Batch 4 stays**; the limit is 5.5 GB. The card confirms it: below |
| **S2** (2027-01-02, on the card like all below) | Way A, a loop over the bands. Way B was not built. In a step with batch 4 and our own kernels the largest two groups of band products take 31 and 29 ms of 2,879; in `mixer` with cuBLAS all 340 products together 18.5 of 236 | Way A stays. That is less than the spike asked, because there is no comparison with B |
| **S3** | `Permute`: 25 of 1,196 ms in `attention`, and the largest item in `mixer`, 40 of 236 ms, both with batch 4 and the libraries | It stays. A piece of attention is moved together first, so its products never read numbers that lie far apart |
| **S5** | Batch 4, 16 bits, cuBLAS: products 575 ms, softmax 188, its way back 78, moving the pieces 76, of 1,196 ms. The products include those of the other layers. Only tables in 32 bits were measured | Tables in 32 bits. The ones in 16 bits would save 63 MB of 4 GB |
| **S6** | The table below | The issue about speed is needed: #96 |

**Rule 4, measured:** `attention` with batch 4 in 16 bits takes **4.04 GB**: the card had 5.01 GB free when the trainer was made, and 0.97 after three steps.

**A whole step beside PyTorch** (2.11, cu128), 16 bits, RTX 3060 Laptop, middle of 9 steps, and of 9 for PyTorch:

| | Batch 2 | | Batch 4 |
|---|---|---|---|
| PyTorch | 379 ms, 4.52 GB taken | 1 | did not finish 4 steps in 100 s; it seems to need more than the card has |
| With cuBLAS | 602 ms, about 2.1 GB | 1.6 | 1,181 ms, 4.04 GB |
| Our kernels | 1,319 ms, and **1,236** after the one round of D4 | 3.3 | 2,615 ms before that round |
| `mixer` with cuBLAS and cuDNN | | | 224 ms |

32 bits were not compared. The one round: the product kernel took blocks of 80 rows, so that 128 rows cost as much as 160. It now chooses blocks that waste less.
That made the slowest kernel 28% faster, and the bits are the same.

**All tests of the classes that this work touches pass on the card:** 134 with our kernels, and 150 with the libraries. They found two things, both solved:

- The check after taking the memory refused a tiny network, because another test gave memory back at that moment. It now only judges amounts that matter (more than about 70 MB).
- With the libraries in 16 bits, the gradient of a weight is added up in 16 bits, and did not fit at the scale with which a training starts. A training skips such a step
  and halves the scale, so the test now lets the trainer find its scale first. The limits are unchanged.

**More is made again than §4.10 planned.** The results of `RmsNorm`, `BandRmsNorm` and `GateHeads` also follow in one step from what their own way back
keeps anyway, so they are not kept either. That is why batch 4 needs less than the 3.6 to 4.3 GB for the blocks that were calculated.

**A piece of attention is lifted out of the 16-bit images into 32 bits**, in all paths. So the question in S5 whether cuBLAS accepts 16 bits with a 32-bit
outcome no longer matters, and no score can become too large. With `HalfPrecision`, `NvidiaLibraries.FullPrecision` therefore counts for attention.

**`SplitGrowth.Grow` can be replaced, bit for bit** (D5), shown on a temporary copy of Mintbeats' network: 16 cases (wider by 1.5 and by 2, deeper, both at once;
with and without noise; with and without `Apart`), 144 to 340 weights each, **none different**. What is left there is about 30 lines that say which layer has which map.

**The test network `mixer` was changed once.** One of its targets lay 1.9e-4 from the answer, where 16-bit numbers are 4.9e-4 apart, and the gradient of
an L1 loss is a sign. The targets now keep a distance of 0.01; the limits of §7 were not touched.

**The guard of M78.0**, made with the code of `master`, twice the same, on the CPU accelerator:
`7B36478E5A0C7BC37C758EDBE5B80BE3803F234364306CC6033B2C1385DB17C8`, as in M77. The finished branch gives the same on the CPU accelerator. On the card it gives `92134D5BA6A0C5A6B5FB0D3294E4F9738368B884382F82963658BF3D59E2A6C7`, the same as `master` in M77.
