# Architecture & Contributor Guide

A map of **where things live and how they fit together**, for anyone making changes to this
from-scratch C# reinforcement-learning library. It complements the other docs rather than repeating them:

- **[prd/PRD.md](prd/PRD.md)** — *why* the project exists and its design goals.
- **[prd/PLAN.md](prd/PLAN.md)** — the milestone roadmap (what was built when, and why).
- **[OPTIMIZATIONS.md](OPTIMIZATIONS.md)** — the performance/capability ledger (CPU & GPU compute, residency, training efficiency — done and not-pursued, with rationale).
- **[ADDING_A_GAME.md](ADDING_A_GAME.md)** — the end-to-end checklist for adding one new game (env → service → controller → DI → frontend).
- **[PYTORCH_COMPARISON.md](PYTORCH_COMPARISON.md)** — what PyTorch does better, what this library is for, and when to use which.
- Feature/game PRDs under **[prd/](prd/)** (Suika, NoisyNets, …) — the *why* and history behind specific subsystems.

This file is the **code map**: the subsystems, the checkpoint/file formats, the wire protocol, and "where to change things" for common tasks.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Core — tensors, autograd, NN, backends, RNG](#2-core--tensors-autograd-nn-backends-rng)
3. [Environments — the game/task layer](#3-environments--the-gametask-layer)
4. [Trainers & algorithms](#4-trainers--algorithms)
5. [Checkpoints, model store & file formats](#5-checkpoints-model-store--file-formats)
6. [Live "Watch AI" WebSocket protocol](#6-live-watch-ai-websocket-protocol)
7. [Web playground & deployment](#7-web-playground--deployment)
8. [Training & comparing models (workflow)](#8-training--comparing-models-workflow)
9. [Game solving stacks — deep dives](#9-game-solving-stacks--deep-dives) (Rubik's Cube · Rush Hour · 2048)
10. [Client-side game engines (human play)](#10-client-side-game-engines-human-play)
11. [Console demo, Bench & source-generated DI](#11-console-demo-bench--source-generated-di)
12. [Tests & conventions](#12-tests--conventions)
13. [Where to change things — quick map](#13-where-to-change-things--quick-map)

---

## 1. Repository layout

Pure managed C#, `net10.0`, no Python / no libtorch / no native binaries (one exception: `AllowUnsafeBlocks`
for pointer pinning in the managed GEMM — still 100% managed). Five **published SDK libraries** ship in
lockstep; the apps and tools are unversioned.

```
MintPlayer.AI.ReinforcementLearning.sln
├── src/
│   ├── …Core/             Tensors + tape autograd, Adam, NN modules, compute-backend seam,
│   │                      seeded RNG, agents, trainers, planning, checkpoints, model store.   [SDK]
│   ├── …Environments/     The games: GridWorld, FrozenLake, CartPole, MountainCar, Snake,
│   │                      2048, RushHour, RubiksCube, Suika (+ inference search helpers). [SDK]
│   ├── …Campaigns/        The ITrainingCampaign implementations (self-play, DQN-score, imitation,
│   │                      DAVI) + shared training plumbing, per-game subfolders (PLAN M46.1).
│   ├── …Hosting/          AIHost.CreateBuilder + DI (IModelStore, TimeProvider, CampaignRunner). [SDK]
│   ├── …Ilgpu/            Optional GPU backend (ILGPU → CUDA/OpenCL/CPU). Plugs under autograd. [SDK]
│   ├── …Ilgpu.Hosting/    DI glue: services.AddGpuBackend() (AdaptiveBackend CPU+GPU routing).   [SDK]
│   ├── RLDemo.Console/    CLI demo — watch agents learn & play; --save/--load checkpoints.      [app]
│   └── RLDemo.Web/        ASP.NET Core host + embedded Angular SPA playground (Watch AI/Play).  [app]
├── tests/…Tests/          xUnit: solve-threshold gates, determinism, web API contract tests.
├── tools/
│   ├── …Lab/              Per-game CLI entry points for the campaigns + A/B & search-eval harnesses.
│   ├── …Bench/            Performance benchmarking harness.
│   └── *_levels.py        Level-pack importers — they WRITE the embedded `levels/*.json`; never hand-edit
│                          those. `blockdude_ti_levels.py` reads TI-83+/84+ `.8xv` packs (vendored under
│                          `tools/blockdude/`) and is imported by `blockdude_levels.py`.
├── models/                Shipped checkpoints (Git LFS, *.ckpt) — seeds the web app & A/B baselines.
└── docs/                  PRDs, PLAN, OPTIMIZATIONS, ADDING_A_GAME, and this guide.
```

**Versioning.** `src/Directory.Build.props` holds a single `<RLNetVersion>` (e.g. `0.3.0`); the five SDK
libraries set `<Version>$(RLNetVersion)</Version>` so the whole SDK releases in lockstep. Bump it once per
release. Reference graph: `Environments`→`Core`; `Campaigns`→`Core`+`Environments`+`Ilgpu`; `Hosting`→`Core`;
`Ilgpu`→`Core`; `Ilgpu.Hosting`→`Ilgpu`; the apps/tools reference what they need and stay unversioned.
(`Campaigns` is not packed yet — it ships to nuget.org once the M46.3 DI registration surface lands.)

---

## 2. Core — tensors, autograd, NN, backends, RNG

A tape-based autograd `Tensor` whose math is routed through an `IComputeBackend` seam, so the same NN code
runs on a multithreaded CPU backend or an optional ILGPU/CUDA GPU backend. Determinism is preserved by a
bitwise-identical parallel row decomposition on CPU.

| Path (`src/…Core/`) | Role |
|---|---|
| [`Numerics/Tensor.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/Tensor.cs) | Tape autograd: forward ops record parents + a backward closure; `Backward()` runs them in reverse topological order, accumulating `Grad`. `GradMode.NoGrad()` (thread-local) disables recording. |
| [`Numerics/IComputeBackend.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/IComputeBackend.cs) | The seam: GEMM (+ transpose variants), elementwise `Map`/`MapBackward`, reductions (`Sum`, `LogSoftmax`, `Gather`, `HuberLoss`, `LayerNorm`). Forward ops **write**; backward ops **accumulate**. (`ManagedBackend`, the CPU impl, lives here.) |
| `Numerics/ManagedBackend` (in [`IComputeBackend.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/IComputeBackend.cs)) | Pure-managed CPU backend (`TensorPrimitives` SIMD). Large GEMMs partition output rows across `Parallel.For` workers (no reduction → bitwise-identical to sequential); `maxDegreeOfParallelism` caps it. |
| [`Nn/Adam.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/Adam.cs) | Adam with bias correction; mutable `LearningRate`; `ClipGradNorm`. |
| [`Nn/Modules.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/Modules.cs) | `IModule` (`Forward`/`Parameters`), `IValueNet` (`InputSize`/`CloneStructure`/`CopyFrom`/`GrowInput`), `Linear`, `Mlp`. |
| [`Nn/DuelingQNet.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/DuelingQNet.cs) | Shared trunk → value + advantage heads, `Q = V + (A − mean A)`; optional noisy heads; plain→noisy promotion (`ToNoisy`). |
| [`Nn/NoisyLinear.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/NoisyLinear.cs) | Factorized-Gaussian noisy layer (μ + σ⊙ε; ε is a non-grad constant resampled per step — learned σ only). |
| [`Nn/ResidualMlp.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/ResidualMlp.cs) | Deep residual value net (LayerNorm blocks) + Net2WiderNet hidden-width growth (`WidenTo`). |
| [`Nn/NetTransfer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/NetTransfer.cs) | Generic, function-preserving weight transfer: exact param copy (`CopyParameters`, behind every `CopyFrom`) + input-dimension growth (`TransferGrownInput`, behind `IValueNet.GrowInput`). |
| [`Random/Xoshiro256StarStar.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Random/Xoshiro256StarStar.cs) | Version-stable PRNG (never `System.Random`); `GetState`/`SetState` for checkpointing. |
| [`Random/SeedSequence.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Random/SeedSequence.cs) | One master seed → independent streams via `RngStreams` (`Environment`, `Policy`, `Init`, `Buffer`, `Evaluation`, `Noise`, …). |
| [`src/…Ilgpu/`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/) | GPU backend: tiled shared-memory GEMM ([`IlgpuBackend.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/IlgpuBackend.cs), device-addressable — one instance per accelerator); [`AdaptiveBackend.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/AdaptiveBackend.cs) enumerates **all** CUDA GPUs (`.Gpus`, M45), routes generic autograd GEMMs to CPU-or-primary-GPU by a MAC threshold, and falls back to CPU when no device is present. Generic GEMMs only cross the threshold for large nets (cube); the chess conv path instead uses **device-resident** forward/trainer objects ([`DeviceConvPolicyValueNet`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceConvPolicyValueNet.cs)/[`DeviceConvResidualTrainer`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceConvResidualTrainer.cs)) that bypass the global backend. |

```csharp
// Numerics/Tensor.cs — every op records a backward closure run in reverse during Backward()
public Tensor MatMul(Tensor other) {
    Backend.Current.Gemm(Data, other.Data, data, m, k, n);                // forward (routed)
    return MakeResult(data, [m, n], [this, other], result => () => {
        if (NeedsGrad)        Backend.Current.GemmTransposeB(result.Grad!, other.Data, Grad!, m, k, n);
        if (other.NeedsGrad)  Backend.Current.GemmTransposeA(Data, result.Grad!, other.Grad!, m, k, n);
    });
}
```

`Backend.Current` is a settable global (default `ManagedBackend`); set it once at startup to switch
compute. Algorithm code never changes when you swap backends.

**Weight transfer ("keep the work").** Four function-preserving transforms let a trained net carry over instead of
retraining from scratch; the *generic* ones live in `NetTransfer`, the *structure-specific* ones on their nets:
`IValueNet.GrowInput(n)` (wider input — new features zero-init, identical output on the old ones; for when an env's
observation gains features), `ResidualMlp.WidenTo(w)` (wider hidden, Net2WiderNet), `DuelingQNet.ToNoisy()`
(plain→noisy exploration), and `CubePolicyNet.PolicyAsMlp()` (extract the policy trunk). All transfer **weights
only** — the caller rebuilds the optimizer (Adam moments are keyed to the parameter set) and, for `GrowInput`, starts
from a fresh replay buffer (stored transitions hold old-width observations).

---

## 3. Environments — the game/task layer

Every environment implements a Gymnasium-faithful contract. The **terminated-vs-truncated split** is the
key correctness detail: *terminated* = a true terminal state (bootstrap value 0); *truncated* = an external
cutoff (time limit) where the value target **must still bootstrap** from the final observation. Conflating
them is the classic silent DQN bug.

| Interface (`src/…Core/Environments/`) | Purpose |
|---|---|
| [`IEnvironment<TObs,TAct>`](../src/MintPlayer.AI.ReinforcementLearning.Core/Environments/IEnvironment.cs) | `Reset(seed)` / `Step(action)` → `StepResult` (`Observation`, `Reward`, `Terminated`, `Truncated`, `Info`); `ObservationSpace`/`ActionSpace`; `RenderString()`. |
| [`Space.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Environments/Space.cs) | `BoxSpace` (continuous ℝⁿ), `DiscreteSpace` (0..N−1). |
| [`IActionMaskProvider`](../src/MintPlayer.AI.ReinforcementLearning.Core/Environments/IActionMaskProvider.cs) | `CurrentActionMask()` → per-state legal actions; trainers filter exploration **and** the TD-target argmax. |
| [`IStatefulEnvironment`](../src/MintPlayer.AI.ReinforcementLearning.Core/Environments/IStatefulEnvironment.cs) | `SaveState()`/`RestoreState()` — opaque `byte[]` snapshot for bitwise-exact resume. |
| [`IRestartableEnvironment<TObs>`](../src/MintPlayer.AI.ReinforcementLearning.Core/Environments/IRestartableEnvironment.cs) | `IStatefulEnvironment` + `CurrentObservation()` — lets a trainer begin an episode from a restored snapshot (reverse-curriculum). |

| Game | Obs dims | Actions | Notes |
|---|---|---|---|
| CartPole | 4 | 2 | Bit-exact Gymnasium port. |
| MountainCar | 2 | 3 | Momentum-building control. |
| Snake | 177 | 4 | Egocentric 9×9 patch + scalars + **flood-fill** free-cell reachability (anti-self-trap). |
| Suika | 89 | 14 | Suika merge physics (**single-source solver** — one `.pg` → C# + TS, see §10); reward shaping (training-only); big-fruit position inputs; see below. |
| CrazyFruits | 448 | 112 | Match-3 (M49): 6 one-hot fruit planes + would-match plane; **hard mask = match-producing swaps only**; deadlock reshuffles in-engine (mask never all-false); single-source `.pg` engine incl. the scripted random/greedy/expectimax-1 tiers. |
| Tetris | 854 | 40 | **Afterstate macro-actions** (M54): action = rot·10+col hard drop; obs = 200 board bits + piece one-hots + **sixteen** 40-wide per-action planes (M57.1 widened the M54 Dellacherie basis from six; planes 0-5 are still that basis); **the mask CAN go all-false = top-out = terminated** (unlike every other game); full NES rules (levels, ×(level+1) scoring, gravity curve) + a rising-garbage mode (per-cell garbage identity masks); single-source `.pg` engine incl. random/Dellacherie/della-search/net/net-search tiers; trained with **dense all-action regression** toward the widened evaluator at **γ=0.995**; the resume state says **n-step 1**, not the 3 the PRD and the Lab default claim (M62.4 — the recipe survives only inside the checkpoint, which is why `LabHost` now writes `<dataDir>/invocation.txt`). **M62 adds a reachability layer:** the tap budget (DAS 6 / hypertap 5 / rolling 3 frames per shift) decides what is LEGAL, not merely attractive — `simulateReach` walks the piece down against the real stack and returns both legality and the **input timeline the browser pilot replays**, so the placement you watch is the one the AI chose. Opt-in via `setReachEnforced`, so the default path and the parity checksum are untouched. **Known gap:** the evaluator tetrises but the net does not (exact argmax 18–51% tetris-rate, distilled net ~3%), and the retrain is blocked until the training recipe is re-measured. |
| 2048 | 16 | 4 | Log-scaled tiles; action masking. |
| RushHour | 72 | 32 | Two 6×6 planes; puzzle-per-episode; BFS oracle for imitation. |
| BlockDude | 1181 | 4 | Sokoban-with-gravity (M58). **Egocentric** obs — a 21×13 window over 4 planes + an 8×5 coarse density map (walls and blocks as separate channels) + 9 scalars — so the width is CONSTANT for every board size, which is what makes a size curriculum possible: the 29×19 level 11 produces the same shaped tensor as an 8×6 training board. Single-source `.pg` engine + exact BFS oracle. Moves are IRREVERSIBLE, so a misplaced block can make a level unsolvable. |
| LunarLockout | — | robots×4 | 5×5 slide-to-collision puzzle (M58). Exhaustively solvable, so it ships an exact oracle rather than a trained net; single-source `.pg`. |
| RubiksCube | 324 | 12 | One-hot stickers; inverse-move masking; curriculum depth. |
| GridWorld / FrozenLake | 16 | 4 | Tabular; value-iteration ground truth for tests. |

**The static `BuildObservation` pattern.** Observation construction is a *static* method so the live
serving path feeds the net the **byte-identical** observation the policy trained on. When you change an
observation, you change it in exactly one place and bump the net's input width (the model-load guard rejects
a stale-width checkpoint). **Suika goes further (M32):** its `BuildObservation` — plus the net forward
pass and the depth-3 search — are single-sourced in `suika_solver.pg` (see §10), so the *same* code runs
in C# and, transpiled, in the browser. `SuikaEnv.BuildObservation` is now a thin delegate to the
generated core.

---

## 4. Trainers & algorithms

Model-free trainers (off-policy DQN, on-policy PPO, tabular) live in `Core/Training`; planning over a
learned value net lives in `Core/Planning`; inference-time **search** lives next to each game in
`Environments`.

| Path | Role |
|---|---|
| [`Core/Training/DqnTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/DqnTrainer.cs) | Double/Dueling DQN: target net, replay buffer, ε-greedy **or** NoisyNets, n-step returns, optional reverse-curriculum starts. Single-file CleanRL-style reference. |
| [`Core/Training/ReplayBuffer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/ReplayBuffer.cs) | Circular `(s,a,r,s′,terminated, next-mask)` store. Stores `terminated` **only** (never the combined done flag). |
| [`Core/Training/NStepAccumulator.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/NStepAccumulator.cs) | Folds n-step returns before buffering: reward → Σ discounted next-n; bootstrap → γⁿ. Handles terminal vs truncation at episode ends. |
| [`Core/Training/PpoTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/PpoTrainer.cs) | PPO: vectorized envs, GAE(λ), clipped surrogate, orthogonal init, LR anneal. |
| [`Core/Training/Evaluator.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/Evaluator.cs) | Greedy evaluation runner (returns, lengths, success rate). |
| [`Core/Planning/Mcts.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/Mcts.cs) | AlphaZero-style **two-player PUCT MCTS** over an `IZeroSumGame` + a two-headed policy/value net. `Search` is the sequential (batch-1) path; `SearchBatched` adds **virtual-loss batched leaf inference** (evaluate a wave of leaves in one `Forward` — the GPU-utilization path). Used by **chess + connect-4 self-play** (`SelfPlayCampaign`). |
| [`Core/Planning/ValueIterationTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/ValueIterationTrainer.cs) | Teacher-free deep approximate value iteration (DAVI / DeepCubeA style) over a forward model. |
| [`Core/Planning/ValueGuidedSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/ValueGuidedSearch.cs), [`GreedyValuePlanner.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/GreedyValuePlanner.cs) | Weighted-A\* / greedy solve over a learned cost-to-go. `SolveBatched` scores a whole round of successors in one forward — **always prefer it**; the per-node `Solve` under-feeds the matrix multiply, and moving Block Dude onto the batched path alone took it 6/15 → 7/15 on the same weights. |
| [`Core/Planning/PolicyBeamSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/PolicyBeamSearch.cs) | Policy-ranked beam search — **the tier for solutions that are too DEEP for a node budget**. Costs `width × depth` instead of holding a growing frontier, so a 900-move solution is in range where no A\* budget reaches it (Block Dude: 8/15 → **10/15**, adding two levels no other tier solves). Ranked by cumulative log-π alone, which is valid because every candidate sits at the same depth. **Incomplete** — a pruned solution is gone — so it complements the A\* searches rather than replacing them. |
| [`Core/Planning/PolicyValueSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/PolicyValueSearch.cs) | The same batched search using **both** heads: `f = g + weight·h + policyWeight·surprise`, where surprise is the accumulated −log π of the moves that reached a node. For nets whose policy head is better trained than the value head (imitation / expert iteration), which is the usual case. Reduces exactly to `ValueGuidedSearch.SolveBatched` at `policyWeight = 0`. **The prior biases order, it never prunes** — a hard policy mask can make a solvable problem unsolvable. |
| [`Environments/Suika/SuikaSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Suika/SuikaSearch.cs) | Depth-1→3 forward search; known current+next maximize, the 3rd ply is an **expectimax chance node** over the unknown fruit. |
| [`Environments/Game2048/Expectimax2048.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Game2048/Expectimax2048.cs) | Expectimax over the n-tuple afterstate value (chance node = the random tile spawn). |
| [`Environments/RubiksCube/CubePolicySearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubePolicySearch.cs), [`CubeValueSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubeValueSearch.cs) | Beam / value-guided search over the cube nets. |

**Two distinct neural-search families — not duplicates.** Chess/connect-4 use **`Mcts`** (two-player PUCT over
`IZeroSumGame`, two-headed net); the cube uses **`ValueIterationTrainer` + `ValueGuidedSearch`/`GreedyValuePlanner`**
(single-agent value iteration / beam over `IDeterministicModel`, scalar cost-to-go net). Different algorithm, game
seam, and net shape, so they share no search code. Both independently need to **batch the net forward during search**
for GPU throughput, but by different mechanisms: MCTS collects a wave of leaves via virtual loss (`Mcts.SearchBatched`);
the cube fans out successors and scores them through an injected batched/GPU-**resident** forward (`ITargetForward` +
`Ilgpu/DeviceMlp`, weights staying on-device). The chess conv net now has its resident analogue too —
`Ilgpu/DeviceConvPolicyValueNet` (M43), behind the two-headed `Core/Nn/IPolicyValueForward` seam — so both families'
GPU inference is resident (weights on-device, only the batch crosses the bus); it plugs into `Mcts.SearchBatched` via
`SelfPlayCampaign`'s forward factory when `--gpu` is set. The chess **training** step is resident too —
`Ilgpu/DeviceConvResidualTrainer` (M44) behind `Core/Nn/IPolicyValueTrainStep` (the training dual of the forward seam):
resident fwd→backward→clip→Adam, ~24× the host-span train step on an RTX 3060 (only 2 new device kernels; the softmax−π
/ tanh-MSE head grads are computed host-side, since the repo keeps transcendentals off the device). And self-play
**generation shards across every CUDA GPU** (M45): `--gpu` auto-uses all detected devices, `SelfPlayCampaign` holds one
resident forward per GPU and routes each game by index, one resident trainer runs on GPU 0, and trained weights fan out
to all forwards per chunk. See [`GPU_RESIDENT_CONV_PRD.md`](prd/GPU_RESIDENT_CONV_PRD.md) (M43),
[`GPU_RESIDENT_CONV_TRAINER_PRD.md`](prd/GPU_RESIDENT_CONV_TRAINER_PRD.md) (M44),
[`MULTI_GPU_SELFPLAY_PRD.md`](prd/MULTI_GPU_SELFPLAY_PRD.md) (M45).

**`DqnOptions` knobs** (defaults in `DqnTrainer.cs`): `Hidden` `[64,64]`, `Gamma` `0.99`, `LearningRate`
`1e-3`, `BufferCapacity` `50k`, `BatchSize` `64`, `WarmupSteps` `1000`, `TrainEvery` `1`, `TargetSyncEvery`
`500`, `Epsilon` `LinearSchedule(1→0.05 over 10k)`, `MaxSteps` `100k`, `MaxGradNorm` `10`, `DoubleDqn`
`true`, `Dueling` `false`, `NoisyNets` `false` (implies Dueling), `NStep` `1`, `StartStates`/`StartStateProb`
(reverse-curriculum), `EvalEvery`/`EvalEpisodes`, `SolveThreshold`, `DenseTargets`/`DenseTargetWeight`
(γ=0-only dense all-action regression — every legal action regressed toward a caller-supplied target so a
wrong action RANKING costs loss; Crazy Fruits reads targets off its shaped observation plane, PLAN M51).

```csharp
// DqnTrainer.cs — the TD target (n-step aware, masked, terminated-only bootstrap)
double gammaN = Math.Pow(options.Gamma, options.NStep);
int best = /* argmax over LEGAL next actions of the online net (Double DQN) */;
double bootstrap = batch.Terminated[i] || best < 0 ? 0 : gammaN * targetQ.Data[i * actions + best];
targets[i] = (float)(batch.Rewards[i] + bootstrap);   // y = Rₙ + γⁿ·(1−terminated)·Q_target(s′,a*)
```

```csharp
// SuikaSearch.cs — search amplifies a (capped) reactive net WITHOUT retraining; leaf value is injected
public int ChooseColumn(SuikaWorld world, int current, int next) { … }   // MaxDepth 1|2|3, TopK / TopK2 pruning
```

**Inference search is the headline lever for Suika**: the reactive net plateaus (it can't plan), and
depth-2→3 forward search took watermelon-rate 0% → 30% → 50% with **no retraining** — the net is only the
search's leaf evaluator. See `prd/SUIKA_IMPROVE_PRD.md`.

---

## 5. Checkpoints, model store & file formats

All checkpoints are versioned binary with a shared magic header; the model store keeps one *current*
checkpoint per `(environment, algorithm)` so training never restarts from scratch.

| Path (`src/…Core/Checkpoints/`) | Role |
|---|---|
| [`CheckpointFormat.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/CheckpointFormat.cs) | Magic `"RLNC"` (`0x434E4C52`) + kind string + `int32` version; primitives for floats/ints/bools/RNG; `ReadHeader` validates and returns the version for back-compat branching. |
| [`DqnTrainingState.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/DqnTrainingState.cs) | Full training state (kind `dqn-state`): nets, optimizer, replay buffer, RNGs, obs, env snapshot, n-step window. |
| [`DuelingQNetCheckpoint.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/DuelingQNetCheckpoint.cs) / [`MlpCheckpoint.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/MlpCheckpoint.cs) / [`ResidualMlpCheckpoint.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/ResidualMlpCheckpoint.cs) | Per-architecture net weights (tagged via `QNetCheckpoint`). |
| [`AdamCheckpoint.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/AdamCheckpoint.cs), [`ReplayBufferCheckpoint.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/ReplayBufferCheckpoint.cs) | Optimizer moments / algorithm-agnostic transition payload (embedded header-less in `dqn-state`). |
| [`ModelStore.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/ModelStore.cs) | `IModelStore` + `FileModelStore`: files named `<envId>.<algoId>.ckpt` under a root dir; atomic save (temp + rename). |
| [`TrainingDirectoryLock.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Checkpoints/TrainingDirectoryLock.cs) | Exclusive claim on a `--data` directory so two runs can never interleave their CSV and checkpoints (M57; it happened). An **OS file handle** (`FileShare.None` + `DeleteOnClose`), not a PID file, so a hard kill cannot strand the directory — which matters because a running `Lab.exe` locks build outputs and gets killed routinely. Acquired in `LabHost.Run`; read-only modes (`--eval-only`, `--baselines`) skip it. The failure message names the holding pid and its full command line. |

**`dqn-state` on-disk order** (after `magic+kind+version`): `Online` net → `Target` net → `Adam` →
`ReplayBuffer` → `PolicyRng` → `BufferRng` → `NoiseRng` *(v≥3)* → `CurrentObs` → `StepsCompleted` →
`LastLoss` → `LastEval` → `EnvState` (len-prefixed, −1 = none) → n-step accumulator *(v≥4)*. Version history:
**v2** type-tagged nets, **v3** + NoiseRng (NoisyNets), **v4** + n-step accumulator window.

**`dueling-q` on-disk order**: `InputSize` → hidden sizes → `Actions` → `Noisy` bool *(v≥2)* → each
parameter tensor's floats. (v1 loads as non-noisy.)

**Evolving a format safely** — bump the version constant, append new fields at the end, read them
conditionally, default sensibly for old files:

```csharp
int version = CheckpointFormat.ReadHeader(reader, Kind, Version);
// …read existing fields in order…
if (version >= 4 && reader.ReadBoolean())
    state.Accumulator = NStepAccumulator.Load(reader, …);   // older files: null → trainer makes a fresh one
```

**Git LFS.** `.gitattributes` has `*.ckpt filter=lfs diff=lfs merge=lfs -text`; shipped nets live in
`models/` (e.g. `models/suika.dqn.ckpt`) and seed the web app + serve as A/B baselines.

---

## 6. Live "Watch AI" WebSocket protocol

The "Watch AI" mode is **server-authoritative**: the backend owns the env, the policy, and the clock; the
browser is a pure renderer with no game timer (this avoids client/server timer races — see
`prd/` web-interaction notes). Endpoints accept both **GET (HTTP/1.1 Upgrade)** and **CONNECT (HTTP/2
Extended CONNECT, RFC 8441)** so the socket works under HTTP/1.1 and HTTP/2.

- **Suika (M32) and Snake (M33) no longer use the server at all.** Each game's entire AI — physics,
  observation, net forward pass, and its planner (Suika's depth-3 search; Snake's M34 look-ahead search and
  the M48 Hamiltonian safety-cycle mode) — is single-sourced in its `.pg` and runs **in the browser** (a
  `*Director` over the generated TS core + the shipped `wwwroot/models/*.ckpt`). There is **no** controller, no
  `/api/<game>` WebSocket, and no server-side net for either — per-viewer server cost is zero. See §10.
- **Suika's AI runs in a Web Worker, and the worker owns the game (M53).** Its depth-3 search costs 784
  clone+settle rollouts and ~3920 forward passes per drop — 0.97–5.7 s, growing +240 ms per fruit on the
  board. Run inline in the rAF callback that froze the whole tab once per drop. Now
  `suika-ai.worker.ts` is the **authority**: it plays think → settle with no animation pacing and
  streams decided drops (`suika-ai-protocol.ts`), staying 4 ahead of the viewer, while
  `SuikaDirector` only *replays* them. The replay is exact because both sides run the same
  deterministic generated physics — the wire carries `(tier, column, substeps)`, not a trajectory, and
  `substeps` is what keeps the two worlds in lockstep. This is why the search config stays at the full
  `depth 3 / topK 5 / topK2 2`: the worker is what makes keeping it affordable. See
  `prd/SUIKA_WATCH_AI_STALL_PRD.md`.
- **Suika's "Demo" button (M75)** replays a fixed drop list (`suika-demo-plan.ts`) through a normal
  `SuikaGame`. Changing the physics or fruit radii invalidates it: `suika-demo.spec.ts` fails, and
  `tools/suika_demo_search.mts` generates a new one.
- Games that still stream (see the remaining `*Controller`s) follow the pattern below.

```csharp
// streaming controller pattern — 503 until the model is loaded, then stream
[AcceptVerbs("GET", "CONNECT", Route = "live")]
public async Task Live() {
    if (!HttpContext.WebSockets.IsWebSocketRequest) { Response.StatusCode = 400; return; }
    if (model.Agent is null)                         { Response.StatusCode = 503; return; }   // still loading
    using var socket = await HttpContext.WebSockets.AcceptWebSocketAsync();
    await EpisodeStreamer.RunAsync(socket, env, act, frame, tickMs, …);
}
```

Frames are JSON (`JsonSerializerDefaults.Web`). The client polls `GET /api/<game>/status` → `{status, error}`
(`loading|ready|failed`) to gate the UI, then opens the socket.

```ts
// *-api.ts — plain fetch + WebSocket; no HttpClient, no environment.ts
connectLive(onFrame, onClose): WebSocket {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const s = new WebSocket(`${proto}://${location.host}/api/<game>/live`);
  s.onmessage = e => onFrame(JSON.parse(e.data)); s.onclose = onClose; s.onerror = onClose;
  return s;
}
```

---

## 7. Web playground & deployment

`src/RLDemo.Web` is an ASP.NET Core host that **embeds and runs the Angular dev server itself** in
Development (via the SPA middleware in `Program.cs`) and serves a pre-built bundle in production. The web
process **never trains** — it loads shipped `models/*.ckpt` at startup (load-only) and serves them.

| Path | Role |
|---|---|
| [`RLDemo.Web/Program.cs`](../src/RLDemo.Web/Program.cs) | Host, SPA dev-server middleware, model-service DI, WebSocket setup, optional GPU backend. |
| [`RLDemo.Web/Services/`](../src/RLDemo.Web/Services/)`*ModelService.cs` | `IModelStartupService` — load a checkpoint at startup, **guard input width**, expose a `GreedyQAgent`, report `ModelStatus`. |
| [`RLDemo.Web/Controllers/`](../src/RLDemo.Web/Controllers/)`*.cs` | `/<game>/status`, `/<game>/live` (WebSocket), `/version` (build identity). |
| [`RLDemo.Web/ClientApp/src/app/`](../src/RLDemo.Web/ClientApp/src/app/)`<game>/` | Standalone Angular (signals) component per game: Play-Human (client loop) + Watch-AI (WebSocket); canvas render. |
| [`RLDemo.Web/ClientApp/src/app/screen-wake-lock.ts`](../src/RLDemo.Web/ClientApp/src/app/screen-wake-lock.ts) | Shared service: holds a Screen Wake Lock during Watch-AI so mobile screens don't sleep; reconnects the stream on foreground. |
| [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml) | Multi-stage build (Node build → `dotnet publish -p:EnableSpaBuilder=false` → ASP.NET runtime); VPS/Traefik deploy compose. |
| [`.github/workflows/`](../.github/workflows/) | [`pull-request.yml`](../.github/workflows/pull-request.yml) (build + `Category!=Slow` tests + `npm run build`), [`build-master.yml`](../.github/workflows/build-master.yml) (NuGet pack/push), [`playground-docker.yml`](../.github/workflows/playground-docker.yml) (image → GHCR → SSH deploy to VPS, writing `BUILD_SHA`/`IMAGE_DIGEST`/`DEPLOY_TIME`). |

```csharp
// *ModelService — load-or-fail; a stale-width checkpoint is rejected, the demo falls back to a heuristic
var net = DuelingQNetCheckpoint.Load(stream);
if (net.InputSize != SnakeEnv.ObservationSize) { Status = ModelStatus.Failed; return false; }
_agent = new GreedyQAgent(net, SnakeEnv.ActionCount); Status = ModelStatus.Ready;
```

> **Contributor note:** because the ASP.NET host runs the embedded Angular dev server, **do not run
> `ng serve` / `ng build` / `ng test` yourself** while the host is running — just `dotnet run` the web
> project and edit `ClientApp/src`; it live-reloads. The footer shows the deployed commit SHA + image digest
> (via `/api/version`) so you can confirm what's live on the VPS.

**Deploy flow:** PR (CI builds + tests + Angular build) → merge to `master` → `playground-docker` builds the
image to GHCR and SSH-deploys it to the VPS (`docker compose pull && up -d`); Traefik routes the domain.

### Gallery (submitted boards)

When a solver route succeeds (Rush Hour / Cube / 2048), the controller auto-appends the board + the AI/solver
response to a public, read-only **gallery**. `GalleryStore` (`Services/GalleryStore.cs`) writes one JSON file
per entry under `<data>/gallery/` (id = timestamp + short hash; atomic temp-write; corrupt files skipped on
read), so entries persist on the `playground-data` volume across deploys. `GalleryController` exposes
`GET /api/gallery` (newest first) and `GET /api/gallery/{id}`; the Angular `gallery/` component lists them and
links each to its game with a `?replay={id}` query param, which the game component loads to replay the solution.
No moderation — every solved board is auto-admitted; ids are validated (alphanumeric/`-`) against path traversal.

```csharp
// e.g. RushHourController after a solve — board + response captured for replay
gallery.Add("rushhour", $"{how} solved it in {trajectory.Length} moves (optimal {optimal})", board, response);
```

*Change it:* submission logic lives in each game's solve endpoint; storage format/location in `GalleryStore`;
list/replay UI in `gallery.ts` + the game component's `?replay=` handling.

---

## 8. Training & comparing models (workflow)

Training is a **campaign harness** (`ITrainingCampaign` + `CampaignRunner`) on a DI host (`AIHost`), driven
by per-game Lab CLIs. Two paradigms share one interface: **goal-reaching** (eval = solve rate; `IsComplete`
stops early) and **score-maximizing** (eval = mean return; runs to the wall-clock budget).

| Path | Role |
|---|---|
| [`Core/Training/ITrainingCampaign.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/ITrainingCampaign.cs) | `Resume` / `TrainChunk` / `Evaluate` / `Checkpoint` / `IsComplete` (+ `TryRunStandaloneEval`). |
| [`Core/Training/CampaignRunner.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/CampaignRunner.cs) | Wall-clock budget, eval/checkpoint cadence, resume lifecycle; **IO-agnostic** (calls an `OnEval` callback). |
| [`…Hosting/AIHost.cs`](../src/MintPlayer.AI.ReinforcementLearning.Hosting/AIHost.cs) | `AIHost.CreateBuilder(dataDir).Build()` → DI with `IModelStore`, `TimeProvider`, `CampaignRunner`. |
| [`…Ilgpu.Hosting/`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu.Hosting/) | `services.AddGpuBackend()` registers `AdaptiveBackend` (opt-in; only large nets benefit). |
| [`tools/…Lab/Program.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Program.cs) | `--game <name>` dispatch → per-game Lab. |
| [`tools/…Lab/SuikaLab.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Suika/SuikaLab.cs) (+ [`…Campaign.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/Suika/SuikaDqnCampaign.cs)) | Flag parsing + the campaign; flags incl. `--hours`/`--steps`/`--seed`/`--lr`/`--gamma`/`--nstep`/`--shape`/`--noisy`/`--curriculum`/`--ab`/`--search-eval`. |
| [`tools/…Lab/SuikaAb.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Suika/SuikaAb.cs) | Paired-seed A/B of two nets → mean±SD, paired Δ±SE, verdict. |
| [`tools/…Lab/SuikaSearchEval.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Suika/SuikaSearchEval.cs) | Same net, **search vs greedy** on paired seeds → score + max-tier distribution + watermelon count. |
| [`tools/…Lab/CampaignCli.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/CampaignCli.cs) | `ConsoleAndCsv(path)` — the `OnEval` IO bridge (console + CSV). |
| [`Core/Telemetry/NetworkTelemetry.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Telemetry/NetworkTelemetry.cs) | Live-network telemetry seam (**pull** model): `INetworkTelemetrySource` (`NetKind`/`SnapshotParameters()`/`Sample()`) + `NetworkInspector` (describes/snapshots any net from its parameter tensors; bounded ≤24² weight heatmap). Read-only — training stays bitwise-identical. Every campaign implements the source. |
| [`tools/…Lab/VizServer.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/VizServer.cs) + [`VizLauncher.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/VizLauncher.cs) | `--viz [port]` live viewer: an `HttpListener` on localhost serving one self-contained Canvas 2D page (node-link graph + heatmaps + **beginner hover tooltips**) + a **WebSocket** (`/ws`). Fully async (per-viewer `Channel` + async pump + async sample loop). `VizLauncher` is the shared flag handler, **gated to a Development environment**. Bidirectional-ready for future viewer→trainer controls. |

```bash
# Train (score-maximizing, resumable): writes <data>/<env>.dqn.ckpt (deployable, save-best) + .dqn-state.ckpt (resume)
dotnet run -c Release --project tools/MintPlayer.AI.ReinforcementLearning.Lab -- \
  --game suika --hours 2 --data ./data --seed 1 --lr 5e-4 --gamma 0.997 --nstep 3 --shape
# Resume: rerun the SAME command (auto-resumes from .dqn-state.ckpt; raises the absolute MaxSteps).

# Compare two nets (paired-seed A/B with a statistical verdict)
dotnet run -c Release --project tools/MintPlayer.AI.ReinforcementLearning.Lab -- \
  --game suika --ab --baseline ./models --data ./candidate --ab-episodes 200

# Search vs greedy on one net (does inference lookahead help?)
dotnet run -c Release --project tools/MintPlayer.AI.ReinforcementLearning.Lab -- \
  --game suika --search-eval --data ./data --depth 3 --topk 5 --topk2 2
```

**Grow the net mid-training (M37).** Function-preserving growth (Net2WiderNet/Net2DeeperNet) is factored into
`Core/Nn/Net2Net.cs` (`WidenTrunk` splits duplicated units' outgoing weights; `SetIdentity` inserts an identity layer)
and shared by every trainable net. `--grow` (`[16]→…→[128,128,128]` schedule, watch it in `--viz`) works for: **DQN**
games via `DuelingQNet.WidenTo`/`.Deepen` + `DqnGrowth` (rebuilds state via `DqnTrainingState.WithNetwork`); the
**imitation/EfficientCube policy nets** — `CubePolicyNet`/`RushHourPolicyNet` were refactored onto a shared
variable-depth `PolicyValueNet` core — via `PolicyGrowth` (their checkpoint is now v2 with a trunk-widths array; v1
shipped files still load). DAVI's `ResidualMlp` already grows width (`--auto-widen`/`--grow-to`). *Change it:* schedule
in `DqnGrowth.Stages`; operators in `Net2Net`. Networks of convolutions: see `Net2Net.Convolutions.cs` in §9.

**Watch a net train (M36).** Add `--viz [port]` to **any** game (`--game snake --viz`, bare = 5250; works for all six
`--game`s): the Lab hosts a localhost page that shows the net's topology + a live weight snapshot over a **WebSocket**
(`/ws`), so you watch the weights move from random init toward a policy in-browser — with hover tooltips explaining
each part. It's a **pull** model: each campaign implements `INetworkTelemetrySource`, and `VizServer`'s async sample
loop reads `SnapshotParameters()`/`Sample()` on a cadence. A source may also expose `InputLabels`/`OutputLabels` +
`SampleIo()` + `SampleActivations()` (default null) to name each neuron and stream its live value. Labels live on the
envs (`SnakeEnv`, `SuikaEnv`, `RubiksCubeEnv`, `RushHourBoard`); every neuron — input, hidden (each net exposes
`LayerActivations`), and output — shows a live value. The DQN games forward their actual `CurrentObs`; the
batch-trained nets (Cube/Rush Hour/DAVI) forward a fixed probe state (see `CubeViz`). The viewer attaches output
labels to the column matching their count (an action head can precede a value head) and draws labeled columns in full. Reading the parameter `float[]`s never mutates anything, so
a viz run is byte-identical to a no-viz one (SHA256-verified). The socket is **gated to a Development environment**
(`VizLauncher`); dev-only, never in the deployed web app. See `prd/NETWORK_VISUALIZER_PRD.md`. *Change it:* frame
contents/heatmap in `NetworkInspector`; each campaign's `SnapshotParameters()`/`Sample()`; page/tooltips/transport in
`VizServer`; the `--viz` gate in `VizLauncher`.

**Resume contract:** a campaign saves a *deployable* net (`<env>.dqn.ckpt`, **save-best guarded** for noisy
DQN eval) and a *full resume state* (`<env>.dqn-state.ckpt`: optimizer + replay buffer + RNG + env snapshot).
Re-running continues bitwise-identically. The cube's self-taught DAVI campaign has its own recipe in
[`tools/…/Lab/CUBE_CAMPAIGN.md`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Cube/CUBE_CAMPAIGN.md).

---

## 9. Game solving stacks — deep dives

Beyond the high-level trainer/search map (§4), three games have substantial multi-stage solving pipelines
worth their own walkthrough. (Suika's is in §4 + §6; CartPole / MountainCar / Snake are single-net.)

### Rubik's Cube solving stack

Three deployable solvers: a **Kociemba two-phase** C# port (always-available oracle, ≤22 HTM, also the
imitation teacher), a **Kociemba-imitation policy net** + beam search, and a **teacher-free DAVI value net**
(EfficientCube-style) + value-guided A\*. The website serves the teacher-free policy net by default.

| Path (`Environments/RubiksCube/` unless noted) | Role |
|---|---|
| [`RubiksCubeEnv.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/RubiksCubeEnv.cs) | 324-dim one-hot sticker obs, 12 quarter-turns, inverse-move mask, curriculum scramble depth. |
| [`Kociemba/`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/Kociemba/) + [`CubeSolver.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubeSolver.cs) | Two-phase oracle (pruning tables built once, thread-safe); ≤22 HTM. |
| [`FaceletCube.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/FaceletCube.cs) | 54-sticker model + quarter-turn cycles + Kociemba-string conversion. |
| [`CubeOracle.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubeOracle.cs) | Scramble → Kociemba solve → labeled `(state, action, dist)` trajectory for imitation. |
| [`CubePolicyNet.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubePolicyNet.cs) + [`CubePolicySearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubePolicySearch.cs) | Two-headed net (move logits + distance); greedy / A\* / **beam search** (~2000 wide). |
| [`CubeQSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubeQSearch.cs) | Q-guided A\* for the masked Double-DQN net. |
| [`CubeValueSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RubiksCube/CubeValueSearch.cs) (+ [`Core/Planning/ValueGuidedSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Planning/ValueGuidedSearch.cs)) | Batch-weighted A\* over a learned cost-to-go (~depth-15 optimal in budget). |
| [`Ilgpu/DeviceResidualMlp.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceResidualMlp.cs) + [`DeviceResidualTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceResidualTrainer.cs) | **GPU-resident** cube forward/train: weights stay on device, only batches cross the bus. |
| [`Ilgpu/DeviceConvPolicyValueNet.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceConvPolicyValueNet.cs) (M43) + [`DeviceConvResidualTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceConvResidualTrainer.cs) (M44) | **GPU-resident** two-headed chess conv forward + training step, behind `IPolicyValueForward`/`IPolicyValueTrainStep`; sharded across all GPUs by `SelfPlayCampaign` (M45). |
| `src/…Campaigns/Cube/` [`Davi`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/Cube/CubeDaviCampaign.cs) / [`Efficient`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/Cube/CubeEfficientCampaign.cs) / [`Imitation`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/Cube/CubeImitationCampaign.cs)`Campaign.cs` | The `--game cube-davi` / `cube-policy` / `cube` campaigns. |
| [`RLDemo.Web/Controllers/CubeController.cs`](../src/RLDemo.Web/Controllers/CubeController.cs) | `/solve` (Kociemba) and `/solve-efficient` (policy beam, GPU-resident forward w/ CPU fallback). |

The cube is the only game heavy enough to use the GPU backend (the small game nets stay on CPU). Full recipe +
wall-clock: [`tools/…/Lab/CUBE_CAMPAIGN.md`](../tools/MintPlayer.AI.ReinforcementLearning.Lab/Cube/CUBE_CAMPAIGN.md).
*Change it:* representation in `FaceletCube`/`RubiksCubeEnv`; search budgets in `Cube*Search.cs`; curriculum/LR
in the cube campaigns.

### Rush Hour solving stack

An exact **BFS oracle** labels states, an **imitation campaign** trains a two-headed policy/value net (with
DAgger on-policy mixing), and inference solves user boards with **greedy rollout → policy-guided A\*** (the value
head is the heuristic) — optimally on the boards tested.

| Path | Role |
|---|---|
| [`Environments/RushHour/RushHourEnv.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourEnv.cs) + [`RushHour.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHour.cs) | 72-dim two-plane obs, 32 actions (vehicle×dir), masking, puzzle-per-episode. |
| [`RushHourSolver.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourSolver.cs) / [`RushHourOracle.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourOracle.cs) | BFS optimal solver + full-graph labeler (forward + multi-source backward BFS → dist-to-goal + all-optimal-actions mask). |
| [`RushHourGenerator.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourGenerator.cs) | Seeded solvable-puzzle generator within a difficulty band. |
| [`RushHourPolicyNet.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourPolicyNet.cs) | Two-headed net (32 move logits + scalar distance), hidden 384. |
| [`RushHourPolicySearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/RushHour/RushHourPolicySearch.cs) | Greedy rollout (cycle-aware) + policy-guided A\* (`h` = value head). |
| [`src/…Campaigns/RushHour/RushHourImitationCampaign.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/RushHour/RushHourImitationCampaign.cs) | Soft-CE over the optimal-action mask + Huber distance; ~50% on-policy DAgger; resumable. |
| [`RLDemo.Web/Services/RushHourRollout.cs`](../src/RLDemo.Web/Services/RushHourRollout.cs) + [`Controllers/RushHourController.cs`](../src/RLDemo.Web/Controllers/RushHourController.cs) | `/analyze` (BFS optimal), `/solve` (greedy\|search\|dqn); returns AI + optimal trajectories for playback. |

*Change it:* obs in `RushHourBoard.WriteObservation`; net capacity in `RushHourPolicyNet`; oracle budget + DAgger
mix in the imitation campaign; A\* budget in `RushHourPolicySearch`.

### Block Dude — two training phases, and why the second exists (M58, M59)

Read **PLAN.md M59** before changing anything here: the phase-1 net solves **0/15 shipped levels** greedily, and
the reasons are measured rather than guessed (`WEBGAMES_RETIREMENT_PRD.md` §8.4a).

| File | Role |
|---|---|
| [`BlockDudeBoard.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/BlockDudeBoard.cs) | Board + `BlockDudeOracle`. The oracle runs a forward BFS then a **backward** BFS from won states, so `dist = -1` marks reachable-but-lost positions. |
| [`levels/blockdude-levels.json`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/levels/blockdude-levels.json) | The 15 shipped levels. Generated by `tools/blockdude_levels.py` — never hand-edit. |
| [`levels/blockdude-solutions.json`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/levels/blockdude-solutions.json) + [`BlockDudeSolutions.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/BlockDudeSolutions.cs) | **Human** solutions to all 15 levels, 3,870 moves. Ground truth for boards no exact solver reaches — and the repo's strongest engine regression suite. Human, never optimal. |
| [`src/…Campaigns/BlockDude/BlockDudeImitationCampaign.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/BlockDude/BlockDudeImitationCampaign.cs) | **Phase 1**: size curriculum over generated boards, labelled exactly by the oracle. `--phase 1`. |
| [`BlockDudeExpertIterationCampaign.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/BlockDude/BlockDudeExpertIterationCampaign.cs) + [`BlockDudeDemonstrations.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/BlockDude/BlockDudeDemonstrations.cs) | **Phase 2**: expert iteration on the SHIPPED levels via a reverse curriculum over the human solutions. `--phase 2`, ids `policy-xit*`. |
| [`BlockDudeSearch.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/BlockDudeSearch.cs) | Net-guided search over `Core.Planning`, batched. `Solve` = value head as the heuristic; `SolveWithPolicy` = value head **plus** the policy head as a prior; `SolveByBeam` = the long-level tier; `ZeroHeuristic` / `UniformPriors` = the controls, without which "solves N/15" cannot be attributed to the net at all. **In Environments, not Campaigns** — inference lives next to the net (as for Cube and Rush Hour) so the load-only web app can use it without referencing the training assembly. |
| [`BlockDudeGreedy.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/BlockDude/BlockDudeGreedy.cs) | Policy-alone rollout — **the shipped tier**: the net solves all 15 levels this way, one forward pass per move. `recordMoves` returns the line played (off by default; the gate runs thousands of rollouts and needs only the verdict). |
| [`RLDemo.Web/Services/BlockDudeModelService.cs`](../src/RLDemo.Web/Services/BlockDudeModelService.cs) + [`Controllers/BlockDudeController.cs`](../src/RLDemo.Web/Controllers/BlockDudeController.cs) | `POST /api/blockdude/solve` — the game page's "Watch AI". Greedy first, beam only as a fallback. Server-side (unlike Suika's in-browser net) because the checkpoint is 16 MB. Takes a GRID, not a level name, so a new level needs no server change. |
| `tools/…Lab/BlockDude/` `LevelBench` · `ValueCalibration` · `DemoProbe` | `--eval-levels [--search]`, `--value-calibration` (predicted vs exact distance, banded), `--demo-probe` (how far back search can still finish). |

*Change it:* obs in the `.pg` `buildObservation` (both twins regenerate); curriculum + gate in
`BlockDudeCurriculum` — **bump its `Version` if the gate metric changes**, it is mixed into the run fingerprint;
growth ladder in `BlockDudeGrowth`; phase-2 frontier behaviour in `BlockDudeExpertIterationOptions`.

*Watch-AI caveat:* the page's autoplay deliberately does **not** write to `played` or the `blockdude.solutions.v1`
localStorage archive. Those are the HUMAN recordings — the ground truth the net was trained on — and letting an
autoplay overwrite a hand-played line with the net's own would corrupt the data the game exists to collect.
Keep that guard if you touch `act()`.

### 2048 — n-tuple afterstate TD + expectimax

A classic **n-tuple TD(0)** learner (Szubert & Jaśkowski) over 17 lookup tables, paired with a test-time
**expectimax** that averages the learned value over the random tile spawn (the chance node). A generic masked
Double-DQN (`2048dqn`) is the NN baseline on the same env.

| Path (`Environments/Game2048/`) | Role |
|---|---|
| [`Game2048.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Game2048/Game2048.cs) / [`Env2048.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Game2048/Env2048.cs) | 4×4 exponent grid + spawn (2@0.9 / 4@0.1); 16-dim obs, 4 actions, masking. |
| [`NTuple2048Agent.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Game2048/NTuple2048Agent.cs) | **Afterstate** TD(0): 17 tables (4 rows + 4 cols + 9 2×2, 65 536 entries each); `ChooseMove` = argmax `r + V(afterstate)`. |
| [`Expectimax2048.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Game2048/Expectimax2048.cs) | Search over `V`: max nodes (pick move) alternate with chance nodes (avg over spawn); depth-1 default (~1.9× greedy); transposition-memoized. |
| [`Services/Game2048ModelService.cs`](../src/RLDemo.Web/Services/Game2048ModelService.cs) + [`Controllers/Game2048Controller.cs`](../src/RLDemo.Web/Controllers/Game2048Controller.cs) | Loads the `2048/ntuple` table checkpoint; `/solve` runs expectimax on user boards. |

**Afterstate vs state value:** the agent learns `V(after)` — the board *after* the slide/merge but *before* the
random spawn — so the uncontrollable spawn is factored out; the TD target is `r + V(after)`, undiscounted (γ=1,
total-score objective). Expectimax reintroduces the spawn as an explicit chance node at search time.
*Change it:* tile patterns in `BuildTuples`; learning rate `Alpha`; depth/pruning in `Expectimax2048`; reward
form in `Env2048.Step`.

### Any recorded network on the card — hearing notes (M76), splitting music (M77)

A network that is no game trains on the card too. The first one hears notes in music, for Mintbeats; its training, its
clips and what surrounds it are in MintPlayer.Spark (`libs/music/note-hearing`), which uses the packages of this
repository. The general parts are here. Background, decisions and measurements:
[`prd/CONV_GRAPH_TRAINER_PRD.md`](prd/CONV_GRAPH_TRAINER_PRD.md). What a U-Net needs, such as one that splits music into parts,
came with M77: [`prd/UNET_GRAPH_PRD.md`](prd/UNET_GRAPH_PRD.md). Bands, attention, and growing for networks of convolutions came with
M78: [`prd/BANDS_ATTENTION_GROWTH_PRD.md`](prd/BANDS_ATTENTION_GROWTH_PRD.md).

| Path | Role |
|---|---|
| [`Ilgpu/DeviceGraphTrainer.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceGraphTrainer.cs) · [`DeviceGraph.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceGraph.cs) · [`IlgpuBackend.Graph.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/IlgpuBackend.Graph.cs) | **Trains any recorded network on the card.** Run it once on the CPU with a batch of one; the graph behind the loss becomes a list of kernels, with memory that is given out again as soon as nothing reads it. It knows the operations that describe themselves with a `TensorOp` and refuses others beforehand. `Step` also takes several batches for one update, and `LastLosses` gives each loss of a sum. It takes all its memory when it is made, and refuses with the sizes when the card has not enough; `Measure` only works them out ([`DeviceMemory.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceMemory.cs)). |
| [`Ilgpu/DeviceGraph.Attention.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/DeviceGraph.Attention.cs) · [`IlgpuBackend.Attention.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/IlgpuBackend.Attention.cs) · [`IlgpuBackend.Bands.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/IlgpuBackend.Bands.cs) | Attention on the card, one head of one example at a time, always in 32 bits, so that its tables do not grow with the batch. Also what is **made again on the way back instead of kept** (`IsMadeAgain`): results that follow in one step from what is kept anyway. |
| [`Core/Numerics/TensorImageOps.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/TensorImageOps.cs) · [`TensorUNetOps.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/TensorUNetOps.cs) · [`TensorBandOps.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/TensorBandOps.cs) · [`TensorAttention.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/TensorAttention.cs) · [`TensorOp.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Numerics/TensorOp.cs) | The operations on images with their gradients on the CPU, and the descriptions by which the card and ONNX know them. Layers around them: `Core/Nn/ConvLayers.cs`. Record a large network within `GradMode.ShapesOnly()`: it then gets sizes and descriptions, but calculates nothing. |
| [`Core/Nn/Net2Net.Convolutions.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/Net2Net.Convolutions.cs) · [`ChannelMap.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Nn/ChannelMap.cs) | Fills a larger network of convolutions with what a smaller one knows: a `ChannelMap` says where each channel comes from, `Net2Net.Widen` fills a layer, `Net2Net.Quiet` makes a new block add little. |
| [`Ilgpu/IlgpuBackend.Nvidia.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu/IlgpuBackend.Nvidia.cs) | **Optional:** NVIDIA's cuBLAS and cuDNN for products and convolutions (`DeviceTrainingOptions.Libraries`). Not in the package; whoever wants them points to their folder. |
| [`Core/Onnx/OnnxNetwork.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Onnx/OnnxNetwork.cs) | Writes a recorded network as ONNX, and reads the weights of one. Matrix convolutions are `[inputs, outputs]` here and turned round there. A network may have several inputs, each with a name. |
| [`Tests/Networks/NoteNet.cs`](../tests/MintPlayer.AI.ReinforcementLearning.Tests/Networks/NoteNet.cs) | The note network as an example: how a network is defined, recorded (`NoteNetTraining`) and compared with PyTorch. [`SplitterNet.cs`](../tests/MintPlayer.AI.ReinforcementLearning.Tests/Networks/SplitterNet.cs) is the same for a U-Net with two inputs, several outputs beside each other and a sum of losses. [`MixerNet.cs`](../tests/MintPlayer.AI.ReinforcementLearning.Tests/Networks/MixerNet.cs) and [`AttentionNet.cs`](../tests/MintPlayer.AI.ReinforcementLearning.Tests/Networks/AttentionNet.cs) divide a sound into bands; the second has the shape of the published BS-RoFormer. |

**Options of the trainer**, all off by default, so that the default gives the same bits as before:
`HalfPrecision` keeps the results of layers in 16 bits (half the memory); `Libraries` uses NVIDIA's; `ReuseBuffers: false` is
to compare with. **Kernels** take the kind of number (`Full`, `Small`) as a type argument, so there is one set of them; what a
sum, a weight or a statistic is stays `float`. **Speed:** `new IlgpuBackend(false, profile: true)` and `TakeProfile()` give the time per
kernel, and the Bench tool has `graph-bench` (time and memory of a step) and `graph-hash` (whether a change left the trained
numbers the same, to the bit).

---

## 10. Client-side game engines (human play)

"Play yourself" runs **entirely in the browser** — a pure-TS engine per game ticks on `requestAnimationFrame`
(canvas games) or `setInterval` (turn-based), no backend in the loop. The browser rules mirror the C# training
env so human and AI obey identical mechanics. Suika goes furthest: its **physics is literally the same code
as the C# env** — one MintPlayer.Polyglot `.pg` transpiled to both (callout below) — while the others are thin
logic modules mirroring the C# envs by hand.

| Path (`RLDemo.Web/ClientApp/src/app/`) | Role |
|---|---|
| `suika/suika_solver.ts` | **Generated (gitignored) — do not edit.** Emitted by `dotnet build` from `suika_solver.pg` (repo-root `pgconfig.json` include rules; same for every `*_solver.ts` twin below): `PgSuikaWorld` physics **plus** the whole inference path — `buildObservation`, `PgDuelingNet.forward`, `chooseColumn` (depth-3 search). Edit the `.pg` and build. |
| [`suika/suika-net.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-net.ts) | Parses the shipped `.ckpt` binary (mirrors the C# `DuelingQNetCheckpoint` reader) → builds `PgDuelingNet`. The one inference piece that isn't Polyglot (binary I/O). |
| [`suika/suika-director.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-director.ts) | **Client-side "watch AI"** (M32): a real-time state machine that runs the generated physics + `chooseColumn` over the loaded net locally — replaces the retired server WebSocket stream. Emits `SuikaFrame`s ([`suika-frame.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-frame.ts)) for `renderFrame`. |
| [`suika/suika-physics.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-physics.ts) | Thin **`FruitWorld` facade** over the generated core — **not the physics**. Re-adds host-only surface: `onMerged` (exact, from the core's merge list), `onLanded` (host-side approximation), and per-fruit `mergeBorn`/age via a side-table. Edit the `.pg`, not this. |
| `suika/` [`game`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-game.ts) · [`render`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-render.ts) · [`audio`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-audio.ts) · [`fruits`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-fruits.ts) | Rules + localStorage; Canvas 2D art + HUD + letterbox scaling; Web Audio; the 11-tier merge catalog (render/scoring; a second copy of the catalog also lives inside the `.pg`). |
| [`suika/suika.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika.ts) (component) | Fixed-timestep rAF loop, pointer aim/drop, `mode` signal (human ↔ watch), fullscreen. |
| [`snake/`](../src/RLDemo.Web/ClientApp/src/app/snake/) `snake_solver.ts` (generated, gitignored) · [`snake-net.ts`](../src/RLDemo.Web/ClientApp/src/app/snake/snake-net.ts) · [`snake-director.ts`](../src/RLDemo.Web/ClientApp/src/app/snake/snake-director.ts) · [`snake-renderer.ts`](../src/RLDemo.Web/ClientApp/src/app/snake/snake-renderer.ts) · [`snake.ts`](../src/RLDemo.Web/ClientApp/src/app/snake/snake.ts) | Snake, fully client-side (PLAN M33/M34/M48): generated engine + `PgSnakeNet` + BOTH planners (edit `snake_solver.pg` and build) — `chooseActionSearch` (M34 look-ahead) and `chooseActionCycle` (M48 Hamiltonian safety cycle). Director takes a `'search' \| 'cycle'` strategy and emits `SnakeAiFrame`s. **Renderer (M35 + M60):** one uniform-width round-cornered tube stroked through interpolated cell centres, rAF-glided across the 120 ms tick and **parked at `p ≥ 1`** (a resting board costs no frames); plus the **cycle overlay** — the full loop as a 5 px `#3a4154` hairline (a `Path2D` cached on `(cycleEpoch, cell)`) with the head→food arc overdrawn in `#ffd479` at 0.45, flashing once for 300 ms whenever the plan changes. Drawn *under* the tube, which is load-bearing: the body is a contiguous run behind the head on the cycle, so the head→food arc always lies on non-body cells and is never occluded. The board sizes its backing store to its real CSS width (`tetris.ts` pattern), so drawing units are CSS px. |
| [`snake-logic.ts`](../src/RLDemo.Web/ClientApp/src/app/snake/snake-logic.ts), [`mountaincar-logic.ts`](../src/RLDemo.Web/ClientApp/src/app/mountaincar/mountaincar-logic.ts), [`game-2048-logic.ts`](../src/RLDemo.Web/ClientApp/src/app/game-2048/game-2048-logic.ts), [`rush-hour-logic.ts`](../src/RLDemo.Web/ClientApp/src/app/rush-hour/rush-hour-logic.ts) | Browser-side rules for human play, mirroring the C# envs. |
| [`cube/cube.ts`](../src/RLDemo.Web/ClientApp/src/app/cube/cube.ts) | Three.js scene + manual turns + Kociemba/AI solver playback. |
| [`draughts/`](../src/RLDemo.Web/ClientApp/src/app/draughts/) `draughts_solver.ts` (generated, gitignored) · [`draughts-net.ts`](../src/RLDemo.Web/ClientApp/src/app/draughts/draughts-net.ts) · [`draughts-director.ts`](../src/RLDemo.Web/ClientApp/src/app/draughts/draughts-director.ts) · [`draughts.ts`](../src/RLDemo.Web/ClientApp/src/app/draughts/draughts.ts) | Draughts/checkers, fully client-side (the chess M40 pattern, PLAN M47.5): generated engine + **conv tower** + MCTS twin (edit `draughts_solver.pg` and build — the first CONV net in the browser); `.ckpt` parser for kind `selfplay-pv-conv` (byte reference: `DraughtsNetParityTests`); director (play + AI-vs-AI watch, tier manifest `wwwroot/models/draughts-difficulties.json`); board component. |
| [`crazy-fruits/`](../src/RLDemo.Web/ClientApp/src/app/crazy-fruits/) `crazyfruits_solver.ts` (generated, gitignored) · [`crazyfruits-net.ts`](../src/RLDemo.Web/ClientApp/src/app/crazy-fruits/crazyfruits-net.ts) · [`crazy-fruits-game.ts`](../src/RLDemo.Web/ClientApp/src/app/crazy-fruits/crazy-fruits-game.ts) · [`crazy-fruits-director.ts`](../src/RLDemo.Web/ClientApp/src/app/crazy-fruits/crazy-fruits-director.ts) · [`crazy-fruits.ts`](../src/RLDemo.Web/ClientApp/src/app/crazy-fruits/crazy-fruits.ts) | Crazy Fruits match-3, fully client-side (PLAN M49): generated engine incl. the scripted tiers + `PgCfDuelingNet` (edit `crazyfruits_solver.pg` and build); `.ckpt` parser for kind `dueling-q` (byte reference: `CrazyFruitsNetParityTests`); animating host driving the engine's **stepwise move API** (swap → clearStep → collapse → finishMove); watch director (tiers Random/Greedy/Specials-greedy/Expectimax/Expectimax-2/net, with a stale-ckpt guard: input width ≠ observation width → expectimax fallback, PLAN M51.1); component with **unified pointer input** (drag-swap + tap-tap — one path for mouse and touch). |
| [`tetris/`](../src/RLDemo.Web/ClientApp/src/app/tetris/) `tetris_solver.ts` (generated, gitignored) · [`tetris-net.ts`](../src/RLDemo.Web/ClientApp/src/app/tetris/tetris-net.ts) · [`tetris-game.ts`](../src/RLDemo.Web/ClientApp/src/app/tetris/tetris-game.ts) · [`tetris-director.ts`](../src/RLDemo.Web/ClientApp/src/app/tetris/tetris-director.ts) · [`tetris-render.ts`](../src/RLDemo.Web/ClientApp/src/app/tetris/tetris-render.ts) · [`tetris.ts`](../src/RLDemo.Web/ClientApp/src/app/tetris/tetris.ts) | Tetris, fully client-side (PLAN M54): generated engine — NES rules, garbage identity masks, scripted tiers, `PgTetDuelingNet` and BOTH search tiers (edit `tetris_solver.pg` and build); `.ckpt` parser for kind `dueling-q` (byte reference: `TetrisNetParityTests` via the facade's `LoadNet`); animating host with TWO drive modes over one lock path — human micro-play (NES gravity curve, wall/floor-kick rotation, soft-drop hygiene) and watch macro-placements (cosmetic glide); director (tiers Random/Dellacherie/Della-search/Net/Net+search, stale-ckpt fallback to Dellacherie); component with keyboard + pointer input, Esc pause that hides the field, and auto-pause on window blur/tab hide. **M62:** the watch pilot no longer re-derives a route — it REPLAYS the engine's input timeline on the NES frame clock, so a piece locking short of target is a logged error rather than a silent substitution (it used to hard-drop wherever it stood after two blocked inputs, quietly playing a different placement than the one chosen). Defaults are **Dellacherie + search** and **rolling**, with reachability enforced; page controls add start level (0/9/15/18/19/29), the input technique (DAS/hypertapping/rolling) and the post-29 variant (authentic / halt-at-39 / CTWC 2×ks). CCW rotation is **Z or Shift** (Ctrl triggers Windows' magnifier). |
| [`block-dude/`](../src/RLDemo.Web/ClientApp/src/app/block-dude/) `blockdude_solver.ts` (generated, gitignored) · [`block-dude-render.ts`](../src/RLDemo.Web/ClientApp/src/app/block-dude/block-dude-render.ts) · [`block-dude.ts`](../src/RLDemo.Web/ClientApp/src/app/block-dude/block-dude.ts) | Block Dude, fully client-side (PLAN M58): generated engine **and exact BFS oracle** from `blockdude_solver.pg` — the same code that labels training data also runs here. Levels are fetched from `wwwroot/levels/blockdude-levels.json`, the very bytes the Environments assembly embeds. Renderer: fused full-bleed terrain, the carryable block as the only rounded/inset element, a five-rectangle figure whose facing is a brow notch (readable at a 22px cell, where an eye dot is sub-pixel), walk 110ms, climb up-THEN-across 150ms, falls accelerating as n·p². **M62:** the level picker sits ABOVE the board (the stage has no fixed aspect ratio — it is bound per level, 19×8 … 29×19 — so anything below it shifted on every level change), and **Enter** advances to the next level once the current one is solved. |
| [`lunar-lockout/`](../src/RLDemo.Web/ClientApp/src/app/lunar-lockout/) `lunarlockout_solver.ts` (generated, gitignored) · [`lunar-lockout-render.ts`](../src/RLDemo.Web/ClientApp/src/app/lunar-lockout/lunar-lockout-render.ts) · [`lunar-lockout.ts`](../src/RLDemo.Web/ClientApp/src/app/lunar-lockout/lunar-lockout.ts) | Lunar Lockout, fully client-side (PLAN M58): generated engine + exact oracle, so the in-page **hint is the same BFS that verified every shipped level's move count**. Rockets aim by pointer position and launch on release; an ILLEGAL direction never rotates the glyph, which is the primary teaching of "the board edge is not a backstop". Renderer exposes a narrow `hover()` entry point beside `push(snapshot)` so per-frame aim state never allocates a snapshot. |
| [`screen-wake-lock.ts`](../src/RLDemo.Web/ClientApp/src/app/screen-wake-lock.ts) | Shared service: holds a screen wake lock during watch-AI; re-acquires on foreground. |

Each component has a `mode` signal: `'human'` (browser timer) vs `'watch'` (server WebSocket stream).
Conventions: plain `fetch`/`WebSocket` (no `HttpClient`/`environment.ts`), standalone components + signals,
canvas loops run **outside** Angular's zone.
*Change it:* game rules → the `*-logic.ts` (keep the C# env in sync — see the PRD-sync comments); render/input →
`*-render.ts` or the component; new game → add a folder + route (+ server controller/service).

**Single-source Suika physics (MintPlayer.Polyglot).** The Suika solver is written **once** in
[`…/Environments/Suika/polyglot/suika_solver.pg`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Suika/polyglot/suika_solver.pg)
and transpiled to **C#** (build-time via the `MintPlayer.Polyglot.MSBuild` PackageReference → `obj/`, wrapped by the
public `SuikaWorld` **facade**) and to **TypeScript** (`suika_solver.ts` in ClientApp, wrapped by the
`FruitWorld` **adapter**). Both targets are byte-identical (f64). Since Polyglot **0.8.1** both emissions happen in
the **same `dotnet build`**: the repo-root `pgconfig.json` declares `targets: [csharp, typescript]` and routes each
game's TS twin into its ClientApp folder via `include` rules. Neither generated side is committed anymore — the
`.cs` lives in `obj/`, the `.ts` twins are **gitignored** (`*_solver.ts`, and `__polyglot_std_*.ts` for the library parts they share) and regenerated by any build of
RLDemo.Web (it project-references Environments), so they cannot drift from the
`.pg`. **To change the physics, edit the `.pg` and build** — never the generated `.cs`/`.ts` or the facades'
physics; the facades hold only host glue (events, rendering hooks, RNG, state I/O). See
`…/Suika/polyglot/README.md` and
[`prd/POLYGLOT_SUIKA_PRD.md`](prd/POLYGLOT_SUIKA_PRD.md).

**Writing `.pg` — toolchain and conventions** (all 7 solvers: chess, crazyfruits, draughts, suika,
mountaincar, snake, tetris). The pin is **`MintPlayer.Polyglot.MSBuild` 0.12.0**.

- **Constructors are `constructor(...)`, never `init(...)`** (renamed upstream in v0.9.8; the repo migrated
  2026-08-30). A stray `init(` fails with a misleading `expected a member` pointing at the *following* line —
  if you see that cascade, it is the constructor keyword, not a real syntax error.
- **Use the library, don't work around the language.** Since the move to 0.11.0 (2026-12-28) the solvers use its
  `HashMap`, `List.filled`, `removeRange`, `sortWith` and plain breadth-first queues; the hand-written versions of those
  are gone. Any note quoting compiler limits must name the version it was measured against.
- **A generated C# type lives in the namespace of its folder**, below the `sourceRoot` of `pgconfig.json`:
  `…Environments.Snake.Polyglot.PgSnakeEnv`. The Environments and test projects import those namespaces in their `.csproj`,
  so a new game needs one line in each. Top-level functions are in `<File>Module` (`CrazyfruitsSolverModule`).
- **A wrong list or array index throws in the browser too** (0.11), where it used to give `undefined`.
- **The CLI writes output only when content changes**, so an old mtime on a `*_solver.ts` twin is *not* evidence
  of staleness. Verify by transpiling to a scratch dir and diffing content.
- There is no `polyglot` on PATH and no `PolyglotTool` override here — MSBuild uses the package's bundled
  `tools/win-x64/polyglot.exe`.
- Cross-language pins live in `tests/…/*ParityTests.cs` (C# side) and the **manual** `tools/*_parity.mjs`
  harnesses (TS side, not run by CI). Re-run both after any toolchain change.

Full investigation and migration record:
[`prd/polyglot-pilot/POLYGLOT_M57_FEASIBILITY.md`](prd/polyglot-pilot/POLYGLOT_M57_FEASIBILITY.md).

**The `.pg` now holds the whole *inference* path too (M32).** Beyond physics, `suika_solver.pg` also contains
`buildObservation` (the 89-dim vector), `PgDuelingNet.forward` (f64 dueling-Q forward pass), and `chooseColumn`
(the depth-3 expectimax search with the net-leaf inlined) — so the **entire Suika AI is single-sourced** and, f64
on both sides, byte-identical in C# and the browser. Consequently **watch-AI runs fully client-side**
([`suika-director.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-director.ts) over the generated
TS core + the shipped [`wwwroot/models/suika-net.ckpt`](../src/RLDemo.Web/wwwroot/models/suika-net.ckpt),
parsed by [`suika-net.ts`](../src/RLDemo.Web/ClientApp/src/app/suika/suika-net.ts)); there is no
Suika server controller or net. Training stays C#/SDK-only (autograd/GEMM/GPU) and *produces* the weights; the
only per-platform inference piece is the binary `.ckpt` parser (C# `DuelingQNetCheckpoint`; TS `suika-net.ts`).
See [`prd/SUIKA_CLIENT_SIDE_AI_PRD.md`](prd/SUIKA_CLIENT_SIDE_AI_PRD.md).

**Serving the browser weights.** The `.ckpt` files live in `src/RLDemo.Web/wwwroot/models/` (LFS) and are fetched
by the browser from `/models/*-net.ckpt`. ASP.NET's static-file middleware refuses **unknown extensions**, so
`Program.cs` registers a `.ckpt` → `application/octet-stream` mapping on `UseStaticFiles`; without it the request
falls through to the SPA `index.html` (a 200 of HTML), the parser rejects it, and the in-browser AI silently gets
no net. Any new browser-served extension needs the same mapping. (`wwwroot` is served identically in dev and prod,
so this is testable with a local `curl /models/<net>.ckpt`.)

---

## 11. Console demo, Bench & source-generated DI

| Path | Role |
|---|---|
| [`src/RLDemo.Console/Program.cs`](../src/RLDemo.Console/Program.cs) | CLI demo: arg dispatch (`grid`/`lake`/`cartpole`/`ppo`/`2048`/`2048dqn`/`rushhour`/`cube` + seed + `--save`/`--load`/`--data`); trains then animates greedy console playback. |
| [`tools/…Bench/Program.cs`](../tools/MintPlayer.AI.ReinforcementLearning.Bench/Program.cs) | Throughput harness: GEMM ops/s + GFLOP/s, full Adam train-step rate, thread-scaling sweep, GPU (ILGPU) host-span vs resident kernels; gates the CPU GEMM target. |
| [`…Core/Training/CampaignRunner.cs`](../src/MintPlayer.AI.ReinforcementLearning.Core/Training/CampaignRunner.cs) | Carries `[Register(...)]` → source-generates `AddReinforcementLearningCore()`. |
| [`…Hosting/AIHost.cs`](../src/MintPlayer.AI.ReinforcementLearning.Hosting/AIHost.cs) | `AddReinforcementLearning(dataDir)` composes the generated registration + `FileModelStore` + `TimeProvider`; `AIHost.CreateBuilder()` is the factory used by Lab/console. |
| [`…Ilgpu.Hosting/GpuBackendServiceCollectionExtensions.cs`](../src/MintPlayer.AI.ReinforcementLearning.Ilgpu.Hosting/GpuBackendServiceCollectionExtensions.cs) | Optional `AddGpuBackend()` (AdaptiveBackend). |
| [`…Environments/Chess/ChessGame.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Chess/ChessGame.cs) / [`Connect4Game.cs`](../src/MintPlayer.AI.ReinforcementLearning.Environments/Connect4/Connect4Game.cs) | `[Register(typeof(IZeroSumGame<…>), …, "ReinforcementLearningGames")]` → generated `AddReinforcementLearningGames()` (PLAN M46.3). |
| [`…Campaigns/Shared/CampaignServiceCollectionExtensions.cs`](../src/MintPlayer.AI.ReinforcementLearning.Campaigns/Shared/CampaignServiceCollectionExtensions.cs) | Hand-written `Add<Game>Campaign(options)` per campaign (each closes over per-run options, so not generator-shaped). `AddSelfPlayCampaign<TState>` also owns the GPU-resident forward/train-step wiring (M43–M45) so campaigns and Labs stay Ilgpu-free. |
| [`src/RLDemo.Web/Services/*ModelService.cs`](../src/RLDemo.Web/Services/RushHourModelService.cs) | `[Register(…, "RLDemoWebModelServices")]` → generated `AddRLDemoWebModelServices()` called in `Program.cs` (the same-instance `IModelStartupService` forwardings stay hand-written). |

DI is **dogfooded via `MintPlayer.SourceGenerators`**: a `[Register(...)]` attribute on a class generates the
`Add…()` extension in that assembly, so the libraries carry no DI-framework dependency beyond the abstractions
while Hosting / web / Lab compose them. A Lab registers its campaign via an `Add<Game>Campaign(options)` extension
and `LabHost` resolves `ITrainingCampaign` from the container (no hand-`new`ed campaigns anywhere).

```csharp
[Register(ServiceLifetime.Singleton, "ReinforcementLearningCore")]   // → generated AddReinforcementLearningCore()
public sealed class CampaignRunner(TimeProvider? timeProvider = null) { … }
```

*Change it:* add a console section to `knownSections`; bench targets in the Bench harness; a new DI service → add
`[Register(...)]` to the class (the extension regenerates); a new campaign → an options record + an
`Add<Game>Campaign()` extension + a `CampaignRegistrationTests` smoke case.

---

## 12. Tests & conventions

- **Tests** (`tests/…Tests/`, xUnit + `Microsoft.AspNetCore.Mvc.Testing`): solve-threshold gates,
  determinism/round-trip tests, web API contract tests. Long-running tests carry `[Trait("Category","Slow")]`;
  **CI runs `Category!=Slow`** — the fast loop is `dotnet test --filter "Category!=Slow"`. `Core` (and `Ilgpu`)
  expose internals to the test project via `InternalsVisibleTo`.
- **Conventions**: from-scratch/pure-managed (no Python/ML deps); `.ckpt` via Git LFS; `net10.0` + nullable;
  RNG always `Xoshiro256StarStar` (never `System.Random`) for cross-version determinism; only the five
  libraries are NuGet-published; observation construction is a shared static method (train == serve).

---

## 13. Where to change things — quick map

| I want to… | Touch |
|---|---|
| Add an NN layer / activation | `Core/Nn/` (new `IModule`); add the op to `IComputeBackend` + `ManagedBackend` (+ ILGPU kernel) if it's new. |
| Train another network on the GPU | Define it with the operations of `Core/Numerics` and give its loss to `DeviceGraphTrainer` (§9, any recorded network). A new operation needs a `TensorOp`, a line with `WithoutNumbers` after its checks, a case in `DeviceGraph` (`Count`, `Forward`, `Backward`) with its kernels in `IlgpuBackend.Graph.cs`, and one in `OnnxNetwork`; test it with `OnDeviceAndInOnnx` in `UNetOpsTests`. Compare `graph-hash` before and after. |
| Add a backend op | Declare in `IComputeBackend`, implement in `ManagedBackend` (reference) + `Ilgpu`, route in `AdaptiveBackend`. |
| Switch to GPU / force CPU | Set `Backend.Current = new AdaptiveBackend()` (or `new ManagedBackend()`) at startup. |
| Add / tune a trainer | `Core/Training/` (`DqnOptions` knobs, or a new `…Trainer.cs`). |
| Add a new environment | Implement `IEnvironment<TObs,TAct>` (+ `IActionMaskProvider` / `IStatefulEnvironment` as needed); build obs via a static method. See [ADDING_A_GAME.md](ADDING_A_GAME.md). |
| Add inference search to a game | New `…Search.cs` in the game folder; inject the net value/policy as a delegate (keep it Core-free); wire into the serving/CLI call site. |
| Evolve a checkpoint format | Bump the version constant; append fields; read conditionally with a default (§5). |
| Add a game to the web | **Client-side is the default** (every game since M32): rules + inference in one `.pg`, routed to a TS twin by `pgconfig.json`, then component + route + nav + home card. No controller, no per-viewer server cost. The server-authoritative path (`…ModelService` → controller → `<game>-api.ts`) is only for models that genuinely cannot run in the browser — today Rush Hour, 2048 and Cube. See [ADDING_A_GAME.md](ADDING_A_GAME.md). |
| Ship level content | One canonical JSON under `src/…Environments/<Game>/levels/`, embedded there for training (`EmbeddedLevelPack`) and copied into `wwwroot/levels/` by the `CopyLevelPacks` target for the browser — **the same bytes on both sides**, with the `wwwroot` copy gitignored. Generate it with a committed script in `tools/`; never hand-edit. |
| Add a training campaign | `ITrainingCampaign` + a `<game>Lab` + dispatch in `Lab/Program.cs`; optional A/B + search-eval harnesses. |
| Grow a net when it saturates | `Core/Training/`: `GrowthPlateau` (running max + patience over a held-out metric), `GrowthLadder` (`FromTrunk` roots it at the net's OWN default, so growth can never start smaller), `SaturationGrowth.Observe`. Feed it a **held-out quality metric on a deterministic cadence** — never the loss, never the wall-clock `Evaluate()`. Each game needs its own ladder. |
| Add a training campaign (viewer) | Implement `INetworkTelemetrySource` or `--viz` silently does nothing. `CampaignTelemetryTests` fails any campaign that forgets. |
| Release the SDK | Bump `<RLNetVersion>` in `src/Directory.Build.props` (lockstep across the five libs). **Forgetting this fails silently:** `build-master` packs and pushes on every master build with `--skip-duplicate`, so an unchanged version publishes nothing and reports success — the code ships to the playground while the NuGet packages stay on the old version. Bump it in the PR that changes a packable lib, not afterwards. |
