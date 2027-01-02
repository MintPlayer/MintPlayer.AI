using ILGPU;
using ILGPU.Runtime;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using static MintPlayer.AI.ReinforcementLearning.Ilgpu.IlgpuBackend;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>A place in the memory of a <see cref="DeviceGraph"/>.</summary>
internal sealed record Slot(long Offset, int Length, bool Half = false)
{
    /// <summary>What it takes of the memory, which is counted in 32-bit numbers.</summary>
    public long Floats => FloatsOf(Length, Half);
    public static long FloatsOf(long length, bool half) => half ? (length + 1) / 2 : length;
}

/// <summary>A <see cref="DeviceGraph{T}"/>, whatever the size of its numbers.</summary>
internal interface IDeviceGraph : IDisposable
{
    IReadOnlyList<Slot> Inputs { get; }
    Slot? Output { get; }
    Slot? Losses { get; }
    IReadOnlyList<float> Factors { get; }
    long PeakBytes { get; }
    long TableBytes { get; }
    float Scale { get; set; }
    void AllocateMemory();
    void Spoil();
    V View(Slot slot);
    void Run();
    void Total(V values, V rows, V blocks, V total, RowSum what, float scale);
}

/// <summary>
/// A recorded graph as a fixed list of kernel launches. The list is written once, in the order in which it runs, and
/// while it is written every intermediate result gets a place in one block of memory, which is given out again as soon as
/// nothing further down the list reads it. So nothing is allocated or decided while it runs.
/// </summary>
/// <typeparam name="T">
/// How the results of layers and their gradients are kept. Weights and their gradients, statistics, sums, losses, and the
/// inputs and output for the caller always have 32 bits.
/// </typeparam>
internal sealed partial class DeviceGraph<T> : IDeviceGraph where T : unmanaged, INumber<T>
{
    private const int Alignment = 64;

    private readonly IlgpuBackend _backend;
    private readonly Dictionary<Tensor, (long Offset, int Length)> _stored = new(ReferenceEqualityComparer.Instance);
    private readonly Func<V> _weights;
    private readonly V _gradients;
    private readonly int _recordedBatch, _batch;
    private readonly bool _reuse;
    private readonly List<Action> _steps = [];
    private readonly SortedList<long, long> _free = []; // offset → size of the holes below the top
    private readonly Dictionary<Tensor, Slot> _values = new(ReferenceEqualityComparer.Instance), _grads = new(ReferenceEqualityComparer.Instance), _normalized = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<Tensor, (Slot Mean, Slot Variance)> _statistics = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<Tensor, int> _readers = new(ReferenceEqualityComparer.Instance);
    private readonly HashSet<Tensor> _trained = new(ReferenceEqualityComparer.Instance);
    private readonly bool _backward, _half = typeof(T) != typeof(Full);
    /// <summary>The inputs as they were uploaded.</summary>
    private readonly Dictionary<Tensor, Slot> _uploaded = new(ReferenceEqualityComparer.Instance);
    /// <summary>The losses that are trained with, in their order, and the factor of each.</summary>
    private readonly List<(Tensor Loss, float Factor)> _losses = [];
    private readonly NvidiaCalls? _nvidia;
    private readonly List<NvidiaCalls.Convolution> _plans = [];
    private long _top, _peak;
    private MemoryBuffer1D<float, Stride1D.Dense>? _memory;

    /// <param name="root">The loss (with <paramref name="backward"/>) or the output.</param>
    /// <param name="stored">Parameters and then buffers, as they lie in <paramref name="weights"/>; the gradients have the parameters at the same places.</param>
    public DeviceGraph(IlgpuBackend backend, Tensor root, IReadOnlyList<Tensor> inputs, IReadOnlyList<Tensor> stored, Func<V> weights, V gradients, int batch, bool backward, bool reuse, DeviceTrainingOptions options)
    {
        _nvidia = options.Libraries is null ? null : backend.Nvidia(options.Libraries);
        (_backend, _weights, _gradients, _batch, _backward, _reuse) = (backend, weights, gradients, batch, backward, reuse);
        (_largestTable, _keepEverything) = (options.LargestTable, options.KeepEverything);
        long at = 0;
        foreach (var tensor in stored)
        {
            if (!_stored.TryAdd(tensor, (at, tensor.Length))) throw new ArgumentException("The same tensor is listed twice among the parameters and buffers.");
            at += tensor.Length;
        }
        _recordedBatch = inputs[0].Rows;
        foreach (var input in inputs)
        {
            if (input.Rows != _recordedBatch) throw new ArgumentException($"The inputs were recorded with different batches: {input.Rows} and {_recordedBatch}.");
            // Never given out again: whoever calls fills them before every run.
            _values[input] = _uploaded[input] = Allocate(PerBatch(input));
            _readers[input] = int.MaxValue / 2;
        }
        Inputs = inputs.Select(i => _values[i]).ToArray();

        var order = Order(root);
        if (backward)
            _losses.AddRange(root.Op is LossSumOp sum ? root.Parents.Zip(sum.Factors) : [(root, 1f)]);
        Factors = _losses.Select(l => l.Factor).ToArray();
        foreach (var node in order) Count(node);
        // Whoever reads the output does so after the last step. Its place may be that of a result with other readers.
        if (root.Op is ReshapeOp) _readers[Source(root)]++;
        if (!backward && inputs.Select((input, i) => (input, i)).FirstOrDefault(p => !order.Any(n => n.Parents.Contains(p.input))) is { input: { } unused, i: var at0 })
            throw new ArgumentException($"The output does not use input {at0} ({string.Join('x', unused.Shape)}).");
        if (_losses.Any(l => l.Loss.Op is not LossOp)) throw new NotSupportedException("To train a network, its recording has to end with a loss.");
        foreach (var node in order)
            if (node.Op is AttentionOp attention) AllocateTurns(attention);
        if (_half)
            foreach (var input in inputs.Where(input => order.Any(n => n.Op is not LossOp && n.Parents.Contains(input))))
            {
                // A copy for the layers, which is given out again like any other result.
                _values[input] = Allocate(input);
                _readers[input] -= int.MaxValue / 2;
                Narrow(_uploaded[input], _values[input]);
            }
        foreach (var node in order) Forward(node);
        if (backward)
            for (int i = order.Count - 1; i >= 0; i--) Backward(order[i]);
        else if (!_half) Output = _values[root];
        else
        {
            Output = Allocate(_values[root].Length);
            Widen(_values[root], Output);
        }
        PeakBytes = _peak * sizeof(float);
        Forget();
    }

    // These are methods, and not written where they are used, because a lambda keeps every variable that any lambda of its method uses.
    private void Narrow(Slot from, Slot to) => _steps.Add(() => _backend.Convert(Plain(View(from)), Of(to)));
    private void Widen(Slot from, Slot to) => _steps.Add(() => _backend.Convert(Of(from), Plain(View(to))));

    /// <summary>
    /// Lets go of the recording. The steps know places in memory and settings, and nothing else may keep a recorded result alive: with
    /// its numbers and its closures that was 11 GB for a U-Net (#86).
    /// </summary>
    private void Forget()
    {
        foreach (var places in new[] { _values, _grads, _normalized, _uploaded }) places.Clear();
        _stored.Clear();
        _statistics.Clear();
        _readers.Clear();
        _trained.Clear();
        _losses.Clear();
        _again.Clear();
    }

    private int IndexOf(Tensor loss) => _losses.FindIndex(l => l.Loss == loss);

    public IReadOnlyList<Slot> Inputs { get; }
    public Slot? Output { get; }
    /// <summary>With a loss: the value of each, after a run. What is trained with is their sum, each times its factor.</summary>
    public Slot? Losses { get; private set; }
    public IReadOnlyList<float> Factors { get; }

    /// <summary>What the intermediate results take. Known before anything is allocated.</summary>
    public long PeakBytes { get; }

    /// <summary>What the gradients are multiplied with, those of the weights included, because 16 bits have no room for very small numbers.</summary>
    public float Scale { get; set; } = 1f;

    public void AllocateMemory()
    {
        if (_memory is not null) return;
        _memory = _backend.Accelerator.Allocate1D<float>(_peak);
        UploadConstants();
    }

    private void UploadConstants()
    {
        foreach (var (at, numbers) in _constants) View(at).CopyFromCPU(numbers);
    }

    /// <summary>For tests: every number that is read before something is written there becomes visible in the outcome.</summary>
    public void Spoil()
    {
        _memory!.View.MemSet(_backend.Accelerator.DefaultStream, 0xFF); // all ones: not a number, in 32 and in 16 bits
        UploadConstants();
    }

    public V View(Slot slot) => _memory!.View.SubView(slot.Offset, slot.Length);

    private ArrayView1D<T, Stride1D.Dense> Of(Slot slot) => _memory!.View.SubView(slot.Offset, slot.Floats).Cast<float, T>().SubView(0, slot.Length);

    public void Run()
    {
        foreach (var step in _steps) step();
    }

    public void Dispose()
    {
        foreach (var plan in _plans) plan.Dispose();
        _memory?.Dispose();
    }

    // ── memory ──

    private Slot Allocate(Tensor like) => Numbers(PerBatch(like));

    private long PerBatch(Tensor like)
    {
        if (like.Length % _recordedBatch != 0) throw new NotSupportedException($"A result of {like.Length} numbers does not divide into a batch of {_recordedBatch}.");
        return (long)like.Length / _recordedBatch * _batch;
    }

    /// <summary>For the results of a layer or their gradients.</summary>
    private Slot Numbers(long length) => Allocate(length, _half);

    private Slot Allocate(long length, bool half = false)
    {
        long size = (Slot.FloatsOf(length, half) + Alignment - 1) / Alignment * Alignment;
        if (length > int.MaxValue) throw new NotSupportedException($"A result of {length} numbers is too large for one kernel; use a smaller batch.");
        // The smallest hole that is large enough.
        long best = -1;
        foreach (var (offset, hole) in _free)
            if (hole >= size && (best < 0 || hole < _free[best])) best = offset;
        if (best >= 0)
        {
            long hole = _free[best];
            _free.Remove(best);
            if (hole > size) _free[best + size] = hole - size;
            return new Slot(best, (int)length, half);
        }
        var slot = new Slot(_top, (int)length, half);
        _top += size;
        _peak = Math.Max(_peak, _top);
        return slot;
    }

    private void Release(Slot slot)
    {
        if (!_reuse) return;
        long offset = slot.Offset, size = (slot.Floats + Alignment - 1) / Alignment * Alignment;
        for (int i = _free.Count - 1; i >= 0; i--)
        {
            var (from, hole) = (_free.Keys[i], _free.Values[i]);
            if (from + hole == offset) (offset, size) = (from, size + hole);
            else if (offset + size == from) size += hole;
            else continue;
            _free.RemoveAt(i);
        }
        if (offset + size == _top) _top = offset;
        else _free[offset] = size;
    }

    /// <summary>One reader fewer; after the last one the place is free.</summary>
    private void Done(Tensor tensor)
    {
        if (_stored.ContainsKey(tensor) || --_readers[Source(tensor)] > 0) return;
        Release(_values[Source(tensor)]);
    }

    /// <summary>The result whose place this one has: a <see cref="ReshapeOp"/> has none of its own, and the two are read as one.</summary>
    private static Tensor Source(Tensor tensor)
    {
        while (tensor.Op is ReshapeOp) tensor = tensor.Parents[0];
        return tensor;
    }

    // ── reading the graph ──

    private static List<Tensor> Order(Tensor root)
    {
        var order = new List<Tensor>();
        var seen = new HashSet<Tensor>(ReferenceEqualityComparer.Instance);
        var stack = new Stack<(Tensor Node, bool Expanded)>();
        stack.Push((root, false));
        while (stack.TryPop(out var top))
        {
            if (top.Expanded) order.Add(top.Node);
            else if (top.Node.Parents.Count > 0 && seen.Add(top.Node))
            {
                stack.Push((top.Node, true));
                foreach (var parent in top.Node.Parents) stack.Push((parent, false));
            }
        }
        if (order.Count == 0) throw new ArgumentException("Nothing was recorded: run the network with gradients on, and give its output or its loss.");
        return order;
    }

    private bool NeedsGradient(Tensor tensor) => _backward && (tensor.RequiresGrad || tensor.Parents.Count > 0);

    /// <summary>How often each result is read, in the forward and in the backward direction, and whether the graph can be done at all.</summary>
    private void Count(Tensor node)
    {
        void Reads(Tensor tensor) => _readers[Source(tensor)] = _readers.GetValueOrDefault(Source(tensor)) + 1;
        // On the way back. A result that is made again there is not kept for it.
        void ReadsLater(Tensor tensor)
        {
            if (IsMadeAgain(Source(tensor))) _again[Source(tensor)] = _again.GetValueOrDefault(Source(tensor)) + 1;
            else Reads(tensor);
        }
        var (op, parents) = (node.Op, node.Parents);
        switch (op)
        {
            case ReshapeOp: // reads nothing; its own readers count for what it is made from
                if (parents[0].Parents.Count == 0) throw new NotSupportedException($"A tensor of {string.Join('x', parents[0].Shape)} gets other sizes, but only the results of a network can. Give an input the right sizes, and a parameter to the operation that uses it.");
                _readers.TryAdd(Source(node), 0);
                break;
            case PermuteOp or SliceOp:
                Data(parents[0]);
                break;
            case AddOp:
                Data(parents[0]);
                Data(parents[1]);
                break;
            case ConcatOp:
                Data(parents[0]);
                Data(parents[1]);
                break;
            case MulOp:
                Data(parents[0]);
                Data(parents[1]);
                // The gradient of one side is made from the other. A side is kept only for that.
                if (NeedsGradient(parents[0])) ReadsLater(parents[1]);
                if (NeedsGradient(parents[1])) ReadsLater(parents[0]);
                break;
            case ReluOp or SigmoidOp or TanhOp:
                Data(parents[0]);
                if (_backward) ReadsLater(node);
                break;
            case GeluOp:
                Data(parents[0]);
                if (_backward) ReadsLater(parents[0]);
                break;
            case AttentionOp or GateHeadsOp:
                foreach (var parent in parents)
                {
                    Data(parent);
                    if (_backward) ReadsLater(parent);
                }
                break;
            case RmsNormOp or BandRmsNormOp:
                Data(parents[0]);
                Trained(parents[1]);
                break;
            case ConvTransposeOp:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                if (_backward) ReadsLater(parents[0]);
                break;
            case ConvOp conv:
                Data(parents[0]);
                Trained(parents[1]);
                if (parents.Count > 2) Trained(parents[2]);
                if (_backward) ReadsLater(parents[0]);
                var s = conv.Shape;
                if (s.StrideH > 1 && s.DilationH > 1 || s.StrideW > 1 && s.DilationW > 1)
                    throw new NotSupportedException($"A convolution with a stride and a dilation in the same direction has no kernel: {s}.");
                break;
            case BatchNormOp norm:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                if (!_stored.ContainsKey(norm.RunningMean) || !_stored.ContainsKey(norm.RunningVariance)) throw new ArgumentException("The running statistics of a normalization are missing from the buffers.");
                if (_backward && !norm.Training) throw new NotSupportedException("Training through a normalization with fixed statistics is not supported: record the network in its training mode.");
                break;
            case ChannelOffsetOp:
                Data(parents[0]);
                Trained(parents[1]);
                break;
            case WidthLinearOp or BandLinearOp:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                if (_backward) ReadsLater(parents[0]);
                break;
            case GroupNormOp:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                break;
            case LossOp:
                if (_losses.Count(l => l.Loss == node) != 1) throw new NotSupportedException("A loss has to be the end of the graph, or go once into the sum of losses at the end.");
                foreach (var parent in parents) Data(parent);
                break;
            case LossSumOp:
                if (!_backward || _losses.Any(l => l.Loss.Op is not LossOp) || parents.Count != _losses.Count || !parents.SequenceEqual(_losses.Select(l => l.Loss)))
                    throw new NotSupportedException("A sum of losses has to be the end of the graph, and only losses go into it.");
                break;
            default:
                throw new NotSupportedException($"{(op is null ? "An operation that does not describe itself" : op.GetType().Name)} (result {string.Join('x', node.Shape)}) cannot run on the device.");
        }

        void Data(Tensor tensor)
        {
            if (tensor.Parents.Count == 0 && !_values.ContainsKey(tensor)) throw new NotSupportedException($"A tensor of {string.Join('x', tensor.Shape)} goes into {op!.GetType().Name} but is not one of the inputs. An operation on inputs alone leaves no trace: give its outcome as an input.");
            Reads(tensor);
        }

        void Trained(Tensor tensor)
        {
            if (!_stored.ContainsKey(tensor)) throw new ArgumentException($"A parameter of {op!.GetType().Name} ({string.Join('x', tensor.Shape)}) is missing from the list of parameters.");
            if (!_trained.Add(tensor)) throw new NotSupportedException("A parameter that is used in two places is not supported.");
        }
    }

    private Func<V> Weight(Tensor tensor)
    {
        var (offset, length) = _stored[tensor];
        return () => _weights().SubView(offset, length);
    }

    private V Gradient(Tensor tensor)
    {
        var (offset, length) = _stored[tensor];
        return _gradients.SubView(offset, length);
    }

    // ── writing the list ──

    private void Forward(Tensor node)
    {
        if (node.Op is LossSumOp) return; // whoever reads the losses adds them up
        var x = node.Parents[0];
        var from = _values[x];
        if (node.Op is LossOp op)
        {
            Slot each = Allocate(from.Length), gradient = Numbers(from.Length), rows = Allocate((from.Length + 1023) / 1024), blocks = Allocate((rows.Length + 63) / 64);
            Losses ??= Allocate(_losses.Count);
            int index = IndexOf(node);
            float factor = _losses[index].Factor;
            var (y, w, loss) = (_uploaded[node.Parents[1]], _uploaded[node.Parents[2]], new Slot(Losses.Offset + index, 1));
            _steps.Add(() =>
            {
                if (op is BceWithLogitsOp) _backend.Bce(Of(from), View(y), View(w), View(each), Of(gradient), factor * Scale);
                else _backend.Difference(Of(from), View(y), View(w), View(each), Of(gradient), op is SquaredLossOp ? 1 : 0, factor * Scale);
                Total(View(each), View(rows), View(blocks), View(loss), RowSum.Values, 1f / from.Length);
            });
            foreach (var slot in new[] { each, rows, blocks }) Release(slot);
            foreach (var parent in node.Parents) Done(parent);
            Give(x, gradient); // added to that of another loss on the same prediction
            return;
        }

        if (node.Op is ReshapeOp)
        {
            _values[node] = from;
            return;
        }

        var to = _values[node] = Allocate(node);
        switch (node.Op)
        {
            case PermuteOp permute:
                var axes = new AxisOrder(permute.Shape, permute.Order);
                _steps.Add(() => _backend.Permute(Of(from), Of(to), axes));
                break;
            case SliceOp slice:
            {
                int all = from.Length / _batch, some = to.Length / _batch, at = slice.From * slice.Height * slice.Width;
                _steps.Add(() => _backend.CopyBlocks(Of(from), all, at, Of(to), some, 0, some, _batch));
                break;
            }
            case AddOp:
                var other = _values[node.Parents[1]];
                _steps.Add(() => _backend.AddTo(Of(from), Of(other), Of(to)));
                Done(node.Parents[1]);
                break;
            case ConcatOp:
            {
                var second = _values[node.Parents[1]];
                int sizeA = from.Length / _batch, sizeB = second.Length / _batch;
                _steps.Add(() =>
                {
                    _backend.CopyBlocks(Of(from), sizeA, 0, Of(to), sizeA + sizeB, 0, sizeA, _batch);
                    _backend.CopyBlocks(Of(second), sizeB, 0, Of(to), sizeA + sizeB, sizeA, sizeB, _batch);
                });
                Done(node.Parents[1]);
                break;
            }
            case MulOp:
                var factor = _values[node.Parents[1]];
                _steps.Add(() => _backend.MulTo(Of(from), Of(factor), Of(to)));
                Done(node.Parents[1]);
                break;
            case ReluOp:
                _steps.Add(() => _backend.ReluTo(Of(from), Of(to)));
                break;
            case SigmoidOp:
                _steps.Add(() => _backend.SigmoidTo(Of(from), Of(to)));
                break;
            case TanhOp:
                _steps.Add(() => _backend.TanhTo(Of(from), Of(to)));
                break;
            case GeluOp:
                Gelu(from, to);
                break;
            case GateHeadsOp gate:
                Gate(from, _values[node.Parents[1]], to, gate);
                Done(node.Parents[1]);
                break;
            case AttentionOp attention:
                Attend(attention, from, _values[node.Parents[1]], _values[node.Parents[2]], to);
                Done(node.Parents[1]);
                Done(node.Parents[2]);
                break;
            case RmsNormOp or BandRmsNormOp:
                RmsForward(node, from, to);
                break;
            case ConvTransposeOp up:
            {
                var (weight, bias, g) = (Weight(node.Parents[1]), Weight(node.Parents[2]), new ConvGeometry(up.Shape.Mirror));
                if (_nvidia is not null)
                {
                    WithLibrary(Side.Input, up.Shape.Mirror, to, from, weight);
                    _steps.Add(() => _backend.AddOffset(Of(to), bias(), Of(to), g.InPixels, 1));
                }
                else _steps.Add(() => _backend.Product(Plain(weight()), Of(from), bias(), Of(to), new ConvInputLayout(g, bias: true), _batch * g.SH * g.SW));
                break;
            }
            case ConvOp conv:
            {
                // Without a bias, any view stands in its place, and nothing reads it.
                bool hasBias = node.Parents.Count > 2;
                var (weight, bias, g) = (Weight(node.Parents[1]), Weight(node.Parents[hasBias ? 2 : 1]), new ConvGeometry(conv.Shape));
                if (conv.Depthwise) _steps.Add(() => _backend.DepthwiseForward(Of(from), weight(), bias(), Of(to), g));
                else if (_nvidia is not null)
                {
                    WithLibrary(Side.Output, conv.Shape, from, to, weight);
                    if (hasBias) _steps.Add(() => _backend.AddOffset(Of(to), bias(), Of(to), g.OutPixels, 1));
                }
                else if (conv.Shape.IsPointwise)
                {
                    var layout = new StridedLayout(g.OutC, g.InPixels, g.InC, 1, g.OutC, 0, g.InPixels, 1, g.InC * g.InPixels, g.OutC * g.InPixels, bias: hasBias);
                    _steps.Add(() => _backend.Product(Plain(weight()), Of(from), bias(), Of(to), layout, _batch));
                }
                else _steps.Add(() => _backend.Product(Plain(weight()), Of(from), bias(), Of(to), new ConvForwardLayout(g), _batch));
                break;
            }
            case BatchNormOp norm:
            {
                var (gamma, beta, runningMean, runningVariance) = (Weight(node.Parents[1]), Weight(node.Parents[2]), Weight(norm.RunningMean), Weight(norm.RunningVariance));
                if (!norm.Training)
                {
                    _steps.Add(() =>
                    {
                        _backend.Normalize(Of(from), runningMean(), runningVariance(), Of(to), norm.Pixels, norm.Epsilon);
                        _backend.ScaleShift(Of(to), gamma(), beta(), Of(to), norm.Pixels);
                    });
                    break;
                }
                var (width, height) = RowsOf(norm.Pixels);
                Slot normalized = Allocate(node), mean = Allocate(norm.Channels), variance = Allocate(norm.Channels), rows = Allocate((long)_batch * norm.Channels * height);
                float count = (float)_batch * norm.Pixels;
                _steps.Add(() =>
                {
                    _backend.SumRows(Of(from), Of(from), View(rows), View(rows), width, height, RowSum.Values);
                    _backend.SumChannels(View(rows), View(mean), height, 1f / count);
                    _backend.SumRows(Of(from), Of(from), View(mean), View(rows), width, height, RowSum.SquaredDistance, norm.Channels);
                    _backend.SumChannels(View(rows), View(variance), height, 1f / count);
                    _backend.MoveStatistics(View(mean), View(variance), runningMean(), runningVariance(), norm.Momentum, count / (count - 1f));
                    _backend.Normalize(Of(from), View(mean), View(variance), Of(normalized), norm.Pixels, norm.Epsilon);
                    _backend.ScaleShift(Of(normalized), gamma(), beta(), Of(to), norm.Pixels);
                });
                Release(rows);
                Release(mean);
                if (_backward) (_normalized[node], _statistics[node]) = (normalized, (mean, variance));
                else
                {
                    Release(normalized);
                    Release(variance);
                }
                break;
            }
            case BandLinearOp bands:
            {
                var (weight, bias, height, each) = (Weight(node.Parents[1]), Weight(node.Parents[2]), bands.Channels * bands.Height, bands.Bands().ToArray());
                int width = bands.Width, outWidth = bands.OutWidth;
                var narrow = _nvidia is null ? null : Narrowed(weight, node.Parents[1].Length);
                _steps.Add(() =>
                {
                    foreach (var b in each)
                    {
                        var (x1, y1) = (Of(from).Behind(b.InAt), Of(to).Behind(b.OutAt));
                        if (_nvidia is null) _backend.Product(x1, Plain(weight().SubView(b.WeightAt, b.In * b.Out)), bias(), y1, new BandLayout(height, b.Out, b.In, width, b.Out, 1, outWidth), _batch);
                        else _nvidia.Product((Weights(weight, narrow).Behind(b.WeightAt), false, b.Out, 0), (x1, false, width, 0), (y1, outWidth, 0), b.Out, _batch * height, b.In, 1);
                    }
                    _backend.AddOffset(Of(to), bias(), Of(to), height, outWidth);
                });
                if (narrow is not null) Release(narrow);
                break;
            }
            case WidthLinearOp wide:
            {
                var (weight, bias, height) = (Weight(node.Parents[1]), Weight(node.Parents[2]), wide.Channels * wide.Height);
                var layout = new StridedLayout(height, wide.OutWidth, wide.Width, wide.Width, 1, height * wide.Width, wide.OutWidth, 1, 0, height * wide.OutWidth, bias: false);
                var narrow = _nvidia is null ? null : Narrowed(weight, wide.Width * wide.OutWidth);
                _steps.Add(() =>
                {
                    if (_nvidia is null) _backend.Product(Of(from), Plain(weight()), bias(), Of(to), layout, _batch);
                    else _nvidia.Product((Weights(weight, narrow), false, wide.OutWidth, 0), (Of(from), false, wide.Width, 0), (Of(to), wide.OutWidth, 0), wide.OutWidth, _batch * height, wide.Width, 1);
                    _backend.AddOffset(Of(to), bias(), Of(to), height, wide.OutWidth);
                });
                if (narrow is not null) Release(narrow);
                break;
            }
            case GroupNormOp norm:
            {
                // As a batch normalization of one image that has a channel for every group of every example. The sums are divided as
                // if there were one example, so that its outcome does not depend on how many there are.
                var (gamma, beta, groups, size) = (Weight(node.Parents[1]), Weight(node.Parents[2]), _batch * norm.Groups, norm.Channels / norm.Groups * norm.Pixels);
                var (width, height) = RowsOf(size, images: 1);
                Slot normalized = Allocate(node), mean = Allocate(groups), variance = Allocate(groups), first = Allocate(groups), rows = Allocate((long)groups * height);
                _steps.Add(() =>
                {
                    // The mean of millions of numbers that lie far from 0 would lose their small differences, so add up how far they are from one of them.
                    _backend.FirstOf(Of(from), View(first), size);
                    _backend.SumRows(Of(from), Of(from), View(first), View(rows), width, height, RowSum.Distance, groups);
                    _backend.SumChannels(View(rows), View(mean), height, 1f / size);
                    _backend.AddInto(Plain(View(mean)), Plain(View(first)));
                    _backend.SumRows(Of(from), Of(from), View(mean), View(rows), width, height, RowSum.SquaredDistance, groups);
                    _backend.SumChannels(View(rows), View(variance), height, 1f / size);
                    _backend.Normalize(Of(from), View(mean), View(variance), Of(normalized), size, norm.Epsilon);
                    _backend.ScaleShift(Of(normalized), gamma(), beta(), Of(to), norm.Pixels);
                });
                Release(rows);
                Release(first);
                Release(mean);
                if (_backward) (_normalized[node], _statistics[node]) = (normalized, (mean, variance));
                else
                {
                    Release(normalized);
                    Release(variance);
                }
                break;
            }
            case ChannelOffsetOp offset:
                var added = Weight(node.Parents[1]);
                _steps.Add(() => _backend.AddOffset(Of(from), added(), Of(to), offset.Height, offset.Width));
                break;
        }
        Done(x);
    }

    private void Backward(Tensor node)
    {
        if (node.Op is LossOp or LossSumOp) return; // the gradient came with the loss
        if (!_grads.Remove(node, out var d)) return;
        var x = node.Parents[0];
        switch (node.Op)
        {
            case ReshapeOp:
                Give(x, d);
                break;
            case PermuteOp permute:
            {
                var back = Numbers(d.Length);
                var axes = AxisOrder.Opposite(permute.Shape, permute.Order);
                _steps.Add(() => _backend.Permute(Of(d), Of(back), axes));
                Release(d);
                Give(x, back);
                break;
            }
            case SliceOp slice:
            {
                int some = d.Length / _batch, all = slice.Channels * slice.Height * slice.Width, first = slice.From * slice.Height * slice.Width;
                if (x.Parents.Count > 0 && _grads.TryGetValue(x, out var present))
                    _steps.Add(() => _backend.AddBlocks(Of(d), some, Of(present), all, first, _batch));
                else if (x.Parents.Count > 0)
                {
                    // The channels that nobody takes have no gradient. Their place still holds what was there before.
                    var whole = _grads[x] = Numbers((long)all * _batch);
                    _steps.Add(() =>
                    {
                        _backend.Mark("clear");
                        _memory!.View.SubView(whole.Offset, whole.Floats).MemSetToZero(_backend.Accelerator.DefaultStream);
                        _backend.CopyBlocks(Of(d), some, 0, Of(whole), all, first, some, _batch);
                    });
                }
                Release(d);
                break;
            }
            case AddOp:
                if (NeedsGradient(x) && NeedsGradient(node.Parents[1]))
                {
                    var copy = Numbers(d.Length);
                    _steps.Add(() => Of(d).CopyTo(_backend.Accelerator.DefaultStream, Of(copy)));
                    Give(node.Parents[1], copy);
                    Give(x, d);
                }
                else Give(NeedsGradient(x) ? x : node.Parents[1], d);
                break;
            case ConcatOp:
            {
                int sizeA = _values[x].Length / _batch, sizeB = _values[node.Parents[1]].Length / _batch;
                foreach (var (parent, size, at) in new[] { (x, sizeA, 0), (node.Parents[1], sizeB, sizeA) })
                {
                    if (!NeedsGradient(parent)) continue;
                    var part = Numbers((long)size * _batch);
                    _steps.Add(() => _backend.CopyBlocks(Of(d), sizeA + sizeB, at, Of(part), size, 0, size, _batch));
                    Give(parent, part);
                }
                Release(d);
                break;
            }
            case MulOp:
            {
                var other = node.Parents[1];
                bool first = NeedsGradient(x), second = NeedsGradient(other);
                var (a, b) = (second ? Kept(x) : _values[x], first ? Kept(other) : _values[other]); // the other side of each that needs a gradient
                if (first && second)
                {
                    var copy = Numbers(d.Length); // before d itself changes
                    _steps.Add(() =>
                    {
                        _backend.MulTo(Of(d), Of(a), Of(copy));
                        _backend.MulTo(Of(d), Of(b), Of(d));
                    });
                    Done(x);
                    Done(other);
                    Give(other, copy);
                    Give(x, d);
                }
                else
                {
                    var (kept, into, fixedSide) = first ? (b, x, other) : (a, other, x);
                    _steps.Add(() => _backend.MulTo(Of(d), Of(kept), Of(d)));
                    Done(fixedSide);
                    Give(into, d);
                }
                break;
            }
            case ReluOp or SigmoidOp or TanhOp:
                var y = _values[node];
                _steps.Add(node.Op switch
                {
                    SigmoidOp => () => _backend.SigmoidBackward(Of(d), Of(y)),
                    TanhOp => () => _backend.TanhBackward(Of(d), Of(y)),
                    _ => () => _backend.ReluBackward(Of(d), Of(y)),
                });
                Done(node);
                Give(x, d);
                break;
            case GeluOp:
                var input = Kept(x);
                _steps.Add(() => _backend.GeluBackward(Of(d), Of(input)));
                Done(x);
                Give(x, d);
                break;
            case RmsNormOp or BandRmsNormOp:
                RmsBackward(node, d);
                break;
            case GateHeadsOp gate:
                GateBackward(node, gate, d);
                break;
            case AttentionOp attention:
                AttentionBackward(node, attention, d);
                break;
            case ConvTransposeOp up:
                TransposedBackward(node, up, d);
                break;
            case ConvOp conv:
                ConvBackward(node, conv, d);
                break;
            case BatchNormOp norm:
            {
                var (width, height) = RowsOf(norm.Pixels);
                var (normalized, variance) = (_normalized[node], _statistics[node].Variance);
                var (gamma, dGamma, dBeta) = (Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
                var rows = Allocate((long)_batch * norm.Channels * height);
                bool further = NeedsGradient(x);
                _steps.Add(() =>
                {
                    _backend.SumRows(Of(d), Of(d), View(rows), View(rows), width, height, RowSum.Values);
                    _backend.SumChannels(View(rows), dBeta, height, 1f);
                    _backend.SumRows(Of(d), Of(normalized), View(rows), View(rows), width, height, RowSum.Products);
                    _backend.SumChannels(View(rows), dGamma, height, 1f);
                    if (further) _backend.NormBackward(Of(d), Of(normalized), gamma(), View(variance), dGamma, dBeta, norm.Pixels, norm.Epsilon, (float)_batch * norm.Pixels);
                });
                foreach (var slot in new[] { rows, normalized, variance }) Release(slot);
                Give(x, d);
                break;
            }
            case WidthLinearOp wide:
                WideBackward(node, wide, d);
                break;
            case BandLinearOp bands:
                BandBackward(node, bands, d);
                break;
            case GroupNormOp norm:
                GroupBackward(node, norm, d);
                break;
            case ChannelOffsetOp offset:
                var dOffset = Gradient(node.Parents[1]);
                _steps.Add(() => _backend.OffsetBackward(Of(d), dOffset, offset.Height, offset.Width));
                Give(x, d);
                break;
        }
    }

    private void ConvBackward(Tensor node, ConvOp conv, Slot d)
    {
        var (x, g) = (node.Parents[0], new ConvGeometry(conv.Shape));
        bool hasBias = node.Parents.Count > 2;
        var (from, weight, dWeight, dBias) = (Kept(x), Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[hasBias ? 2 : 1]));

        if (hasBias) BiasBackward(d, g.OutC, g.OutPixels, dBias);

        if (conv.Depthwise)
        {
            var parts = Allocate((long)_batch * g.OutH * g.InC * g.KH * g.KW);
            _steps.Add(() =>
            {
                _backend.DepthwiseWeight(Of(from), Of(d), View(parts), g);
                _backend.SumParts(Plain(View(parts)), dWeight);
            });
            Release(parts);
        }
        else WeightBackward(conv.Shape, from, d, dWeight);
        Done(x);

        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            if (conv.Depthwise) _steps.Add(() => _backend.DepthwiseInput(Of(d), weight(), Of(to), g));
            else if (_nvidia is not null) WithLibrary(Side.Input, conv.Shape, to, d, weight);
            else if (conv.Shape.IsPointwise)
            {
                var layout = new StridedLayout(g.InC, g.OutPixels, g.OutC, g.OutC, 1, 0, g.OutPixels, 1, g.OutC * g.OutPixels, g.InC * g.OutPixels, bias: false);
                _steps.Add(() => _backend.Product(Plain(weight()), Of(d), dBias, Of(to), layout, _batch));
            }
            else _steps.Add(() => _backend.Product(Plain(weight()), Of(d), dBias, Of(to), new ConvInputLayout(g), _batch * g.SH * g.SW));
            Give(x, to);
        }
        Release(d);
    }

    /// <summary>The kernels of a convolution with their roles exchanged: <c>g</c> goes from the large image to the small one, so here the large one is the output.</summary>
    private void TransposedBackward(Tensor node, ConvTransposeOp up, Slot d)
    {
        var (x, g) = (node.Parents[0], new ConvGeometry(up.Shape.Mirror));
        var (from, weight, dWeight, dBias) = (Kept(x), Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
        BiasBackward(d, g.InC, g.InPixels, dBias);
        WeightBackward(up.Shape.Mirror, d, from, dWeight);
        Done(x);
        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            if (_nvidia is not null) WithLibrary(Side.Output, up.Shape.Mirror, d, to, weight);
            else _steps.Add(() => _backend.Product(Plain(weight()), Of(d), dBias, Of(to), new ConvForwardLayout(g, bias: false), _batch));
            Give(x, to);
        }
        Release(d);
    }

    private void WideBackward(Tensor node, WidthLinearOp wide, Slot d)
    {
        var x = node.Parents[0];
        var (from, weight, dWeight, dBias) = (Kept(x), Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
        int height = wide.Channels * wide.Height, width = wide.Width, outWidth = wide.OutWidth, size = width * outWidth;

        int rows = _batch * height;
        ColumnBiasBackward(d, rows, outWidth, dBias);

        if (_nvidia is not null)
        {
            var sum = Numbers(size);
            _steps.Add(() =>
            {
                _nvidia.Product((Of(d), false, outWidth, 0), (Of(from), true, width, 0), (Of(sum), outWidth, 0), outWidth, width, rows, 1);
                _backend.Convert(Of(sum), Plain(dWeight));
            });
            Release(sum);
        }
        else
        {
            var (pieces, chunk) = Pieces(width, outWidth, height);
            var parts = Allocate((long)_batch * pieces * size);
            var layout = new StridedLayout(width, outWidth, height, 1, width, height * width, outWidth, 1, height * outWidth, size, bias: false, pieces, chunk);
            _steps.Add(() =>
            {
                _backend.Product(Of(from), Of(d), dBias, Plain(View(parts)), layout, _batch * pieces);
                _backend.SumParts(Plain(View(parts)), dWeight);
            });
            Release(parts);
        }
        Done(x);

        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            var back = new StridedLayout(height, width, outWidth, outWidth, 1, height * outWidth, 1, outWidth, 0, height * width, bias: false);
            if (_nvidia is not null)
            {
                var narrow = Narrowed(weight, size);
                _steps.Add(() => _nvidia.Product((Weights(weight, narrow), true, outWidth, 0), (Of(d), false, outWidth, 0), (Of(to), width, 0), width, rows, outWidth, 1));
                if (narrow is not null) Release(narrow);
            }
            else _steps.Add(() => _backend.Product(Of(d), Plain(weight()), dBias, Of(to), back, _batch));
            Give(x, to);
        }
        Release(d);
    }

    /// <summary>What a normalization by size takes together, how many neighbours have the same gamma, and below what size there is nothing.</summary>
    private static (Lines[] Bands, int Inner, float Epsilon) LinesOf(TensorOp? op)
    {
        if (op is RmsNormOp norm) return ([new Lines(norm.Channels, norm.Pixels, norm.Pixels, norm.Channels * norm.Pixels, 0)], norm.Pixels, norm.Epsilon);
        var bands = (BandRmsNormOp)op!;
        int at = 0;
        return ([.. bands.Sizes.Select(size => new Lines(size, 1, 1, bands.Width, (at += size) - size))], 1, bands.Epsilon);
    }

    private void RmsForward(Tensor node, Slot from, Slot to)
    {
        var (bands, inner, epsilon) = LinesOf(node.Op);
        var gamma = Weight(node.Parents[1]);
        int count = bands[0].Count(from.Length);
        Slot normalized = Allocate(node), squares = Allocate((long)count * bands.Length);
        _steps.Add(() =>
        {
            for (int b = 0; b < bands.Length; b++)
            {
                var some = View(squares).SubView(b * count, count);
                _backend.SumLines(Of(from), Of(from), some, bands[b]);
                _backend.NormalizeLines(Of(from), some, Of(normalized), bands[b], epsilon);
            }
        });
        TimesGamma(normalized, gamma, to, inner);
        if (_backward) (_normalized[node], _statistics[node]) = (normalized, (squares, squares));
        else
        {
            Release(normalized);
            Release(squares);
        }
    }

    private void RmsBackward(Tensor node, Slot d)
    {
        var x = node.Parents[0];
        var (bands, inner, epsilon) = LinesOf(node.Op);
        var (normalized, squares) = (_normalized[node], _statistics[node].Mean);
        var (gamma, dGamma) = (Weight(node.Parents[1]), Gradient(node.Parents[1]));
        int count = bands[0].Count(d.Length);
        if (node.Op is RmsNormOp norm)
        {
            var (width, height) = RowsOf(norm.Pixels);
            var rows = Allocate((long)_batch * norm.Channels * height);
            _steps.Add(() =>
            {
                _backend.SumRows(Of(d), Of(normalized), View(rows), View(rows), width, height, RowSum.Products);
                _backend.SumChannels(View(rows), dGamma, height, 1f);
            });
            Release(rows);
        }
        else
        {
            int columns = (int)dGamma.Length, all = d.Length / columns, perPart = (int)Math.Ceiling(Math.Sqrt(all));
            var sums = Allocate((long)(all + perPart - 1) / perPart * columns);
            _steps.Add(() =>
            {
                _backend.SumColumnProducts(Of(d), Of(normalized), View(sums), columns, perPart);
                _backend.SumParts(Plain(View(sums)), dGamma);
            });
            Release(sums);
        }
        if (NeedsGradient(x))
        {
            var along = Allocate(count);
            _steps.Add(() =>
            {
                _backend.ScaleChannels(Of(d), gamma(), inner);
                for (int b = 0; b < bands.Length; b++)
                {
                    _backend.SumLines(Of(d), Of(normalized), View(along), bands[b]);
                    _backend.LinesBackward(Of(d), Of(normalized), View(squares).SubView(b * count, count), View(along), bands[b], epsilon);
                }
            });
            Release(along);
        }
        Release(normalized);
        Release(squares);
        Give(x, d);
    }

    /// <summary>The sum of a gradient per column.</summary>
    private void ColumnBiasBackward(Slot d, int rows, int width, V dBias)
    {
        int perPart = (int)Math.Ceiling(Math.Sqrt(rows));
        var sums = Allocate((long)(rows + perPart - 1) / perPart * width);
        _steps.Add(() =>
        {
            _backend.SumColumns(Of(d), View(sums), width, perPart);
            _backend.SumParts(Plain(View(sums)), dBias);
        });
        Release(sums);
    }

    private void BandBackward(Tensor node, BandLinearOp bands, Slot d)
    {
        var x = node.Parents[0];
        var (from, weight, dWeight, dBias) = (Kept(x), Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
        int height = bands.Channels * bands.Height, width = bands.Width, outWidth = bands.OutWidth, rows = _batch * height, size = node.Parents[1].Length;
        var each = bands.Bands().ToArray();
        ColumnBiasBackward(d, rows, outWidth, dBias);

        if (_nvidia is not null)
        {
            var sum = Numbers(size);
            _steps.Add(() =>
            {
                foreach (var b in each)
                    _nvidia.Product((Of(d).Behind(b.OutAt), false, outWidth, 0), (Of(from).Behind(b.InAt), true, width, 0), (Of(sum).Behind(b.WeightAt), b.Out, 0), b.Out, b.In, rows, 1);
                _backend.Convert(Of(sum), Plain(dWeight));
            });
            Release(sum);
        }
        else
        {
            // The bands use the same place one after the other.
            var cut = each.Select(b => Pieces(b.In, b.Out, height)).ToArray();
            var parts = Allocate(each.Zip(cut, (b, c) => (long)_batch * c.Pieces * b.In * b.Out).Max());
            _steps.Add(() =>
            {
                foreach (var (b, (pieces, chunk)) in each.Zip(cut))
                {
                    var some = Plain(View(parts).SubView(0, _batch * pieces * b.In * b.Out));
                    _backend.Product(Of(from).Behind(b.InAt), Of(d).Behind(b.OutAt), dBias, some,
                        new StridedLayout(b.In, b.Out, height, 1, width, height * width, outWidth, 1, height * outWidth, b.In * b.Out, bias: false, pieces, chunk), _batch * pieces);
                    _backend.SumParts(some, dWeight.SubView(b.WeightAt, b.In * b.Out));
                }
            });
            Release(parts);
        }
        Done(x);

        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            var narrow = _nvidia is null ? null : Narrowed(weight, size);
            _steps.Add(() =>
            {
                foreach (var b in each)
                {
                    var (d1, x1) = (Of(d).Behind(b.OutAt), Of(to).Behind(b.InAt));
                    if (_nvidia is null) _backend.Product(d1, Plain(weight().SubView(b.WeightAt, b.In * b.Out)), dBias, x1, new BandLayout(height, b.In, b.Out, outWidth, 1, b.Out, width), _batch);
                    else _nvidia.Product((Weights(weight, narrow).Behind(b.WeightAt), true, b.Out, 0), (d1, false, outWidth, 0), (x1, width, 0), b.In, rows, b.Out, 1);
                }
            });
            if (narrow is not null) Release(narrow);
            Give(x, to);
        }
        Release(d);
    }

    private void GroupBackward(Tensor node, GroupNormOp norm, Slot d)
    {
        var x = node.Parents[0];
        var (normalized, variance) = (_normalized[node], _statistics[node].Variance);
        var (gamma, dGamma, dBeta) = (Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
        BiasBackward(d, norm.Channels, norm.Pixels, dBeta);
        var (width, height) = RowsOf(norm.Pixels);
        var rows = Allocate((long)_batch * norm.Channels * height);
        _steps.Add(() =>
        {
            _backend.SumRows(Of(d), Of(normalized), View(rows), View(rows), width, height, RowSum.Products);
            _backend.SumChannels(View(rows), dGamma, height, 1f);
        });
        Release(rows);

        if (NeedsGradient(x))
        {
            int groups = _batch * norm.Groups, size = norm.Channels / norm.Groups * norm.Pixels;
            var (wide, high) = RowsOf(size, images: 1);
            Slot mean = Allocate(groups), slope = Allocate(groups), lines = Allocate((long)groups * high);
            _steps.Add(() =>
            {
                _backend.ScaleChannels(Of(d), gamma(), norm.Pixels);
                _backend.SumRows(Of(d), Of(d), View(lines), View(lines), wide, high, RowSum.Values);
                _backend.SumChannels(View(lines), View(mean), high, 1f / size);
                _backend.SumRows(Of(d), Of(normalized), View(lines), View(lines), wide, high, RowSum.Products);
                _backend.SumChannels(View(lines), View(slope), high, 1f / size);
                _backend.GroupBackward(Of(d), Of(normalized), View(variance), View(mean), View(slope), size, norm.Epsilon);
            });
            foreach (var slot in new[] { mean, slope, lines }) Release(slot);
        }
        Release(normalized);
        Release(variance);
        Give(x, d);
    }

    /// <summary>A gradient of few numbers keeps only few groups of threads busy: into how many pieces to cut each sum until there are enough, and how long they are.</summary>
    private (int Pieces, int Chunk) Pieces(int rows, int cols, int length)
    {
        int groups = ((rows + 79) / 80) * ((cols + 63) / 64), pieces = Math.Clamp(512 / (groups * _batch), 1, Math.Max(1, length / 256));
        return (pieces, (length + pieces - 1) / pieces);
    }

    /// <summary>The sum of a gradient per channel.</summary>
    private void BiasBackward(Slot d, int channels, int pixels, V dBias)
    {
        var (width, height) = RowsOf(pixels);
        var rows = Allocate((long)_batch * channels * height);
        _steps.Add(() =>
        {
            _backend.SumRows(Of(d), Of(d), View(rows), View(rows), width, height, RowSum.Values);
            _backend.SumChannels(View(rows), dBias, height, 1f);
        });
        Release(rows);
    }

    /// <summary>From what a convolution read (<paramref name="x"/>) and the gradient of what it wrote (<paramref name="dy"/>); a transposed one gives them the other way round.</summary>
    private void WeightBackward(Conv2DShape shape, Slot x, Slot dy, V dWeight)
    {
        if (_nvidia is not null)
        {
            WithLibrary(Side.Weight, shape, x, dy, () => dWeight);
            return;
        }
        var g = new ConvGeometry(shape);
        var (pieces, chunk) = Pieces(g.Taps, g.OutC, g.OutPixels);
        int all = _batch * pieces, size = g.Taps * g.OutC;
        var parts = Allocate((long)all * size);
        _steps.Add(() =>
        {
            if (shape.IsPointwise)
                _backend.Product(Of(x), Of(dy), dWeight, Plain(View(parts)), new StridedLayout(g.InC, g.OutC, g.OutPixels, g.OutPixels, 1, g.InC * g.OutPixels, 1, g.OutPixels, g.OutC * g.OutPixels, size, bias: false, pieces, chunk), all);
            else _backend.Product(Of(x), Of(dy), dWeight, Plain(View(parts)), new ConvWeightLayout(g, pieces, chunk), all);
            _backend.SumParts(Plain(View(parts)), dWeight);
        });
        Release(parts);
    }

    /// <summary>With 16 bits, room for a copy of a weight that has them too, because the libraries want the same on both sides.</summary>
    private Slot? Narrowed(Func<V> weight, int size)
    {
        if (!_half) return null;
        var copy = Numbers(size);
        _steps.Add(() => _backend.Convert(Plain(weight()), Of(copy)));
        return copy;
    }

    private ArrayView1D<T, Stride1D.Dense> Weights(Func<V> weight, Slot? narrowed) => narrowed is null ? weight().Cast<float, T>() : Of(narrowed);

    /// <summary>One direction of a convolution with NVIDIA's libraries: from two of <paramref name="x"/>, <paramref name="y"/> and <paramref name="weight"/> to the third.</summary>
    private void WithLibrary(Side side, Conv2DShape s, Slot x, Slot y, Func<V> weight)
    {
        var nvidia = _nvidia!;
        int size = s.InC * s.KH * s.KW * s.OutC;
        if (s.IsPointwise)
        {
            // An image has the numbers of a channel next to each other, so a channel is what cuBLAS calls a column.
            int pixels = s.InH * s.InW;
            long nextX = (long)s.InC * pixels, nextY = (long)s.OutC * pixels;
            var narrow = side == Side.Weight ? null : Narrowed(weight, size);
            if (side == Side.Output) _steps.Add(() => nvidia.Product((Of(x), false, pixels, nextX), (Weights(weight, narrow), true, s.OutC, 0), (Of(y), pixels, nextY), pixels, s.OutC, s.InC, _batch));
            else if (side == Side.Input) _steps.Add(() => nvidia.Product((Of(y), false, pixels, nextY), (Weights(weight, narrow), false, s.OutC, 0), (Of(x), pixels, nextX), pixels, s.InC, s.OutC, _batch));
            else
            {
                var perImage = Numbers((long)_batch * size);
                _steps.Add(() =>
                {
                    nvidia.Product((Of(y), true, pixels, nextY), (Of(x), false, pixels, nextX), (Of(perImage), s.OutC, size), s.OutC, s.InC, pixels, _batch);
                    _backend.SumParts(Of(perImage), weight());
                });
                Release(perImage);
            }
            if (narrow is not null) Release(narrow);
            return;
        }

        var plan = nvidia.Plan<T>(s, _batch, side);
        _plans.Add(plan);
        Slot turned = Numbers(size), work = Allocate(plan.Workspace);
        _steps.Add(() =>
        {
            if (side != Side.Weight) _backend.Turn(Plain(weight()), Of(turned), s.OutC);
            plan.Run(Of(x), Of(turned), Of(y), View(work));
            if (side == Side.Weight) _backend.Turn(Of(turned), Plain(weight()), size / s.OutC);
        });
        Release(turned);
        Release(work);
    }

    /// <summary>A gradient for <paramref name="tensor"/>, whose place now belongs to it; a second one is added to the first.</summary>
    private void Give(Tensor tensor, Slot gradient)
    {
        if (!NeedsGradient(tensor) || tensor.Parents.Count == 0) Release(gradient);
        else if (_grads.TryGetValue(tensor, out var first))
        {
            _steps.Add(() => _backend.AddInto(Of(first), Of(gradient)));
            Release(gradient);
        }
        else _grads[tensor] = gradient;
    }

    /// <summary>
    /// Divides the pixels of an image over threads, to add them up in two steps: <c>Height</c> threads that take
    /// <c>Width</c> pixels each, and then those of a channel in all images. The two steps are made about equally long,
    /// with threads in multiples of 32 where the image allows it, because so many read memory together.
    /// </summary>
    /// <param name="images">How many images go into one sum.</param>
    private (int Width, int Height) RowsOf(int pixels, int images)
    {
        double ideal = Math.Sqrt((double)pixels * images);
        return Enumerable.Range(1, pixels).Where(width => pixels % width == 0).Select(width => (Width: width, Height: pixels / width))
            .OrderBy(r => r.Height % 32 == 0 ? 0 : 1).ThenBy(r => Math.Abs(Math.Log(r.Width / ideal))).First();
    }

    private (int Width, int Height) RowsOf(int pixels) => RowsOf(pixels, _batch);

    /// <summary>One number out of many: threads that take 1024 each, then 64 of those, and then what is left.</summary>
    public void Total(V values, V rows, V blocks, V total, RowSum what, float scale)
    {
        _backend.SumRows(Plain(values), Plain(values), rows, rows, 1024, (int)rows.Length, what);
        _backend.SumRows(Plain(rows), Plain(rows), blocks, blocks, 64, (int)blocks.Length, RowSum.Values);
        _backend.SumChannels(blocks, total, (int)blocks.Length, scale);
    }
}
