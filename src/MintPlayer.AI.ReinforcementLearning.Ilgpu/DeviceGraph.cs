using ILGPU;
using ILGPU.Runtime;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using static MintPlayer.AI.ReinforcementLearning.Ilgpu.IlgpuBackend;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>A place in the memory of a <see cref="DeviceGraph"/>.</summary>
internal sealed record Slot(long Offset, int Length);

/// <summary>
/// A recorded graph as a fixed list of kernel launches. The list is written once, in the order in which it runs, and
/// while it is written every intermediate result gets a place in one block of memory, which is given out again as soon as
/// nothing further down the list reads it. So nothing is allocated or decided while it runs.
/// </summary>
internal sealed class DeviceGraph : IDisposable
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
    private readonly bool _backward;
    private long _top, _peak;
    private MemoryBuffer1D<float, Stride1D.Dense>? _memory;

    /// <param name="root">The loss (with <paramref name="backward"/>) or the output.</param>
    /// <param name="stored">Parameters and then buffers, as they lie in <paramref name="weights"/>; the gradients have the parameters at the same places.</param>
    public DeviceGraph(IlgpuBackend backend, Tensor root, IReadOnlyList<Tensor> inputs, IReadOnlyList<Tensor> stored, Func<V> weights, V gradients, int batch, bool backward, bool reuse)
    {
        (_backend, _weights, _gradients, _batch, _backward, _reuse) = (backend, weights, gradients, batch, backward, reuse);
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
            _values[input] = Allocate(input);
            _readers[input] = int.MaxValue / 2;
        }
        Inputs = inputs.Select(i => _values[i]).ToArray();

        var order = Order(root);
        foreach (var node in order) Count(node);
        foreach (var node in order) Forward(node, node == root);
        if (backward)
            for (int i = order.Count - 1; i >= 0; i--) Backward(order[i]);
        else Output = _values[root];
        PeakBytes = _peak * sizeof(float);
    }

    public IReadOnlyList<Slot> Inputs { get; }
    public Slot? Output { get; }
    /// <summary>With a loss: its value, after a run.</summary>
    public Slot? Loss { get; private set; }

    /// <summary>What the intermediate results take. Known before anything is allocated.</summary>
    public long PeakBytes { get; }

    public void AllocateMemory() => _memory ??= _backend.Accelerator.Allocate1D<float>(_peak);

    public V View(Slot slot) => _memory!.View.SubView(slot.Offset, slot.Length);

    public void Run()
    {
        foreach (var step in _steps) step();
    }

    public void Dispose() => _memory?.Dispose();

    // ── memory ──

    private Slot Allocate(Tensor like)
    {
        if (like.Length % _recordedBatch != 0) throw new NotSupportedException($"A result of {like.Length} numbers does not divide into a batch of {_recordedBatch}.");
        return Allocate((long)like.Length / _recordedBatch * _batch);
    }

    private Slot Allocate(long length)
    {
        long size = (length + Alignment - 1) / Alignment * Alignment;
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
            return new Slot(best, (int)length);
        }
        var slot = new Slot(_top, (int)length);
        _top += size;
        _peak = Math.Max(_peak, _top);
        return slot;
    }

    private void Release(Slot slot)
    {
        if (!_reuse) return;
        long offset = slot.Offset, size = ((long)slot.Length + Alignment - 1) / Alignment * Alignment;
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
        if (_stored.ContainsKey(tensor) || --_readers[tensor] > 0) return;
        Release(_values[tensor]);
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
        void Reads(Tensor tensor) => _readers[tensor] = _readers.GetValueOrDefault(tensor) + 1;
        var (op, parents) = (node.Op, node.Parents);
        switch (op)
        {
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
                if (NeedsGradient(parents[0])) Reads(parents[1]);
                if (NeedsGradient(parents[1])) Reads(parents[0]);
                break;
            case ReluOp or SigmoidOp or TanhOp:
                Data(parents[0]);
                if (_backward) Reads(node);
                break;
            case ConvTransposeOp:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                if (_backward) Reads(parents[0]);
                break;
            case ConvOp conv:
                Data(parents[0]);
                Trained(parents[1]);
                Trained(parents[2]);
                if (_backward) Reads(parents[0]);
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
            case BceWithLogitsOp:
                foreach (var parent in parents) Data(parent);
                break;
            default:
                throw new NotSupportedException($"{(op is null ? "An operation that does not describe itself" : op.GetType().Name)} (result {string.Join('x', node.Shape)}) cannot run on the device.");
        }

        void Data(Tensor tensor)
        {
            if (tensor.Parents.Count == 0 && !_values.ContainsKey(tensor)) throw new NotSupportedException($"A tensor of {string.Join('x', tensor.Shape)} goes into {op!.GetType().Name} but is not one of the inputs.");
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

    private void Forward(Tensor node, bool isRoot)
    {
        var x = node.Parents[0];
        var from = _values[x];
        if (node.Op is BceWithLogitsOp)
        {
            if (!isRoot || !_backward) throw new NotSupportedException("A loss has to be the end of the graph.");
            Slot each = Allocate(from.Length), gradient = Allocate(from.Length), rows = Allocate((from.Length + 1023) / 1024), blocks = Allocate((rows.Length + 63) / 64);
            Loss = Allocate(1);
            var (y, w, loss) = (_values[node.Parents[1]], _values[node.Parents[2]], Loss);
            _steps.Add(() =>
            {
                _backend.Bce(View(from), View(y), View(w), View(each), View(gradient));
                Total(View(each), View(rows), View(blocks), View(loss), IlgpuBackend.RowSum.Values, 1f / from.Length);
            });
            foreach (var slot in new[] { each, rows, blocks }) Release(slot);
            foreach (var parent in node.Parents) Done(parent);
            _grads[x] = gradient;
            return;
        }

        var to = _values[node] = Allocate(node);
        switch (node.Op)
        {
            case AddOp:
                var other = _values[node.Parents[1]];
                _steps.Add(() => _backend.AddTo(View(from), View(other), View(to)));
                Done(node.Parents[1]);
                break;
            case ConcatOp:
            {
                var second = _values[node.Parents[1]];
                int sizeA = from.Length / _batch, sizeB = second.Length / _batch;
                _steps.Add(() =>
                {
                    _backend.CopyBlocks(View(from), sizeA, 0, View(to), sizeA + sizeB, 0, sizeA, _batch);
                    _backend.CopyBlocks(View(second), sizeB, 0, View(to), sizeA + sizeB, sizeA, sizeB, _batch);
                });
                Done(node.Parents[1]);
                break;
            }
            case MulOp:
                var factor = _values[node.Parents[1]];
                _steps.Add(() => _backend.MulTo(View(from), View(factor), View(to)));
                Done(node.Parents[1]);
                break;
            case ReluOp:
                _steps.Add(() => _backend.ReluTo(View(from), View(to)));
                break;
            case SigmoidOp:
                _steps.Add(() => _backend.SigmoidTo(View(from), View(to)));
                break;
            case TanhOp:
                _steps.Add(() => _backend.TanhTo(View(from), View(to)));
                break;
            case ConvTransposeOp up:
            {
                var (weight, bias, g) = (Weight(node.Parents[1]), Weight(node.Parents[2]), new ConvGeometry(up.Shape.Mirror));
                _steps.Add(() => _backend.Product(weight(), View(from), bias(), View(to), new ConvInputLayout(g, bias: true), _batch * g.SH * g.SW));
                break;
            }
            case ConvOp conv:
            {
                var (weight, bias, g) = (Weight(node.Parents[1]), Weight(node.Parents[2]), new ConvGeometry(conv.Shape));
                if (conv.Depthwise) _steps.Add(() => _backend.DepthwiseForward(View(from), weight(), bias(), View(to), g));
                else if (conv.Shape.IsPointwise)
                {
                    var layout = new StridedLayout(g.OutC, g.InPixels, g.InC, 1, g.OutC, 0, g.InPixels, 1, g.InC * g.InPixels, g.OutC * g.InPixels, bias: true);
                    _steps.Add(() => _backend.Product(weight(), View(from), bias(), View(to), layout, _batch));
                }
                else _steps.Add(() => _backend.Product(weight(), View(from), bias(), View(to), new ConvForwardLayout(g), _batch));
                break;
            }
            case BatchNormOp norm:
            {
                var (gamma, beta, runningMean, runningVariance) = (Weight(node.Parents[1]), Weight(node.Parents[2]), Weight(norm.RunningMean), Weight(norm.RunningVariance));
                if (!norm.Training)
                {
                    _steps.Add(() =>
                    {
                        _backend.Normalize(View(from), runningMean(), runningVariance(), View(to), norm.Pixels, norm.Epsilon);
                        _backend.ScaleShift(View(to), gamma(), beta(), View(to), norm.Pixels);
                    });
                    break;
                }
                var (width, height) = RowsOf(norm.Pixels);
                Slot normalized = Allocate(node), mean = Allocate(norm.Channels), variance = Allocate(norm.Channels), rows = Allocate((long)_batch * norm.Channels * height);
                float count = (float)_batch * norm.Pixels;
                _steps.Add(() =>
                {
                    _backend.SumRows(View(from), View(from), View(rows), width, height, IlgpuBackend.RowSum.Values);
                    _backend.SumChannels(View(rows), View(mean), height, 1f / count);
                    _backend.SumRows(View(from), View(mean), View(rows), width, height, IlgpuBackend.RowSum.SquaredDistance, norm.Channels);
                    _backend.SumChannels(View(rows), View(variance), height, 1f / count);
                    _backend.MoveStatistics(View(mean), View(variance), runningMean(), runningVariance(), norm.Momentum, count / (count - 1f));
                    _backend.Normalize(View(from), View(mean), View(variance), View(normalized), norm.Pixels, norm.Epsilon);
                    _backend.ScaleShift(View(normalized), gamma(), beta(), View(to), norm.Pixels);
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
            case ChannelOffsetOp offset:
                var added = Weight(node.Parents[1]);
                _steps.Add(() => _backend.AddOffset(View(from), added(), View(to), offset.Height, offset.Width));
                break;
        }
        Done(x);
    }

    private void Backward(Tensor node)
    {
        if (node.Op is BceWithLogitsOp) return; // its gradient came with the loss
        if (!_grads.Remove(node, out var d)) return;
        var x = node.Parents[0];
        switch (node.Op)
        {
            case AddOp:
                if (NeedsGradient(x) && NeedsGradient(node.Parents[1]))
                {
                    var copy = Allocate(d.Length);
                    _steps.Add(() => View(d).CopyTo(_backend.Accelerator.DefaultStream, View(copy)));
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
                    var part = Allocate((long)size * _batch);
                    _steps.Add(() => _backend.CopyBlocks(View(d), sizeA + sizeB, at, View(part), size, 0, size, _batch));
                    Give(parent, part);
                }
                Release(d);
                break;
            }
            case MulOp:
            {
                var other = node.Parents[1];
                bool first = NeedsGradient(x), second = NeedsGradient(other);
                var (a, b) = (_values[x], _values[other]);
                if (first && second)
                {
                    var copy = Allocate(d.Length); // before d itself changes
                    _steps.Add(() =>
                    {
                        _backend.MulTo(View(d), View(a), View(copy));
                        _backend.MulTo(View(d), View(b), View(d));
                    });
                    Done(x);
                    Done(other);
                    Give(other, copy);
                    Give(x, d);
                }
                else
                {
                    var (kept, into, fixedSide) = first ? (b, x, other) : (a, other, x);
                    _steps.Add(() => _backend.MulTo(View(d), View(kept), View(d)));
                    Done(fixedSide);
                    Give(into, d);
                }
                break;
            }
            case ReluOp or SigmoidOp or TanhOp:
                var y = _values[node];
                _steps.Add(node.Op switch
                {
                    SigmoidOp => () => _backend.SigmoidBackward(View(d), View(y)),
                    TanhOp => () => _backend.TanhBackward(View(d), View(y)),
                    _ => () => _backend.LaunchReluBackward(View(d), View(y)),
                });
                Done(node);
                Give(x, d);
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
                    _backend.SumRows(View(d), View(d), View(rows), width, height, IlgpuBackend.RowSum.Values);
                    _backend.SumChannels(View(rows), dBeta, height, 1f);
                    _backend.SumRows(View(d), View(normalized), View(rows), width, height, IlgpuBackend.RowSum.Products);
                    _backend.SumChannels(View(rows), dGamma, height, 1f);
                    if (further) _backend.NormBackward(View(d), View(normalized), gamma(), View(variance), dGamma, dBeta, norm.Pixels, norm.Epsilon, (float)_batch * norm.Pixels);
                });
                foreach (var slot in new[] { rows, normalized, variance }) Release(slot);
                Give(x, d);
                break;
            }
            case ChannelOffsetOp offset:
                var dOffset = Gradient(node.Parents[1]);
                _steps.Add(() => _backend.OffsetBackward(View(d), dOffset, offset.Height, offset.Width));
                Give(x, d);
                break;
        }
    }

    private void ConvBackward(Tensor node, ConvOp conv, Slot d)
    {
        var (x, g) = (node.Parents[0], new ConvGeometry(conv.Shape));
        var (from, weight, dWeight, dBias) = (_values[x], Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));

        BiasBackward(d, g.OutC, g.OutPixels, dBias);

        if (conv.Depthwise)
        {
            var parts = Allocate((long)_batch * g.OutH * g.InC * g.KH * g.KW);
            _steps.Add(() =>
            {
                _backend.DepthwiseWeight(View(from), View(d), View(parts), g);
                _backend.SumParts(View(parts), dWeight);
            });
            Release(parts);
        }
        else WeightBackward(g, conv.Shape.IsPointwise, from, d, dWeight);
        Done(x);

        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            if (conv.Depthwise) _steps.Add(() => _backend.DepthwiseInput(View(d), weight(), View(to), g));
            else if (conv.Shape.IsPointwise)
            {
                var layout = new StridedLayout(g.InC, g.OutPixels, g.OutC, g.OutC, 1, 0, g.OutPixels, 1, g.OutC * g.OutPixels, g.InC * g.OutPixels, bias: false);
                _steps.Add(() => _backend.Product(weight(), View(d), dBias, View(to), layout, _batch));
            }
            else _steps.Add(() => _backend.Product(weight(), View(d), dBias, View(to), new ConvInputLayout(g), _batch * g.SH * g.SW));
            Give(x, to);
        }
        Release(d);
    }

    /// <summary>The kernels of a convolution with their roles exchanged: <c>g</c> goes from the large image to the small one, so here the large one is the output.</summary>
    private void TransposedBackward(Tensor node, ConvTransposeOp up, Slot d)
    {
        var (x, g) = (node.Parents[0], new ConvGeometry(up.Shape.Mirror));
        var (from, weight, dWeight, dBias) = (_values[x], Weight(node.Parents[1]), Gradient(node.Parents[1]), Gradient(node.Parents[2]));
        BiasBackward(d, g.InC, g.InPixels, dBias);
        WeightBackward(g, pointwise: false, d, from, dWeight);
        Done(x);
        if (NeedsGradient(x))
        {
            var to = Allocate(x);
            _steps.Add(() => _backend.Product(weight(), View(d), dBias, View(to), new ConvForwardLayout(g, bias: false), _batch));
            Give(x, to);
        }
        Release(d);
    }

    /// <summary>The sum of a gradient per channel.</summary>
    private void BiasBackward(Slot d, int channels, int pixels, V dBias)
    {
        var (width, height) = RowsOf(pixels);
        var rows = Allocate((long)_batch * channels * height);
        _steps.Add(() =>
        {
            _backend.SumRows(View(d), View(d), View(rows), width, height, IlgpuBackend.RowSum.Values);
            _backend.SumChannels(View(rows), dBias, height, 1f);
        });
        Release(rows);
    }

    /// <summary>From what a convolution read (<paramref name="x"/>) and the gradient of what it wrote (<paramref name="dy"/>); a transposed one gives them the other way round.</summary>
    private void WeightBackward(ConvGeometry g, bool pointwise, Slot x, Slot dy, V dWeight)
    {
        // A gradient of few numbers keeps only few groups busy: cut the sum in pieces until there are enough.
        int groups = ((g.Taps + 79) / 80) * ((g.OutC + 63) / 64), pieces = Math.Clamp(512 / (groups * _batch), 1, Math.Max(1, g.OutPixels / 256));
        int chunk = (g.OutPixels + pieces - 1) / pieces, all = _batch * pieces, size = g.Taps * g.OutC;
        var parts = Allocate((long)all * size);
        _steps.Add(() =>
        {
            if (pointwise)
                _backend.Product(View(x), View(dy), dWeight, View(parts), new StridedLayout(g.InC, g.OutC, g.OutPixels, g.OutPixels, 1, g.InC * g.OutPixels, 1, g.OutPixels, g.OutC * g.OutPixels, size, bias: false, pieces, chunk), all);
            else _backend.Product(View(x), View(dy), dWeight, View(parts), new ConvWeightLayout(g, pieces, chunk), all);
            _backend.SumParts(View(parts), dWeight);
        });
        Release(parts);
    }

    /// <summary>A gradient for <paramref name="tensor"/>, whose place now belongs to it; a second one is added to the first.</summary>
    private void Give(Tensor tensor, Slot gradient)
    {
        if (!NeedsGradient(tensor) || tensor.Parents.Count == 0) Release(gradient);
        else if (_grads.TryGetValue(tensor, out var first))
        {
            _steps.Add(() => _backend.LaunchAddInto(View(first), View(gradient)));
            Release(gradient);
        }
        else _grads[tensor] = gradient;
    }

    /// <summary>
    /// Divides the pixels of an image over threads, to add them up in two steps: <c>Height</c> threads that take
    /// <c>Width</c> pixels each, and then those of a channel in all images. The two steps are made about equally long,
    /// with threads in multiples of 32 where the image allows it, because so many read memory together.
    /// </summary>
    private (int Width, int Height) RowsOf(int pixels)
    {
        double ideal = Math.Sqrt((double)pixels * _batch);
        return Enumerable.Range(1, pixels).Where(width => pixels % width == 0).Select(width => (Width: width, Height: pixels / width))
            .OrderBy(r => r.Height % 32 == 0 ? 0 : 1).ThenBy(r => Math.Abs(Math.Log(r.Width / ideal))).First();
    }

    /// <summary>One number out of many: threads that take 1024 each, then 64 of those, and then what is left.</summary>
    internal void Total(V values, V rows, V blocks, V total, IlgpuBackend.RowSum what, float scale)
    {
        _backend.SumRows(values, values, rows, 1024, (int)rows.Length, what);
        _backend.SumRows(rows, rows, blocks, 64, (int)blocks.Length, IlgpuBackend.RowSum.Values);
        _backend.SumChannels(blocks, total, (int)blocks.Length, scale);
    }
}
