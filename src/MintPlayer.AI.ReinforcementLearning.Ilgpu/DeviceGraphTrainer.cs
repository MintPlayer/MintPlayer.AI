using ILGPU;
using ILGPU.Runtime;
using MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using static MintPlayer.AI.ReinforcementLearning.Ilgpu.IlgpuBackend;

namespace MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>How a <see cref="DeviceGraphTrainer"/> learns: AdamW, clipping of the global gradient norm, and a running average of the weights.</summary>
/// <param name="AverageDecay">0 for no running average.</param>
/// <param name="ReuseBuffers">False gives every intermediate result memory of its own, to compare with.</param>
/// <param name="Libraries">Let NVIDIA's libraries do the matrix products and convolutions. The last digits differ from those of our own kernels.</param>
/// <param name="HalfPrecision">
/// Keep the results of the layers and their gradients in 16 bits, which takes about half the memory. Weights, their
/// gradients and the state of the optimizer stay in 32. Numbers above 65,504 do not fit, so scale the inputs. A step whose
/// gradients became too large for 16 bits is skipped, and the next ones use a smaller <see cref="DeviceGraphTrainer.LossScale"/>. To know
/// that, every step waits for the device.
/// </param>
public sealed record DeviceTrainingOptions(float WeightDecay = 1e-2f, float Beta1 = 0.9f, float Beta2 = 0.999f, float Epsilon = 1e-8f,
    float ClipNorm = float.PositiveInfinity, float AverageDecay = 0f, bool ReuseBuffers = true, NvidiaLibraries? Libraries = null, bool HalfPrecision = false);

/// <summary>
/// Trains a network on the device from a recording of it, so that a new network needs no trainer of its own (PLAN
/// M76.4). Run the network once with the ordinary operations, on the CPU and with a batch of one, give the loss, and
/// the graph behind it becomes a fixed list of kernels. Weights, gradients, moments and intermediate results stay on
/// the device: a batch goes in, and the loss comes out.
/// <para>
/// What it can run is what describes itself with a <see cref="TensorOp"/>; anything else is refused when it is made, not
/// while it runs. The tensors of the recorded network get the trained numbers back with <see cref="CopyToNetwork"/>.
/// </para>
/// </summary>
public sealed class DeviceGraphTrainer : IDisposable
{
    private readonly IlgpuBackend _backend;
    private readonly DeviceTrainingOptions _options;
    private readonly IDeviceGraph _graph;
    private readonly Tensor[] _stored;
    private readonly int _trainable;
    private readonly string _signature;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _weights, _gradients, _m, _v, _average, _rows, _blocks, _squaredNorm;
    private MemoryBuffer1D<float, Stride1D.Dense>? _gradientSum, _lossSum; // for a step with several batches
    private int _step, _averageUpdates, _goodSteps;

    /// <param name="loss">A recorded loss (<see cref="Tensor.BceWithLogits"/>, <see cref="Tensor.L1Loss"/>, <see cref="Tensor.SquaredLoss"/>), or several in <see cref="Tensor.SumLosses"/>.</param>
    /// <param name="inputs">The tensors that change with every batch, in the order in which <see cref="Step"/> gets them.</param>
    /// <param name="buffers">Numbers that training changes without a gradient (running statistics).</param>
    /// <param name="batch">Examples in a batch, whatever the recording had.</param>
    public DeviceGraphTrainer(IlgpuBackend backend, Tensor loss, IReadOnlyList<Tensor> inputs, IEnumerable<Tensor> parameters, IEnumerable<Tensor> buffers, int batch, DeviceTrainingOptions options)
    {
        (_backend, _options, Batch) = (backend, options, batch);
        var trainable = parameters.ToArray();
        _stored = [.. trainable, .. buffers];
        _trainable = trainable.Sum(p => p.Length);
        int all = _stored.Sum(t => t.Length);
        _signature = string.Join(' ', _stored.Select(t => string.Join('x', t.Shape)));
        var acc = backend.Accelerator;
        lock (backend.DeviceLock)
        {
            if (options.Libraries is not null) backend.Nvidia(options.Libraries); // refuses before anything is allocated
            _weights = acc.Allocate1D<float>(all);
            _gradients = Zeros(_trainable);
            _m = Zeros(_trainable);
            _v = Zeros(_trainable);
            _average = Zeros(all);
            _rows = Zeros((_trainable + 1023) / 1024);
            _blocks = Zeros(((int)_rows.Length + 63) / 64);
            _squaredNorm = Zeros(1);
            _graph = Graph(loss, inputs, () => _weights.View, batch, backward: true, options.ReuseBuffers);
            if (options.HalfPrecision) _graph.Scale = 65536f;
            CopyFromNetwork();
        }

        MemoryBuffer1D<float, Stride1D.Dense> Zeros(int length)
        {
            var buffer = acc.Allocate1D<float>(length);
            buffer.MemSetToZero();
            return buffer;
        }
    }

    private IDeviceGraph Graph(Tensor root, IReadOnlyList<Tensor> inputs, Func<ArrayView1D<float, Stride1D.Dense>> weights, int batch, bool backward, bool reuse)
    {
        return !_options.HalfPrecision ? Of<Full>() : _backend.Accelerator.AcceleratorType == AcceleratorType.CPU ? Of<SmallOnCpu>() : Of<Small>();

        IDeviceGraph Of<T>() where T : unmanaged, INumber<T> => new DeviceGraph<T>(_backend, root, inputs, _stored, weights, _gradients.View, batch, backward, reuse, _options.Libraries);
    }

    public int Batch { get; }

    /// <summary>What the intermediate results take on the device; known before the first step allocates it.</summary>
    public long IntermediateBytes => _graph.PeakBytes;

    /// <summary>
    /// With <see cref="DeviceTrainingOptions.HalfPrecision"/>: what the loss is multiplied with, so that small gradients do not vanish in 16 bits.
    /// It is halved when a step is skipped, and doubled after 2,000 good ones in a row. Otherwise 1.
    /// </summary>
    public float LossScale => _graph.Scale;

    /// <summary>Steps taken, those before a restart included and those that were skipped not.</summary>
    public int StepCount => _step;

    /// <summary>
    /// Each loss of the last step that read them, without its factor and in the order of <see cref="Tensor.SumLosses"/>, because
    /// their sum hides which one gets better. Empty before that.
    /// </summary>
    public IReadOnlyList<float> LastLosses { get; private set; } = [];

    /// <summary>
    /// One training step. Each input holds the whole batch. Reading the loss waits for the device; without it the call
    /// returns NaN as soon as the work is queued.
    /// </summary>
    public float Step(IReadOnlyList<float[]> inputs, float learningRate, bool readLoss = true)
    {
        lock (_backend.DeviceLock)
        {
            Gradients(inputs);
            Update(_gradients.View, learningRate);
            return readLoss ? ReadLoss(_graph.View(_graph.Losses!)) : float.NaN;
        }
    }

    /// <summary>
    /// One training step from several batches, each as large as <see cref="Batch"/>, for examples of which only few fit on the
    /// device. The gradient and the loss are the mean over the batches, so for a network whose examples do not depend on each
    /// other it is the step of one large batch, with the same learning rate and <see cref="DeviceTrainingOptions.ClipNorm"/>.
    /// With <c>BatchNorm2D</c> it is not: each batch is normalized by itself, and moves the running statistics. <c>GroupNorm</c> has
    /// no such problem.
    /// </summary>
    public float Step(IReadOnlyList<IReadOnlyList<float[]>> batches, float learningRate, bool readLoss = true)
    {
        if (batches.Count == 0) throw new ArgumentException("A step needs at least one batch.");
        if (batches.Count == 1) return Step(batches[0], learningRate, readLoss);
        foreach (var batch in batches) Check(batch); // before anything has changed
        lock (_backend.DeviceLock)
        {
            _gradientSum ??= _backend.Accelerator.Allocate1D<float>(_trainable);
            _lossSum ??= _backend.Accelerator.Allocate1D<float>(_graph.Factors.Count);
            for (int i = 0; i < batches.Count; i++)
            {
                Gradients(batches[i]);
                var losses = _graph.View(_graph.Losses!);
                if (i == 0)
                {
                    _gradients.View.CopyTo(_backend.Accelerator.DefaultStream, _gradientSum.View);
                    losses.CopyTo(_backend.Accelerator.DefaultStream, _lossSum.View);
                }
                else
                {
                    _backend.LaunchAddInto(_gradientSum.View, _gradients.View);
                    _backend.LaunchAddInto(_lossSum.View, losses);
                }
            }
            _backend.ScaleBy(_gradientSum.View, 1f / batches.Count);
            _backend.ScaleBy(_lossSum.View, 1f / batches.Count);
            Update(_gradientSum.View, learningRate);
            return readLoss ? ReadLoss(_lossSum.View) : float.NaN;
        }
    }

    private void Update(ArrayView1D<float, Stride1D.Dense> gradient, float learningRate)
    {
        if (_options.HalfPrecision) _backend.ScaleBy(gradient, 1f / _graph.Scale);
        _graph.Total(gradient, _rows.View, _blocks.View, _squaredNorm.View, RowSum.Squares, 1f);
        if (_options.HalfPrecision && !Usable()) return;
        _step++;
        float correction1 = (float)(1 - Math.Pow(_options.Beta1, _step)), correction2 = (float)(1 - Math.Pow(_options.Beta2, _step));
        _backend.AdamWUpdate(_weights.View.SubView(0, _trainable), gradient, _m.View, _v.View, _squaredNorm.View,
            new AdamWStep(learningRate, 1f - learningRate * _options.WeightDecay, _options.Beta1, _options.Beta2, _options.Epsilon, correction1, correction2, _options.ClipNorm));
        if (_options.AverageDecay > 0)
        {
            _backend.MoveAverage(_average.View, _weights.View, _averageUpdates == 0 ? 0f : _options.AverageDecay);
            _averageUpdates++;
        }
    }

    /// <summary>Whether everything fitted in 16 bits, and the scale for the next step.</summary>
    private bool Usable()
    {
        _backend.Mark(BetweenKernels);
        var norm = new float[1];
        _squaredNorm.View.CopyToCPU(norm);
        if (float.IsFinite(norm[0]))
        {
            if (++_goodSteps < 2000) return true;
            (_graph.Scale, _goodSteps) = (_graph.Scale * 2f, 0);
            return true;
        }
        if (_graph.Scale <= 1f) throw new InvalidOperationException("The gradients are not finite, however small the loss is made. A number above 65,504, such as one in an input, does not fit in half precision.");
        (_graph.Scale, _goodSteps) = (_graph.Scale / 2f, 0);
        return false;
    }

    private void Check(IReadOnlyList<float[]> inputs)
    {
        if (inputs.Count != _graph.Inputs.Count) throw new ArgumentException($"The network has {_graph.Inputs.Count} inputs, not {inputs.Count}.");
        for (int i = 0; i < inputs.Count; i++)
            if (inputs[i].Length != _graph.Inputs[i].Length) throw new ArgumentException($"Input {i} has {inputs[i].Length} numbers; a batch of {Batch} has {_graph.Inputs[i].Length}.");
    }

    private void Gradients(IReadOnlyList<float[]> inputs)
    {
        Check(inputs);
        _graph.AllocateMemory();
        _backend.Mark(BetweenKernels);
        for (int i = 0; i < inputs.Count; i++) _graph.View(_graph.Inputs[i]).CopyFromCPU(inputs[i]);
        _graph.Run();
    }

    private float ReadLoss(ArrayView1D<float, Stride1D.Dense> from)
    {
        _backend.Mark(BetweenKernels);
        var values = new float[from.Length];
        from.CopyToCPU(values);
        LastLosses = values;
        return values.Zip(_graph.Factors, (value, factor) => value * factor).Sum();
    }

    /// <summary>The loss and the gradients of one batch in the order of the parameters, without a training step (the running statistics do move). For tests.</summary>
    internal (float Loss, float[][] Gradients) DebugGradients(IReadOnlyList<float[]> inputs)
    {
        lock (_backend.DeviceLock)
        {
            _graph.AllocateMemory();
            _graph.Spoil();
            Gradients(inputs);
            var all = new float[_trainable];
            if (_options.HalfPrecision) _backend.ScaleBy(_gradients.View, 1f / _graph.Scale);
            _gradients.View.CopyToCPU(all);
            return (ReadLoss(_graph.View(_graph.Losses!)), Split(all).ToArray());
        }
    }

    private IEnumerable<float[]> Split(float[] all)
    {
        int at = 0;
        foreach (var tensor in _stored)
        {
            if (at >= all.Length) yield break;
            yield return all[at..(at += tensor.Length)];
        }
    }

    /// <summary>Puts the numbers of the network on the device.</summary>
    public void CopyFromNetwork() => Upload(_weights, _stored.SelectMany(t => t.Data).ToArray());

    /// <summary>Puts the trained numbers in the tensors of the network, or their running average.</summary>
    public void CopyToNetwork(bool average)
    {
        if (average && _averageUpdates == 0) throw new InvalidOperationException("There is no running average yet.");
        foreach (var (tensor, values) in _stored.Zip(Split(Download(average ? _average : _weights)))) values.CopyTo(tensor.Data, 0);
    }

    /// <summary>All that is needed to continue exactly from here.</summary>
    public NetworkTrainingState Export() => new(_signature, _step, Download(_weights), Download(_m), Download(_v), Download(_average), _averageUpdates, _options.HalfPrecision ? _graph.Scale : 0f, _goodSteps);

    public void Import(NetworkTrainingState state)
    {
        if (state.Signature != _signature) throw new InvalidDataException("This training state belongs to a network of other sizes.");
        Upload(_weights, state.Weights);
        Upload(_m, state.FirstMoments);
        Upload(_v, state.SecondMoments);
        Upload(_average, state.Average);
        (_step, _averageUpdates, _goodSteps) = (state.Step, state.AverageUpdates, state.GoodSteps);
        if (_options.HalfPrecision && state.LossScale > 0f) _graph.Scale = state.LossScale;
    }

    /// <summary>
    /// The same network to use instead of to train, with the weights that are on the device now and later.
    /// </summary>
    /// <param name="output">Recorded in the mode in which it is used, from the same network.</param>
    /// <param name="average">With the running average of the weights instead of the last ones.</param>
    public DeviceGraphForward CreateForward(Tensor output, Tensor input, int batch, bool average) => CreateForward(output, [input], batch, average);

    /// <summary>The same for a network with several inputs, in the order in which <see cref="DeviceGraphForward.Run(IReadOnlyList{float[]})"/> gets them.</summary>
    public DeviceGraphForward CreateForward(Tensor output, IReadOnlyList<Tensor> inputs, int batch, bool average)
        => new(_backend, Graph(output, inputs, () => average ? _average.View : _weights.View, batch, backward: false, reuse: true));

    private float[] Download(MemoryBuffer1D<float, Stride1D.Dense> buffer)
    {
        lock (_backend.DeviceLock)
        {
            var values = new float[buffer.Length];
            buffer.View.CopyToCPU(values);
            return values;
        }
    }

    private void Upload(MemoryBuffer1D<float, Stride1D.Dense> buffer, float[] values)
    {
        if (values.Length != buffer.Length) throw new InvalidDataException($"Expected {buffer.Length} numbers, got {values.Length}.");
        lock (_backend.DeviceLock) buffer.View.CopyFromCPU(values);
    }

    public void Dispose()
    {
        lock (_backend.DeviceLock)
        {
            _backend.Accelerator.Synchronize();
            _graph.Dispose();
            foreach (var buffer in new[] { _weights, _gradients, _m, _v, _average, _rows, _blocks, _squaredNorm, _gradientSum, _lossSum }) buffer?.Dispose();
        }
    }
}

/// <summary>A recorded network on the device, to use: a batch in, its output out. Made by <see cref="DeviceGraphTrainer.CreateForward"/>, and it lives no longer than that trainer.</summary>
public sealed class DeviceGraphForward : IDisposable
{
    private readonly IlgpuBackend _backend;
    private readonly IDeviceGraph _graph;

    internal DeviceGraphForward(IlgpuBackend backend, IDeviceGraph graph) => (_backend, _graph) = (backend, graph);

    public float[] Run(float[] input) => Run([input]);

    /// <param name="inputs">The whole batch of each input.</param>
    public float[] Run(IReadOnlyList<float[]> inputs)
    {
        if (inputs.Count != _graph.Inputs.Count) throw new ArgumentException($"The network has {_graph.Inputs.Count} inputs, not {inputs.Count}.");
        for (int i = 0; i < inputs.Count; i++)
            if (inputs[i].Length != _graph.Inputs[i].Length) throw new ArgumentException($"Input {i} has {inputs[i].Length} numbers instead of {_graph.Inputs[i].Length}.");
        lock (_backend.DeviceLock)
        {
            _graph.AllocateMemory();
            for (int i = 0; i < inputs.Count; i++) _graph.View(_graph.Inputs[i]).CopyFromCPU(inputs[i]);
            _graph.Run();
            var output = new float[_graph.Output!.Length];
            _graph.View(_graph.Output).CopyToCPU(output);
            return output;
        }
    }

    public void Dispose()
    {
        lock (_backend.DeviceLock)
        {
            _backend.Accelerator.Synchronize();
            _graph.Dispose();
        }
    }
}
