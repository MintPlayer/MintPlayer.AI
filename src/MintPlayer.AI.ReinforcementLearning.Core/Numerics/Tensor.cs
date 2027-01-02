using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Core.Numerics;

/// <summary>
/// A dense float32 tensor (flat row-major buffer + shape) with tape-based reverse-mode
/// autodiff at tensor granularity: each op records its parents and a backward closure;
/// <see cref="Backward"/> topologically sorts the graph and accumulates gradients.
/// </summary>
public sealed partial class Tensor
{
    private readonly float[]? _data;
    private Tensor[]? _parents;
    private Action? _backwardFn;

    /// <summary>What made this tensor, when it was recorded by an operation that describes itself (see <see cref="TensorOp"/>).</summary>
    public TensorOp? Op { get; private set; }

    /// <summary>What this tensor was made from; empty for a leaf and for anything made without recording.</summary>
    public IReadOnlyList<Tensor> Parents => _parents ?? [];

    public Tensor(float[] data, params int[] shape)
    {
        int expected = 1;
        foreach (int d in shape) expected *= d;
        if (data.Length != expected)
            throw new ArgumentException($"Data length {data.Length} does not match shape ({string.Join('x', shape)}).");
        _data = data;
        Length = data.Length;
        Shape = shape;
    }

    /// <summary>A result that was only recorded (see <see cref="GradMode.ShapesOnly"/>).</summary>
    private Tensor(int[] shape) => (Shape, Length) = (shape, checked(shape.Aggregate(1, (a, b) => a * b)));

    public float[] Data => _data ?? throw new InvalidOperationException($"This result of {string.Join('x', Shape)} has no numbers: it was recorded with GradMode.ShapesOnly(), to be compiled or written to a file. An operation that reads it here cannot be recorded in that way.");
    public int[] Shape { get; }
    public int Length { get; }
    public int Rank => Shape.Length;

    /// <summary>Rows of a rank-2 tensor (batch dimension by convention).</summary>
    public int Rows => Shape[0];

    /// <summary>Columns of a rank-2 tensor.</summary>
    public int Cols => Shape[^1];

    /// <summary>Set on leaf tensors (parameters) that should receive gradients.</summary>
    public bool RequiresGrad { get; init; }

    public float[]? Grad { get; private set; }

    /// <summary>True if backward needs to propagate into this tensor (parameter or interior node).</summary>
    internal bool NeedsGrad => RequiresGrad || _parents is not null;

    public static Tensor Zeros(params int[] shape)
    {
        int length = 1;
        foreach (int d in shape) length *= d;
        return new Tensor(new float[length], shape);
    }

    public static Tensor Full(float value, params int[] shape)
    {
        var t = Zeros(shape);
        Array.Fill(t.Data, value);
        return t;
    }

    public static Tensor Scalar(float value) => new([value], 1);

    /// <summary>Gaussian-filled tensor (Box–Muller), for weight initialization.</summary>
    public static Tensor RandomNormal(Xoshiro256StarStar rng, float mean, float std, params int[] shape)
    {
        var t = Zeros(shape);
        for (int i = 0; i < t.Data.Length; i += 2)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            double radius = Math.Sqrt(-2.0 * Math.Log(u1));
            t.Data[i] = mean + std * (float)(radius * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < t.Data.Length)
                t.Data[i + 1] = mean + std * (float)(radius * Math.Sin(2.0 * Math.PI * u2));
        }
        return t;
    }

    public void EnsureGrad() => Grad ??= new float[Length];

    public void ZeroGrad()
    {
        if (Grad is not null) Array.Clear(Grad);
    }

    /// <summary>A new leaf tensor sharing this tensor's buffer but cut off from the graph.</summary>
    public Tensor Detach() => new(Data, Shape);

    /// <summary>
    /// Backpropagates from this scalar through the recorded graph,
    /// accumulating into the <see cref="Grad"/> of every tensor that needs one.
    /// </summary>
    public void Backward()
    {
        if (Length != 1)
            throw new InvalidOperationException("Backward() must be called on a scalar (loss) tensor.");
        _ = Data; // refuses a recording without numbers

        var order = new List<Tensor>();
        var visited = new HashSet<Tensor>();
        var stack = new Stack<(Tensor Node, bool Expanded)>();
        stack.Push((this, false));
        while (stack.Count > 0)
        {
            var (node, expanded) = stack.Pop();
            if (expanded)
            {
                order.Add(node);
                continue;
            }
            if (!visited.Add(node)) continue;
            stack.Push((node, true));
            if (node._parents is not null)
                foreach (var parent in node._parents)
                    stack.Push((parent, false));
        }

        EnsureGrad();
        Grad![0] = 1f;
        for (int i = order.Count - 1; i >= 0; i--)
            order[i]._backwardFn?.Invoke();
    }

    /// <summary>
    /// Creates an op result, recording parents and the backward closure only when
    /// gradients are enabled and some parent needs them (so no-grad regions and
    /// constant subgraphs cost nothing).
    /// </summary>
    internal static Tensor MakeResult(float[] data, int[] shape, Tensor[] parents, Func<Tensor, Action> makeBackward, TensorOp? op = null)
    {
        var result = new Tensor(data, shape);
        if (GradMode.Enabled && Array.Exists(parents, p => p.NeedsGrad))
        {
            result._parents = parents;
            result.Op = op;
            result._backwardFn = makeBackward(result);
        }
        return result;
    }

    /// <summary>
    /// With <see cref="GradMode.ShapesOnly"/>: the result of an operation as it is recorded, before anything is calculated. Otherwise
    /// null, and the operation goes on.
    /// </summary>
    private static Tensor? WithoutNumbers(int[] shape, Tensor[] parents, TensorOp op)
    {
        if (!GradMode.OnlyShapes) return null;
        var result = new Tensor(shape);
        if (GradMode.Enabled && Array.Exists(parents, p => p.NeedsGrad)) (result._parents, result.Op) = (parents, op);
        return result;
    }
}

/// <summary>
/// Disables gradient recording for a scope (target-network evaluation, action selection):
/// <c>using (GradMode.NoGrad()) { ... }</c>.
/// </summary>
public static class GradMode
{
    [ThreadStatic] private static int _noGradDepth;

    [ThreadStatic] private static int _shapesDepth;

    public static bool Enabled => _noGradDepth == 0;

    internal static bool OnlyShapes => _shapesDepth > 0;

    /// <summary>
    /// Records without calculating: <c>using (GradMode.ShapesOnly()) { ... }</c>. The results have sizes and a description, but no
    /// numbers, so recording a large network for the device or for a file takes next to no memory and time. Inputs, weights and
    /// statistics keep their numbers. <see cref="Nn.BatchNorm2D"/> does not move its statistics, as it does when it calculates.
    /// Only operations with a <see cref="TensorOp"/> can be recorded in this way.
    /// </summary>
    public static IDisposable ShapesOnly()
    {
        _shapesDepth++;
        return new Scope(() => _shapesDepth--);
    }

    public static IDisposable NoGrad()
    {
        _noGradDepth++;
        return new Scope(() => _noGradDepth--);
    }

    private sealed class Scope(Action end) : IDisposable
    {
        private bool _disposed;

        public void Dispose()
        {
            if (!_disposed)
            {
                _disposed = true;
                end();
            }
        }
    }
}
