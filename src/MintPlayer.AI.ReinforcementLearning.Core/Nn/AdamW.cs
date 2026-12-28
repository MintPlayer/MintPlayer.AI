using System.Numerics.Tensors;
using Tensor = MintPlayer.AI.ReinforcementLearning.Core.Numerics.Tensor;

namespace MintPlayer.AI.ReinforcementLearning.Core.Nn;

/// <summary>
/// Adam with weight decay apart from the gradient (Loshchilov &amp; Hutter 2019), in the order of PyTorch: first the
/// weights shrink by <c>learningRate · weightDecay</c>, then the Adam step. A class of its own, so that
/// <see cref="Adam"/> and its checkpoints stay what they are.
/// </summary>
public sealed class AdamW
{
    private readonly Tensor[] _parameters;

    public AdamW(IEnumerable<Tensor> parameters, float learningRate = 1e-3f, float weightDecay = 1e-2f,
        float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f)
    {
        _parameters = parameters.ToArray();
        FirstMoments = _parameters.Select(p => new float[p.Length]).ToArray();
        SecondMoments = _parameters.Select(p => new float[p.Length]).ToArray();
        (LearningRate, WeightDecay, Beta1, Beta2, Epsilon) = (learningRate, weightDecay, beta1, beta2, epsilon);
    }

    /// <summary>May change at every step, for a schedule.</summary>
    public float LearningRate { get; set; }
    public float WeightDecay { get; }
    public float Beta1 { get; }
    public float Beta2 { get; }
    public float Epsilon { get; }

    /// <summary>Steps taken; together with the moments all that is needed to continue exactly.</summary>
    public int StepCount { get; set; }
    public float[][] FirstMoments { get; }
    public float[][] SecondMoments { get; }

    public void Step()
    {
        StepCount++;
        float correction1 = (float)(1 - Math.Pow(Beta1, StepCount)), correction2 = (float)(1 - Math.Pow(Beta2, StepCount));
        float shrink = 1f - LearningRate * WeightDecay;
        for (int p = 0; p < _parameters.Length; p++)
        {
            var grad = _parameters[p].Grad;
            if (grad is null) continue;
            var (data, m, v) = (_parameters[p].Data, FirstMoments[p], SecondMoments[p]);
            for (int i = 0; i < data.Length; i++)
            {
                m[i] = Beta1 * m[i] + (1f - Beta1) * grad[i];
                v[i] = Beta2 * v[i] + (1f - Beta2) * grad[i] * grad[i];
                data[i] = data[i] * shrink - LearningRate * (m[i] / correction1) / (MathF.Sqrt(v[i] / correction2) + Epsilon);
            }
        }
    }

    public void ZeroGrad()
    {
        foreach (var p in _parameters) p.ZeroGrad();
    }

    /// <summary>Scales all gradients so that their global L2 norm is at most <paramref name="maxNorm"/>. Returns the norm from before.</summary>
    public float ClipGradNorm(float maxNorm)
    {
        double squares = 0;
        foreach (var p in _parameters)
            if (p.Grad is not null) squares += TensorPrimitives.SumOfSquares<float>(p.Grad);
        float norm = (float)Math.Sqrt(squares);
        if (norm > maxNorm)
            foreach (var p in _parameters)
                if (p.Grad is not null) TensorPrimitives.Multiply(p.Grad, maxNorm / (norm + 1e-6f), p.Grad);
        return norm;
    }
}

/// <summary>
/// A running average of the numbers of a network, which usually does better than the last step itself. Give it the
/// parameters <b>and</b> the buffers: averaged weights with the statistics of other weights do not belong together.
/// The first <see cref="Update"/> copies.
/// </summary>
public sealed class WeightAverage(IEnumerable<Tensor> tensors, float decay)
{
    private readonly Tensor[] _tensors = tensors.ToArray();
    private float[][]? _values;

    public float Decay { get; } = decay;
    public int Updates { get; set; }

    /// <summary>In the order of the tensors that were given.</summary>
    public float[][] Values => _values ??= _tensors.Select(t => new float[t.Length]).ToArray();

    public void Update()
    {
        for (int t = 0; t < _tensors.Length; t++)
        {
            var (from, to) = (_tensors[t].Data, Values[t]);
            if (Updates == 0) from.CopyTo(to, 0);
            else
                for (int i = 0; i < to.Length; i++) to[i] = Decay * to[i] + (1f - Decay) * from[i];
        }
        Updates++;
    }

    /// <summary>Puts the average in the network until the result is disposed, to evaluate or to export it.</summary>
    public IDisposable Use()
    {
        Swap();
        return new Undo(this);
    }

    private void Swap()
    {
        for (int t = 0; t < _tensors.Length; t++)
        {
            var (a, b) = (_tensors[t].Data, Values[t]);
            for (int i = 0; i < a.Length; i++) (a[i], b[i]) = (b[i], a[i]);
        }
    }

    private sealed class Undo(WeightAverage? average) : IDisposable
    {
        private WeightAverage? _average = average;

        public void Dispose()
        {
            _average?.Swap();
            _average = null;
        }
    }
}
