using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Core.Nn;

/// <summary>
/// A module with numbers that training changes but no gradient does, such as the running statistics of
/// <see cref="BatchNorm2D"/>. They are apart from <see cref="IModule.Parameters"/> on purpose: that list decides what
/// an optimizer moves and how checkpoints are laid out. Whoever saves, copies or averages such a network needs both.
/// </summary>
public interface IHasBuffers
{
    IEnumerable<Tensor> Buffers();
}

/// <summary>
/// The convolution layers of a network that is trained with labels. Weights and biases start as in PyTorch: uniform
/// within ±1/√(inputs of one output).
/// </summary>
public abstract class ConvLayer(Conv2DShape shape, Tensor weight, Tensor? bias) : IModule
{
    public Conv2DShape Shape { get; } = shape;
    public Tensor Weight { get; } = weight;
    public bool HasBias => bias is not null;
    public Tensor Bias => bias ?? throw new InvalidOperationException("This layer was made without a bias.");

    public abstract Tensor Forward(Tensor input);

    public IEnumerable<Tensor> Parameters() => bias is null ? [Weight] : [Weight, bias];

    protected internal static Tensor Uniform(Xoshiro256StarStar rng, int inputs, params int[] shape)
    {
        var tensor = Tensor.Zeros(shape);
        double bound = 1 / Math.Sqrt(inputs);
        for (int i = 0; i < tensor.Length; i++) tensor.Data[i] = (float)((rng.NextDouble() * 2 - 1) * bound);
        return new Tensor(tensor.Data, shape) { RequiresGrad = true };
    }
}

/// <summary>Every output channel sees every input channel. Weight [inC·kH·kW, outC].</summary>
public sealed class Conv2DLayer(Conv2DShape shape, Xoshiro256StarStar rng)
    : ConvLayer(shape, Uniform(rng, shape.InC * shape.KH * shape.KW, shape.InC * shape.KH * shape.KW, shape.OutC),
        Uniform(rng, shape.InC * shape.KH * shape.KW, shape.OutC))
{
    public override Tensor Forward(Tensor input) => input.Conv2D(Weight, Bias, Shape);
}

/// <summary>One filter per channel. Weight [C, kH·kW].</summary>
public sealed class DepthwiseConv2DLayer(Conv2DShape shape, Xoshiro256StarStar rng)
    : ConvLayer(shape, Uniform(rng, shape.KH * shape.KW, shape.InC, shape.KH * shape.KW), Uniform(rng, shape.KH * shape.KW, shape.InC))
{
    public override Tensor Forward(Tensor input) => input.DepthwiseConv2D(Weight, Bias, Shape);
}

/// <summary>Mixes the channels of each pixel. Weight [inC, outC].</summary>
public sealed class Conv1x1Layer(int inC, int outC, int height, int width, Xoshiro256StarStar rng, bool bias = true)
    : ConvLayer(new Conv2DShape(inC, height, width, outC, 1, 1), Uniform(rng, inC, inC, outC), bias ? Uniform(rng, inC, outC) : null)
{
    public override Tensor Forward(Tensor input) => input.Conv1x1(Weight, HasBias ? Bias : null, Shape.InC, Shape.OutC);
}

/// <summary>
/// Enlarges an image (PyTorch's <c>ConvTranspose2d</c>): 2x2 with stride 2, or 4x4 with stride 2 and padding 1, doubles both
/// sides. Weight [outC·kH·kW, inC]. It starts as in PyTorch, which here counts the outputs instead of the inputs.
/// </summary>
public sealed class ConvTranspose2DLayer(ConvTranspose2DShape shape, Xoshiro256StarStar rng) : IModule
{
    public ConvTranspose2DShape Shape { get; } = shape;
    public Tensor Weight { get; } = ConvLayer.Uniform(rng, shape.OutC * shape.KH * shape.KW, shape.OutC * shape.KH * shape.KW, shape.InC);
    public Tensor Bias { get; } = ConvLayer.Uniform(rng, shape.OutC * shape.KH * shape.KW, shape.OutC);

    public Tensor Forward(Tensor input) => input.ConvTranspose2D(Weight, Bias, Shape);
    public IEnumerable<Tensor> Parameters() => [Weight, Bias];
}

/// <summary>
/// Connects all columns of a row with each other, with the same weights for every channel and row (PyTorch's <c>Linear</c> on
/// the last axis of an image, and it starts like that). Weight [width, outWidth].
/// </summary>
public sealed class WidthLinearLayer(int channels, int height, int width, int outWidth, Xoshiro256StarStar rng) : IModule
{
    public Tensor Weight { get; } = ConvLayer.Uniform(rng, width, width, outWidth);
    public Tensor Bias { get; } = ConvLayer.Uniform(rng, width, outWidth);

    public Tensor Forward(Tensor input) => input.WidthLinear(Weight, Bias, channels, height);
    public IEnumerable<Tensor> Parameters() => [Weight, Bias];
}

/// <summary>
/// A fully connected layer of its own for each band of columns, such as the tones of a sound in bands of unequal width. The
/// weight has the [in, out] of every band behind each other, and each starts as a <c>Linear</c> of PyTorch of that size.
/// </summary>
public sealed class BandLinearLayer : IModule
{
    private readonly int _channels, _height;
    private readonly int[] _inSizes, _outSizes;

    public BandLinearLayer(int channels, int height, int[] inSizes, int[] outSizes, Xoshiro256StarStar rng)
    {
        (_channels, _height, _inSizes, _outSizes) = (channels, height, [.. inSizes], [.. outSizes]);
        Weight = Joined([.. inSizes.Zip(outSizes, (@in, @out) => ConvLayer.Uniform(rng, @in, @in * @out))]);
        Bias = Joined([.. inSizes.Zip(outSizes, (@in, @out) => ConvLayer.Uniform(rng, @in, @out))]);

        static Tensor Joined(Tensor[] parts) => new([.. parts.SelectMany(p => p.Data)], parts.Sum(p => p.Length)) { RequiresGrad = true };
    }

    public Tensor Weight { get; }
    public Tensor Bias { get; }

    public Tensor Forward(Tensor input) => input.BandLinear(Weight, Bias, _inSizes, _outSizes, _channels, _height);
    public IEnumerable<Tensor> Parameters() => [Weight, Bias];
}

/// <summary>
/// Normalization per example and group of channels (PyTorch's <c>GroupNorm</c>), for batches too small for
/// <see cref="BatchNorm2D"/>. With one group it takes the whole image together, with as many groups as channels each apart.
/// </summary>
public sealed class GroupNorm(int groups, int channels, float eps = 1e-5f) : IModule
{
    public int Groups => groups;
    public Tensor Gamma { get; } = new(Tensor.Full(1f, channels).Data, channels) { RequiresGrad = true };
    public Tensor Beta { get; } = new(new float[channels], channels) { RequiresGrad = true };

    public Tensor Forward(Tensor input) => input.GroupNorm(Gamma, Beta, groups, eps);
    public IEnumerable<Tensor> Parameters() => [Gamma, Beta];
}

/// <summary>Root mean square normalization over the channels of each place, with one gamma for each channel. See <see cref="Tensor.RmsNorm"/>.</summary>
public sealed class RmsNorm(int channels, int height, int width, float eps = 1e-12f) : IModule
{
    public Tensor Gamma { get; } = new(Tensor.Full(1f, channels).Data, channels) { RequiresGrad = true };

    public Tensor Forward(Tensor input) => input.RmsNorm(Gamma, channels, height, width, eps);
    public IEnumerable<Tensor> Parameters() => [Gamma];
}

/// <summary>The same along the width, for each band of columns apart, with one gamma for each column. See <see cref="Tensor.BandRmsNorm"/>.</summary>
public sealed class BandRmsNorm(int channels, int height, int[] sizes, float eps = 1e-12f) : IModule
{
    public Tensor Gamma { get; } = new(Tensor.Full(1f, sizes.Sum()).Data, sizes.Sum()) { RequiresGrad = true };

    public Tensor Forward(Tensor input) => input.BandRmsNorm(Gamma, sizes, channels, height, eps);
    public IEnumerable<Tensor> Parameters() => [Gamma];
}

/// <summary>
/// Batch normalization per channel (PyTorch's <c>BatchNorm2d</c>, with its defaults). Set <see cref="Training"/> to
/// false to use the network: then it normalizes with the statistics that it gathered, and an image is no longer
/// judged by the others in its batch.
/// </summary>
public sealed class BatchNorm2D(int channels, float momentum = 0.1f, float eps = 1e-5f) : IModule, IHasBuffers
{
    public bool Training { get; set; } = true;
    public Tensor Gamma { get; } = new(Tensor.Full(1f, channels).Data, channels) { RequiresGrad = true };
    public Tensor Beta { get; } = new(new float[channels], channels) { RequiresGrad = true };
    public Tensor RunningMean { get; } = Tensor.Zeros(channels);
    public Tensor RunningVariance { get; } = Tensor.Full(1f, channels);

    public Tensor Forward(Tensor input) => input.BatchNorm2D(Gamma, Beta, RunningMean, RunningVariance, Training, momentum, eps);
    public IEnumerable<Tensor> Parameters() => [Gamma, Beta];
    public IEnumerable<Tensor> Buffers() => [RunningMean, RunningVariance];
}
