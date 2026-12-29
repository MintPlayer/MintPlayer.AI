using MintPlayer.AI.ReinforcementLearning.Core.Numerics;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// Finite-difference checks of the operations on images (M76). They need no other library to be right, unlike
/// <see cref="ConvGoldenTests"/>, which compares with PyTorch.
/// </summary>
public class ImageOpsGradCheckTests
{
    private readonly System.Random _random = new(5);

    private Tensor Noise(params int[] shape)
    {
        var data = new float[shape.Aggregate(1, (a, b) => a * b)];
        for (int i = 0; i < data.Length; i++) data[i] = _random.NextSingle() * 1.6f - 0.8f;
        return new Tensor(data, shape) { RequiresGrad = true };
    }

    /// <summary>The loss is a weighted sum in double, so that the differences are not lost in rounding.</summary>
    private void Check(Func<Tensor[], Tensor> operation, params Tensor[] inputs)
    {
        const float step = 1e-2f;
        var output = operation(inputs);
        var weights = Noise(output.Shape);
        output.Mul(new Tensor(weights.Data, weights.Shape)).Sum().Backward();
        double Loss() => operation(inputs).Data.Zip(weights.Data, (a, b) => (double)a * b).Sum();
        foreach (var input in inputs)
            for (int i = 0; i < input.Length; i++)
            {
                float original = input.Data[i];
                input.Data[i] = original + step;
                double plus = Loss();
                input.Data[i] = original - step;
                double numeric = (plus - Loss()) / (2 * step);
                input.Data[i] = original;
                Assert.True(Math.Abs(numeric - input.Grad![i]) < 2e-3 * Math.Max(1, Math.Abs(numeric)), $"element {i}: {input.Grad[i]} instead of {numeric}");
            }
    }

    [Fact]
    public void Conv2D_with_settings_per_direction()
    {
        var shape = new Conv2DShape(2, 7, 9, 3, 3, 2, StrideH: 2, StrideW: 3, PadH: 2, PadW: 1, DilationH: 2);
        Check(t => t[0].Conv2D(t[1], t[2], shape), Noise(2, 2 * 7 * 9), Noise(12, 3), Noise(3));
    }

    [Fact]
    public void Conv1x1() => Check(t => t[0].Conv1x1(t[1], t[2], 3, 4), Noise(2, 3 * 5), Noise(3, 4), Noise(4));

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 3)]
    public void DepthwiseConv2D(int strideH, int strideW)
    {
        var shape = new Conv2DShape(2, 9, 7, 2, 3, 5, strideH, strideW, PadH: 3, PadW: 2, DilationH: 3);
        Check(t => t[0].DepthwiseConv2D(t[1], t[2], shape), Noise(2, 2 * 9 * 7), Noise(2, 15), Noise(2));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BatchNorm2D(bool training)
    {
        // The statistics of use must stay put while the inputs are moved, so every call gets its own.
        Check(t => t[0].BatchNorm2D(t[1], t[2], new Tensor([0.1f, -0.2f], 2), new Tensor([0.5f, 1.5f], 2), training),
            Noise(3, 2 * 4), Noise(2), Noise(2));
    }

    [Theory]
    [InlineData(2, 2, 2, 2, 0, 0)]
    [InlineData(4, 3, 2, 1, 1, 0)]
    [InlineData(2, 3, 3, 2, 0, 1)] // the stride leaves gaps in one direction
    public void ConvTranspose2D(int kH, int kW, int strideH, int strideW, int padH, int padW)
    {
        var shape = new ConvTranspose2DShape(3, 4, 5, 2, kH, kW, strideH, strideW, padH, padW);
        Check(t => t[0].ConvTranspose2D(t[1], t[2], shape), Noise(2, 3 * 4 * 5), Noise(2 * kH * kW, 3), Noise(2));
    }

    [Fact]
    public void ConcatChannels() => Check(t => t[0].ConcatChannels(t[1], 2, 1, 3, 4), Noise(2, 24), Noise(2, 12));

    [Fact]
    public void ConcatChannels_of_one_tensor_with_itself() => Check(t => t[0].ConcatChannels(t[0], 2, 2, 3, 2), Noise(2, 12));

    [Fact]
    public void Sigmoid() => Check(t => t[0].Sigmoid(), Noise(2, 6));

    [Fact]
    public void Mul()
    {
        Check(t => t[0].Mul(t[1]), Noise(2, 6), Noise(2, 6));
        Check(t => t[0].Mul(t[0]), Noise(2, 6));
        var mix = new Tensor(Noise(2, 6).Data, 2, 6);
        Check(t => mix.Mul(t[0]), Noise(2, 6));
        Assert.Null(mix.Grad);
    }

    [Fact]
    public void AddChannelOffset() => Check(t => t[0].AddChannelOffset(t[1], 2, 3, 4), Noise(2, 24), Noise(2, 4));

    [Fact]
    public void BceWithLogits()
    {
        var targets = new Tensor([0f, 0.5f, 1f, 1f, 0f, 0.5f], 2, 3);
        var weights = new Tensor([1f, 5f, 10f, 2f, 3f, 4f], 2, 3);
        Check(t => t[0].BceWithLogits(targets, weights), Noise(2, 3));
    }

    [Fact]
    public void Wrong_sizes_are_refused()
    {
        var x = Noise(1, 2 * 4 * 4);
        Assert.Throws<ArgumentException>(() => x.Conv2D(Noise(2 * 9 * 9, 1), Noise(1), new Conv2DShape(2, 4, 4, 1, 9, 9)));
        Assert.Throws<ArgumentException>(() => x.DepthwiseConv2D(Noise(2, 9), Noise(2), new Conv2DShape(2, 4, 4, 3, 3, 3)));
        Assert.Throws<ArgumentException>(() => x.ConvTranspose2D(Noise(4, 2), Noise(1), new ConvTranspose2DShape(2, 4, 4, 1, 1, 1, PadH: 2)));
        Assert.Throws<ArgumentException>(() => x.ConvTranspose2D(Noise(2, 4), Noise(1), new ConvTranspose2DShape(2, 4, 4, 1, 2, 2)));
        Assert.Throws<ArgumentException>(() => x.ConcatChannels(x, 2, 1, 4, 4));
        Assert.Throws<ArgumentException>(() => x.Conv1x1(Noise(3, 2), Noise(2), 3, 2));
        Assert.Throws<ArgumentException>(() => x.AddChannelOffset(Noise(2, 3), 2, 4, 4));
        Assert.Throws<ArgumentException>(() => x.BceWithLogits(Noise(1, 32), new Tensor(new float[32], 1, 32)));
    }
}
