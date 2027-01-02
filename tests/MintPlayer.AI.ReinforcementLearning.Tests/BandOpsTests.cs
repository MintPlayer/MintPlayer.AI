using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using static MintPlayer.AI.ReinforcementLearning.Tests.UNetOpsTests;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// The operations of a network with bands (M78), each against PyTorch (<c>tools/generate_bands_goldens.py</c>), on the device
/// against the autograd in 32 and 16 bits, and as ONNX in ONNX Runtime.
/// </summary>
public class BandOpsTests
{
    private const int C = 3, H = 6, W = 8;
    private static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "bands_golden.json"))).RootElement;

    private static Xoshiro256StarStar Rng(ulong seed = 7) => new(seed);
    private static int[] Integers(JsonElement parent, string name) => [.. parent.GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];

    /// <summary>An operation without weights: its output and its input gradient.</summary>
    internal static void MatchesPyTorch(JsonElement g, Func<Tensor, int[], Tensor> operation)
    {
        int[] shape = Integers(g, "shape");
        float[] data = ConvGoldenTests.Floats(g, "x");
        var x = new Tensor(data, 2, data.Length / 2) { RequiresGrad = true };
        var y = operation(x, shape);
        y.Mul(new Tensor(ConvGoldenTests.Floats(g, "seed"), y.Shape)).Sum().Backward();
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "y"), y.Data, 1e-6, "output");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dx"), x.Grad!, 1e-6, "input gradient");
    }

    /// <summary>An operation with weights: its output, and the gradients of its input and of each weight.</summary>
    internal static void MatchesPyTorch(JsonElement g, Func<Tensor, int[], Tensor[], Tensor> operation, params string[] names)
    {
        var weights = names.Select(name => ConvGoldenTests.Floats(g, name)).Select(w => new Tensor(w, w.Length) { RequiresGrad = true }).ToArray();
        MatchesPyTorch(g, (x, shape) => operation(x, shape, weights));
        foreach (var (name, weight) in names.Zip(weights)) ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "d" + name), weight.Grad!, 1e-5, name + " gradient");
    }

    // ── RmsNorm and BandRmsNorm (#90) ──

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void RmsNorm_matches_PyTorch(int index)
        => MatchesPyTorch(Golden.GetProperty("rms")[index], (x, s, w) => x.RmsNorm(w[0], s[0], s[1], s[2]), "gamma");

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void BandRmsNorm_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("band_rms")[index];
        MatchesPyTorch(g, (x, s, w) => x.BandRmsNorm(w[0], Integers(g, "bands"), s[0], s[1]), "gamma");
    }

    private static T With<T>(T module, ulong seed) where T : IModule
    {
        var rng = Rng(seed);
        foreach (var p in module.Parameters())
            for (int i = 0; i < p.Length; i++) p.Data[i] = (float)(0.5 + rng.NextDouble());
        return module;
    }

    [Fact]
    public void RmsNorm()
    {
        var (a, norm, b) = (new Conv1x1Layer(C, 5, H, W, Rng()), With(new RmsNorm(5, H, W), 3), new Conv1x1Layer(5, 2, H, W, Rng(8)));
        OnDeviceAndInOnnx(x => b.Forward(norm.Forward(a.Forward(x)).Tanh()), [2, H, W], Named(a, norm, b));
    }

    [Theory]
    [InlineData(new[] { 1, 5, 2 })]
    [InlineData(new[] { 1, 1, 1, 1, 1, 1, 1, 1 })]
    [InlineData(new[] { 516, 1, 3 })]
    public void BandRmsNorm(int[] sizes)
    {
        var (a, norm) = (new WidthLinearLayer(C, H, W, sizes.Sum(), Rng()), With(new BandRmsNorm(C, H, sizes), 3));
        OnDeviceAndInOnnx(x => norm.Forward(a.Forward(x)).Tanh(), [C, H, sizes.Sum()], Named(a, norm));
    }

    [Fact]
    public void One_band_is_an_RmsNorm_along_the_other_axis()
    {
        var x = new Tensor([.. Enumerable.Range(0, 2 * C * W).Select(i => MathF.Sin(i))], 2, C * W);
        var gamma = new Tensor([.. Enumerable.Range(1, W).Select(i => i * 0.3f)], W);
        Assert.Equal(x.BandRmsNorm(gamma, [W], C, 1).Data, x.Permute([C, W], [1, 0]).RmsNorm(gamma, W, 1, C).Permute([W, C], [1, 0]).Data);
    }

    /// <summary>A place with only zeros gives zeros and no gradient, and numbers whose squares do not fit in 16 bits are no problem there.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Silent_and_loud_places_are_safe(bool half)
    {
        const int places = 4, channels = 3;
        float[] sound = [0, 300, 1, 0, 0, 400, 2, 0, 0, 1200, 2, 0]; // places 0 and 3 are silent; the squares of place 1 are 1,690,000
        var scale = new Conv1x1Layer(channels, channels, 1, places, Rng());
        Array.Clear(scale.Bias.Data);
        for (int i = 0; i < 9; i++) scale.Weight.Data[i] = i % 4 == 0 ? 1f : 0f; // gives what it gets
        var norm = new RmsNorm(channels, 1, places);
        Tensor[] inputs = [Tensor.Zeros(1, 12), Tensor.Zeros(1, 12), Tensor.Zeros(1, 12)];
        var output = norm.Forward(scale.Forward(inputs[0]));
        using var backend = new IlgpuBackend(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");
        using var trainer = new DeviceGraphTrainer(backend, output.L1Loss(inputs[1], inputs[2]), inputs, [.. scale.Parameters(), .. norm.Parameters()], [], 1, new(HalfPrecision: half));
        var (loss, gradients) = trainer.DebugGradients([sound, [.. Enumerable.Repeat(-1f, 12)], [.. Enumerable.Repeat(1f, 12)]]);
        Assert.True(float.IsFinite(loss));
        Assert.All(gradients.SelectMany(g => g), v => Assert.True(float.IsFinite(v) && Math.Abs(v) < 100, $"{v}"));
        using var forward = trainer.CreateForward(output, inputs[0], 1, average: false);
        var y = forward.Run(sound);
        float root = MathF.Sqrt(3);
        float[] expected = [0, 300f / 1300 * root, root / 3, 0, 0, 400f / 1300 * root, 2 * root / 3, 0, 0, 1200f / 1300 * root, 2 * root / 3, 0];
        ConvGoldenTests.Close(expected, y, half ? 1e-3 : 1e-6, "output");

        var x = new Tensor(sound, 1, 12) { RequiresGrad = true };
        x.RmsNorm(norm.Gamma, channels, 1, places).Sum().Backward();
        foreach (int silent in new[] { 0, 3, 4, 7, 8, 11 }) Assert.Equal(0f, x.Grad![silent]);
    }

    // ── Gelu (#91) ──

    [Fact]
    public void Gelu_matches_PyTorch()
    {
        var three = Tensor.Full(3f, 2, 60);
        MatchesPyTorch(Golden.GetProperty("gelu"), (x, _) => x.Mul(three).Gelu());
    }

    [Fact]
    public void Gelu()
    {
        var (a, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv1x1Layer(4, 2, H, W, Rng(8)));
        OnDeviceAndInOnnx(x => b.Forward(a.Forward(x).Gelu()), [2, H, W], Named(a, b));
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x); // with another reader, which changes nothing in what Gelu reads on the way back
            return y.Gelu().Add(y.Tanh());
        }, [4, H, W], Named(a));
    }

    // ── BandLinear (#89) ──

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void BandLinear_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("bands")[index];
        MatchesPyTorch(g, (x, s, w) => x.BandLinear(w[0], w[1], Integers(g, "ins"), Integers(g, "outs"), s[0], s[1]), "weight", "bias");
    }

    [Theory]
    [InlineData(new[] { 1, 5, 2 }, new[] { 4, 4, 4 })]
    [InlineData(new[] { 2, 2, 2, 2 }, new[] { 2, 2, 2, 2 })]
    [InlineData(new[] { 1, 1, 1, 1, 1, 1, 1, 1 }, new[] { 1, 2, 3, 1, 2, 3, 1, 90 })] // more bands than one Concat takes, and a wide one
    public void BandLinear(int[] inSizes, int[] outSizes)
    {
        var (a, bands) = (new Conv1x1Layer(C, 4, H, W, Rng()), new BandLinearLayer(4, H, inSizes, outSizes, Rng(8)));
        OnDeviceAndInOnnx(x => bands.Forward(a.Forward(x).Tanh()), [4, H, outSizes.Sum()], Named(a, bands));
    }

    [Fact]
    public void BandLinear_with_38_bands_of_516_columns_and_fewer()
    {
        // Joining 38 parts in groups of 6 takes two rounds, with one part left over. There and back, as in a splitter.
        int[] sizes = [.. Enumerable.Range(0, 37).Select(i => 1 + i % 3), 516], same = [.. Enumerable.Repeat(4, 38)];
        var (wide, there, back) = (new WidthLinearLayer(C, H, W, sizes.Sum(), Rng()), new BandLinearLayer(C, H, sizes, same, Rng(8)), new BandLinearLayer(C, H, same, [.. Enumerable.Repeat(2, 38)], Rng(9)));
        OnDeviceAndInOnnx(x => back.Forward(there.Forward(wide.Forward(x)).Tanh()), [C, H, 76], Named(wide, there, back));
    }

    [Fact]
    public void One_band_is_a_WidthLinear()
    {
        var layer = new WidthLinearLayer(C, H, W, 5, Rng());
        var flat = new Tensor(layer.Weight.Data, layer.Weight.Length) { RequiresGrad = true };
        var (x, x2) = (Input(), Input());
        var (y, y2) = (layer.Forward(x), x2.BandLinear(flat, layer.Bias, [W], [5], C, H));
        Assert.Equal(y.Data, y2.Data);
        y.Square().Sum().Backward();
        y2.Square().Sum().Backward();
        Assert.Equal(x.Grad, x2.Grad);
        Assert.Equal(layer.Weight.Grad, flat.Grad);

        Tensor Input() => new([.. Enumerable.Range(0, 2 * C * H * W).Select(i => i * 0.01f - 1f)], 2, C * H * W) { RequiresGrad = true };
    }

    [Fact]
    public void Each_band_starts_as_a_layer_of_its_own_size()
    {
        var layer = new BandLinearLayer(1, 1, [1, 400], [50, 50], Rng());
        Assert.InRange(layer.Weight.Data[..50].Max(Math.Abs), 0.5f, 1f);
        Assert.InRange(layer.Weight.Data[50..].Max(Math.Abs), 0.049f, 0.05f);
        Assert.InRange(layer.Bias.Data[50..].Max(Math.Abs), 0.03f, 0.05f);
    }

    // ── Permute and Reshape (#87) ──

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Permute_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("permute")[index];
        MatchesPyTorch(g, (x, shape) => x.Permute(shape, Integers(g, "order")));
    }

    [Theory]
    [InlineData(new[] { C, H, W }, new[] { 0, 2, 1 })]
    [InlineData(new[] { C, H, W }, new[] { 2, 0, 1 })]
    [InlineData(new[] { C * H, W }, new[] { 1, 0 })]
    [InlineData(new[] { C, 2, 3, W }, new[] { 3, 1, 0, 2 })]
    public void Permute(int[] shape, int[] order)
    {
        var a = new Conv1x1Layer(C, C, H, W, Rng());
        int[] turned = [.. order.Select(axis => shape[axis])], opposite = [.. Enumerable.Range(0, order.Length).Select(axis => Array.IndexOf(order, axis))];
        OnDeviceAndInOnnx(x => a.Forward(x).Permute(shape, order).Tanh(), turned, Named(a));

        var there = a.Forward(new Tensor([.. Enumerable.Range(0, 2 * C * H * W).Select(i => i * 0.01f)], 2, C * H * W));
        Assert.Equal(there.Data, there.Permute(shape, order).Permute(turned, opposite).Data);
    }

    [Fact]
    public void A_layer_along_another_axis()
    {
        // The second layer divides its input into other channels than the first one made, which a file has to say.
        var (a, along, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new WidthLinearLayer(4, W, H, 5, Rng(8)), new Conv1x1Layer(2, 3, W, 2 * 5, Rng(9)));
        OnDeviceAndInOnnx(x => b.Forward(along.Forward(a.Forward(x).Permute([4, H, W], [0, 2, 1]))), [3, 1, 2 * W * 5], Named(a, along, b));
    }

    [Fact]
    public void A_reshaped_result_that_others_read_too()
    {
        // Before and after: an activation that reads its own result, a layer that reads its input, and a sum.
        var (a, b, c) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv1x1Layer(8, 8, H, W / 2, Rng(8)), new Conv1x1Layer(4, 4, H, W, Rng(9)));
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x).Tanh();
            var other = y.Reshape(x.Rows, 8, H, W / 2).Reshape(x.Rows, 4 * H * W);
            return b.Forward(other).Add(c.Forward(y)).Add(y.Mul(other));
        }, [4, H, W], Named(a, b, c));
    }

    [Fact]
    public void A_reshaped_result_at_the_end_keeps_its_place()
    {
        var (a, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv1x1Layer(4, 4, H, W, Rng(8)));
        OnDeviceAndInOnnx(x => b.Forward(a.Forward(x).Relu()).Reshape(x.Rows, 4 * H, W).Reshape(x.Rows, 4 * H * W), [4, H, W], Named(a, b));
    }

    [Fact]
    public void An_input_and_a_wrong_order_are_refused()
    {
        var x = Tensor.Zeros(1, C * H * W);
        Assert.Throws<ArgumentException>(() => x.Permute([C, H, W], [0, 1]));
        Assert.Throws<ArgumentException>(() => x.Permute([C, H, W], [0, 1, 1]));
        Assert.Throws<ArgumentException>(() => x.Permute([C, H, W + 1], [0, 2, 1]));
        Assert.Throws<ArgumentException>(() => x.SliceChannels(2, 2, C, H, W));
    }

    // ── SliceChannels (#88) ──

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void SliceChannels_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("slice")[index];
        MatchesPyTorch(g, (x, s) => x.SliceChannels(g.GetProperty("at").GetInt32(), g.GetProperty("count").GetInt32(), s[0], s[1], s[2]));
    }

    [Fact]
    public void A_gated_layer()
    {
        var a = new Conv1x1Layer(C, 8, H, W, Rng());
        OnDeviceAndInOnnx(x =>
        {
            var both = a.Forward(x);
            return both.SliceChannels(0, 4, 8, H, W).Mul(both.SliceChannels(4, 4, 8, H, W).Sigmoid());
        }, [4, H, W], Named(a));
    }

    [Theory]
    [InlineData(0, 2)] // the end is not used
    [InlineData(3, 2)] // the beginning is not used
    [InlineData(1, 1)]
    public void Channels_that_nobody_takes_get_no_gradient(int from, int count)
    {
        var (a, b) = (new Conv1x1Layer(C, 5, H, W, Rng()), new Conv1x1Layer(count, 2, H, W, Rng(8)));
        OnDeviceAndInOnnx(x => b.Forward(a.Forward(x).SliceChannels(from, count, 5, H, W).Relu()), [2, H, W], Named(a, b));
    }

    [Fact]
    public void Slices_that_overlap_and_a_whole_beside_them()
    {
        var a = new Conv1x1Layer(C, 5, H, W, Rng());
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x);
            return y.SliceChannels(0, 3, 5, H, W).ConcatChannels(y.SliceChannels(1, 2, 5, H, W), 3, 2, H, W).Add(y);
        }, [5, H, W], Named(a));
    }

    [Fact]
    public void Both_halves_together_are_the_original()
    {
        var x = new Tensor([.. Enumerable.Range(0, 2 * 4 * H * W).Select(i => i * 0.01f)], 2, 4 * H * W) { RequiresGrad = true };
        var y = x.SliceChannels(0, 2, 4, H, W).ConcatChannels(x.SliceChannels(2, 2, 4, H, W), 2, 2, H, W);
        Assert.Equal(x.Data, y.Data);
        y.Sum().Backward();
        Assert.All(x.Grad!, v => Assert.Equal(1f, v));
    }
}
