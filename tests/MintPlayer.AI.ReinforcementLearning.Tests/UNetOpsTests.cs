using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// The operations of a U-Net (M77), each in three ways: against PyTorch (<c>tools/generate_unet_goldens.py</c>), on the
/// device against the autograd, and as ONNX in ONNX Runtime. Finite differences are in <see cref="ImageOpsGradCheckTests"/>.
/// </summary>
public class UNetOpsTests
{
    private const int C = 3, H = 6, W = 8;
    private static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "unet_golden.json"))).RootElement;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");
    private static Xoshiro256StarStar Rng(ulong seed = 7) => new(seed);

    private static float[] Noise(int length, int seed)
    {
        var random = new System.Random(seed);
        return Enumerable.Range(0, length).Select(_ => random.NextSingle() * 2f - 1f).ToArray();
    }

    /// <summary>
    /// A small network from [N, C·H·W], recorded with one example and run with three. The gradients have to be those of the
    /// autograd, the same to the last bit when memory is not given out again, and close to them in 16 bits. The ONNX file has to
    /// give the same output. The memory of the graph is filled with what is not a number first, so nothing reads what was not written.
    /// </summary>
    internal static void OnDeviceAndInOnnx(Func<Tensor, Tensor> network, int[] outputShape, params (string Name, Tensor Tensor)[] weights)
    {
        const int n = 3;
        int size = outputShape.Aggregate(1, (a, b) => a * b);
        float[][] batch = [Noise(n * C * H * W, 1), Noise(n * size, 2).Select(v => v > 0 ? 1f : 0f).ToArray(), Noise(n * size, 3).Select(v => 2f + v).ToArray()];
        var parameters = weights.Select(w => w.Tensor).ToArray();

        var input = new Tensor(batch[0], n, C * H * W);
        var expected = network(input);
        Assert.Equal([n, size], expected.Shape);
        var expectedLoss = expected.BceWithLogits(new Tensor(batch[1], n, size), new Tensor(batch[2], n, size));
        foreach (var p in parameters) p.ZeroGrad();
        expectedLoss.Backward();
        Assert.Null(input.Grad);

        Tensor[] recorded = [Tensor.Zeros(1, C * H * W), Tensor.Zeros(1, size), Tensor.Zeros(1, size)];
        var output = network(recorded[0]);
        var loss = output.BceWithLogits(recorded[1], recorded[2]);
        using var backend = Backend();
        var results = new List<float[][]>();
        foreach (bool reuse in new[] { true, false })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, recorded, parameters, [], n, new(ReuseBuffers: reuse));
            var (value, gradients) = trainer.DebugGradients(batch);
            Assert.Equal(expectedLoss.Data[0], value, 4);
            for (int i = 0; i < parameters.Length; i++)
                if (parameters[i].Grad!.All(v => Math.Abs(v) < 1e-6)) Assert.All(gradients[i], v => Assert.True(Math.Abs(v) < 1e-6)); // cancelled by a normalization: only rounding is left
                else ConvGoldenTests.Close(parameters[i].Grad!, gradients[i], 1e-4, weights[i].Name);
            results.Add(gradients);
            using var forward = trainer.CreateForward(output, recorded[0], n, average: false);
            ConvGoldenTests.Close(expected.Data, forward.Run(batch[0]), 1e-5, "output on the device");
        }
        Assert.Equal(results[0], results[1]);

        // Recorded without numbers, it is the same network to the last bit.
        Tensor shape, lossShape;
        using (GradMode.ShapesOnly()) lossShape = (shape = network(recorded[0])).BceWithLogits(recorded[1], recorded[2]);
        Assert.Throws<InvalidOperationException>(() => shape.Data);
        using (var trainer = new DeviceGraphTrainer(backend, lossShape, recorded, parameters, [], n, new()))
        {
            Assert.Equal(results[0], trainer.DebugGradients(batch).Gradients);
            using DeviceGraphForward a = trainer.CreateForward(output, recorded[0], n, average: false), b = trainer.CreateForward(shape, recorded[0], n, average: false);
            Assert.Equal(a.Run(batch[0]), b.Run(batch[0]));
        }

        using (var half = new DeviceGraphTrainer(backend, loss, recorded, parameters, [], n, new(HalfPrecision: true)))
        {
            var (_, gradients) = half.DebugGradients(batch);
            for (int i = 0; i < parameters.Length; i++)
                if (parameters[i].Grad!.Any(v => Math.Abs(v) >= 1e-6)) ConvGoldenTests.Close(parameters[i].Grad!, gradients[i], 3e-2, $"{weights[i].Name} in 16 bits");
            using var forward = half.CreateForward(output, recorded[0], n, average: false);
            ConvGoldenTests.Close(expected.Data, forward.Run(batch[0]), 1e-2, "output in 16 bits");
        }

        using var file = new MemoryStream();
        var onnx = new OnnxNetwork(shape, recorded[0], [C, H, W], weights);
        onnx.Write(file, "test");
        ConvGoldenTests.Close(expected.Data, OnnxRun.Run(file.ToArray(), ("input", batch[0], [C, H, W])), 1e-5, "output of the ONNX file");
        var before = parameters.Select(p => p.Data.ToArray()).ToArray();
        foreach (var p in parameters) Array.Clear(p.Data);
        file.Position = 0;
        onnx.Read(file);
        for (int i = 0; i < parameters.Length; i++) Assert.Equal(before[i], parameters[i].Data);
    }

    internal static (string, Tensor)[] Named(params IModule[] layers) => layers.SelectMany((l, i) => l.Parameters().Select((p, k) => ($"layer{i}.{k}", p))).ToArray();

    [Theory]
    [InlineData(2, 2, 2, 2, 0, 0)]
    [InlineData(4, 4, 2, 2, 1, 1)]
    [InlineData(3, 2, 1, 3, 1, 0)]
    [InlineData(2, 3, 3, 2, 0, 1)]
    public void ConvTranspose2D(int kH, int kW, int strideH, int strideW, int padH, int padW)
    {
        var before = new Conv2DLayer(new(C, H, W, 5, 3, 3, PadH: 1, PadW: 1), Rng());
        var up = new ConvTranspose2DLayer(new(5, H, W, 2, kH, kW, strideH, strideW, padH, padW), Rng(8));
        OnDeviceAndInOnnx(x => up.Forward(before.Forward(x)), [2, up.Shape.OutH, up.Shape.OutW], Named(before, up));
    }

    [Fact]
    public void ConvTranspose2D_undoes_the_size_of_a_strided_convolution()
    {
        var down = new Conv2DLayer(new(C, H, W, 5, 2, 2, 2, 2), Rng());
        var up = new ConvTranspose2DLayer(new(5, down.Shape.OutH, down.Shape.OutW, C, 2, 2, 2, 2), Rng(8));
        Assert.Equal((H, W), (up.Shape.OutH, up.Shape.OutW));
        OnDeviceAndInOnnx(x => up.Forward(down.Forward(x)).Relu(), [C, H, W], Named(down, up));
    }

    [Fact]
    public void ConcatChannels_as_a_skip_connection()
    {
        // The first result goes around the second layer and into it, so it gets two gradients.
        var (a, b, c) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv2DLayer(new(4, H, W, 2, 3, 3, PadH: 1, PadW: 1), Rng(8)), new Conv1x1Layer(6, 2, H, W, Rng(9)));
        OnDeviceAndInOnnx(x =>
        {
            var skip = a.Forward(x).Relu();
            return c.Forward(b.Forward(skip).ConcatChannels(skip, 2, 4, H, W));
        }, [2, H, W], Named(a, b, c));
    }

    [Fact]
    public void ConcatChannels_with_an_input_and_with_itself()
    {
        var a = new Conv1x1Layer(C, 2, H, W, Rng());
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x);
            return x.ConcatChannels(y.ConcatChannels(y, 2, 2, H, W), C, 4, H, W);
        }, [C + 4, H, W], Named(a));
    }

    [Fact]
    public void A_mask_times_an_input()
    {
        var a = new Conv1x1Layer(C, C, H, W, Rng());
        OnDeviceAndInOnnx(x => a.Forward(x).Sigmoid().Mul(x), [C, H, W], Named(a));
        OnDeviceAndInOnnx(x => x.Mul(a.Forward(x).Sigmoid()), [C, H, W], Named(a));
    }

    [Fact]
    public void A_gate_between_two_results()
    {
        var (a, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv1x1Layer(C, 4, H, W, Rng(8)));
        OnDeviceAndInOnnx(x => a.Forward(x).Tanh().Mul(b.Forward(x).Sigmoid()), [4, H, W], Named(a, b));
    }

    [Fact]
    public void A_result_times_itself()
    {
        var (a, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new Conv1x1Layer(4, 2, H, W, Rng(8)));
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x);
            return b.Forward(y.Mul(y));
        }, [2, H, W], Named(a, b));
    }

    [Fact]
    public void WidthLinear_as_a_bottleneck()
    {
        var (a, down, up) = (new Conv1x1Layer(C, 4, H, W, Rng()), new WidthLinearLayer(4, H, W, 3, Rng(8)), new WidthLinearLayer(4, H, 3, W, Rng(9)));
        OnDeviceAndInOnnx(x =>
        {
            var y = a.Forward(x);
            return y.Add(up.Forward(down.Forward(y).Relu()));
        }, [4, H, W], Named(a, down, up));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void GroupNorm(int groups)
    {
        var (a, norm, b) = (new Conv1x1Layer(C, 4, H, W, Rng()), new GroupNorm(groups, 4), new Conv1x1Layer(4, 2, H, W, Rng(8)));
        Noise(4, 5).CopyTo(norm.Gamma.Data, 0);
        Noise(4, 6).CopyTo(norm.Beta.Data, 0);
        OnDeviceAndInOnnx(x => b.Forward(norm.Forward(a.Forward(x)).Relu()), [2, H, W], Named(a, norm, b));
    }

    [Fact]
    public void GroupNorm_of_an_example_does_not_depend_on_its_batch()
    {
        var norm = new GroupNorm(1, C);
        float[] one = Noise(C * H * W, 1), batch = [.. Noise(C * H * W, 2), .. one, .. Noise(3 * C * H * W, 3)];
        Tensor[] recorded = [Tensor.Zeros(1, C * H * W), Tensor.Zeros(1, C * H * W), Tensor.Zeros(1, C * H * W)];
        var output = norm.Forward(recorded[0]);
        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, output.L1Loss(recorded[1], recorded[2]), recorded, norm.Parameters(), [], 1, new());
        using DeviceGraphForward alone = trainer.CreateForward(output, recorded[0], 1, average: false), together = trainer.CreateForward(output, recorded[0], 5, average: false);
        // To the last bit, on both.
        Assert.Equal(alone.Run(one), together.Run(batch)[one.Length..(2 * one.Length)]);
        Assert.Equal(norm.Forward(new Tensor(one, 1, one.Length)).Data, norm.Forward(new Tensor(batch, 5, one.Length)).Data[one.Length..(2 * one.Length)]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void GroupNorm_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("group")[index];
        Tensor Leaf(string name, params int[] sizes) => new(ConvGoldenTests.Floats(g, name), sizes) { RequiresGrad = true };
        var (x, gamma, beta) = (Leaf("x", 2, 4 * 3 * 5), Leaf("gamma", 4), Leaf("beta", 4));
        var y = x.GroupNorm(gamma, beta, g.GetProperty("groups").GetInt32());
        y.Mul(new Tensor(ConvGoldenTests.Floats(g, "seed"), y.Shape)).Sum().Backward();
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "y"), y.Data, 1e-6, "output");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dx"), x.Grad!, 1e-5, "input gradient");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dgamma"), gamma.Grad!, 1e-5, "gamma gradient");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dbeta"), beta.Grad!, 1e-5, "beta gradient");
    }

    [Fact]
    public void Losses_match_PyTorch()
    {
        var g = Golden.GetProperty("losses");
        var (y, w) = (new Tensor(ConvGoldenTests.Floats(g, "y"), 3, 4), new Tensor(ConvGoldenTests.Floats(g, "w"), 3, 4));
        foreach (var (name, make) in new (string, Func<Tensor, Tensor>)[] { ("l1", x => x.L1Loss(y, w)), ("squared", x => x.SquaredLoss(y, w)), ("sum", x => Tensor.SumLosses((x.L1Loss(y, w), 0.5f), (x.SquaredLoss(y, w), 3f))) })
        {
            var x = new Tensor(ConvGoldenTests.Floats(g, "x"), 3, 4) { RequiresGrad = true };
            var loss = make(x);
            loss.Backward();
            Assert.Equal(g.GetProperty(name).GetSingle(), loss.Data[0], 5);
            ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "d" + name), x.Grad!, 1e-6, name);
        }
    }

    /// <summary>Two parts, a loss for each, and two more for their sum: one prediction with two losses, and results that a loss and a layer read.</summary>
    private static (Tensor Loss, Tensor[] Each, Tensor[] Inputs) TwoParts(Conv1x1Layer a, Conv1x1Layer b, params Tensor[] inputs)
    {
        var (first, second) = (a.Forward(inputs[0]), b.Forward(inputs[0]).Sigmoid());
        var sum = first.Add(second);
        Tensor[] each = [first.L1Loss(inputs[1], inputs[3]), second.BceWithLogits(inputs[2], inputs[3]), sum.SquaredLoss(inputs[1], inputs[3]), sum.L1Loss(inputs[2], inputs[3])];
        return (Tensor.SumLosses((each[0], 1f), (each[1], 0.5f), (each[2], 2f), (each[3], 0.25f)), each, inputs);
    }

    private static Tensor[] Examples(int n) => [Tensor.Zeros(n, C * H * W), Tensor.Zeros(n, 2 * H * W), Tensor.Zeros(n, 2 * H * W), Tensor.Zeros(n, 2 * H * W)];

    private static float[][] Batch(int n, int seed) => [Noise(n * C * H * W, seed), Noise(n * 2 * H * W, seed + 1), Noise(n * 2 * H * W, seed + 2), Noise(n * 2 * H * W, seed + 3).Select(v => 2f + v).ToArray()];

    [Theory]
    [InlineData(1)]
    [InlineData(2)] // recorded with two examples, which a sum of losses does not divide into
    public void Several_losses_train_together(int recordedWith)
    {
        const int n = 4;
        var (a, b) = (new Conv1x1Layer(C, 2, H, W, Rng()), new Conv1x1Layer(C, 2, H, W, Rng(8)));
        Tensor[] parameters = [.. a.Parameters(), .. b.Parameters()];
        var batch = Batch(n, 1);
        var (expected, each, _) = TwoParts(a, b, [.. batch.Select(v => new Tensor(v, n, v.Length / n))]);
        expected.Backward();

        var (loss, _, inputs) = TwoParts(a, b, Examples(recordedWith));
        using var backend = Backend();
        var results = new List<float[][]>();
        foreach (bool reuse in new[] { true, false })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, parameters, [], n, new(ReuseBuffers: reuse));
            Assert.Empty(trainer.LastLosses);
            var (value, gradients) = trainer.DebugGradients(batch);
            Assert.Equal(expected.Data[0], value, 4);
            for (int i = 0; i < each.Length; i++) Assert.Equal(each[i].Data[0], trainer.LastLosses[i], 4);
            for (int i = 0; i < parameters.Length; i++) ConvGoldenTests.Close(parameters[i].Grad!, gradients[i], 1e-4, $"parameter {i}");
            results.Add(gradients);
        }
        Assert.Equal(results[0], results[1]);
    }

    [Fact]
    public void A_loss_in_the_wrong_place_is_refused()
    {
        var a = new Conv1x1Layer(C, 2, H, W, Rng());
        var inputs = Examples(1);
        using var backend = Backend();
        DeviceGraphTrainer Make(Tensor loss) => new(backend, loss, inputs, a.Parameters(), [], 2, new());
        var y = a.Forward(inputs[0]);
        var loss = y.L1Loss(inputs[1], inputs[3]);
        Assert.Throws<NotSupportedException>(() => Make(loss.Relu()));
        Assert.Throws<NotSupportedException>(() => Make(Tensor.SumLosses((loss, 1f), (loss, 1f))));
        Assert.Throws<NotSupportedException>(() => Make(Tensor.SumLosses((Tensor.SumLosses((loss, 1f)), 1f))));
        Assert.Throws<NotSupportedException>(() => Make(y));
    }

    [Fact]
    public void Four_batches_of_two_are_a_batch_of_eight()
    {
        var results = new List<(float[] Weights, float Loss, float[] Each, int Steps)>();
        foreach (int count in new[] { 1, 4 })
        {
            var (a, b) = (new Conv1x1Layer(C, 2, H, W, Rng()), new Conv1x1Layer(C, 2, H, W, Rng(8)));
            var (loss, _, inputs) = TwoParts(a, b, Examples(1));
            using var backend = Backend();
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, [.. a.Parameters(), .. b.Parameters()], [], 8 / count, new(ClipNorm: 0.1f, AverageDecay: 0.9f));
            float last = 0;
            for (int s = 0; s < 3; s++)
            {
                var whole = Batch(8, 10 * s);
                last = trainer.Step([.. Enumerable.Range(0, count).Select(i => (IReadOnlyList<float[]>)[.. whole.Select(v => v[(i * v.Length / count)..((i + 1) * v.Length / count)])])], 1e-2f);
            }
            results.Add((trainer.Export().Weights, last, [.. trainer.LastLosses], trainer.StepCount));
        }
        Assert.Equal((3, 3), (results[0].Steps, results[1].Steps));
        Assert.Equal(results[0].Loss, results[1].Loss, 4);
        ConvGoldenTests.Close(results[0].Each, results[1].Each, 1e-4, "losses");
        ConvGoldenTests.Close(results[0].Weights, results[1].Weights, 1e-4, "weights");
    }

    [Fact]
    public void One_batch_in_a_list_is_an_ordinary_step_and_wrong_sizes_change_nothing()
    {
        var results = new List<float[]>();
        foreach (bool list in new[] { true, false })
        {
            var (a, b) = (new Conv1x1Layer(C, 2, H, W, Rng()), new Conv1x1Layer(C, 2, H, W, Rng(8)));
            var (loss, _, inputs) = TwoParts(a, b, Examples(1));
            using var backend = Backend();
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, [.. a.Parameters(), .. b.Parameters()], [], 2, new());
            float[][] batch = Batch(2, 1), wrong = Batch(3, 1);
            Assert.Throws<ArgumentException>(() => trainer.Step(Array.Empty<float[][]>(), 1e-2f));
            Assert.Throws<ArgumentException>(() => trainer.Step(new float[][][] { batch, wrong }, 1e-2f));
            Assert.Equal(0, trainer.StepCount);
            if (list) trainer.Step(new float[][][] { batch }, 1e-2f);
            else trainer.Step(batch, 1e-2f);
            results.Add(trainer.Export().Weights);
        }
        Assert.Equal(results[0], results[1]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ConvTranspose2D_matches_PyTorch(int index)
    {
        var g = Golden.GetProperty("up")[index];
        var s = g.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var shape = new ConvTranspose2DShape(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]);
        int n = g.GetProperty("n").GetInt32();
        var x = Leaf("x", n, shape.InC * shape.InH * shape.InW);
        var weight = Leaf("weight", shape.OutC * shape.KH * shape.KW, shape.InC);
        var bias = Leaf("bias", shape.OutC);
        var y = x.ConvTranspose2D(weight, bias, shape);
        y.Mul(new Tensor(ConvGoldenTests.Floats(g, "seed"), y.Shape)).Sum().Backward();
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "y"), y.Data, 1e-6, "output");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dx"), x.Grad!, 1e-6, "input gradient");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dweight"), weight.Grad!, 1e-6, "weight gradient");
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "dbias"), bias.Grad!, 1e-6, "bias gradient");

        Tensor Leaf(string name, params int[] sizes) => new(ConvGoldenTests.Floats(g, name), sizes) { RequiresGrad = true };
    }
}
