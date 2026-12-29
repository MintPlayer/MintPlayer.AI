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
    /// autograd, the same to the last bit when memory is not given out again, and the ONNX file has to give the same output.
    /// </summary>
    private static void OnDeviceAndInOnnx(Func<Tensor, Tensor> network, int[] outputShape, params (string Name, Tensor Tensor)[] weights)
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
            for (int i = 0; i < parameters.Length; i++) ConvGoldenTests.Close(parameters[i].Grad!, gradients[i], 1e-4, weights[i].Name);
            results.Add(gradients);
            using var forward = trainer.CreateForward(output, recorded[0], n, average: false);
            ConvGoldenTests.Close(expected.Data, forward.Run(batch[0]), 1e-5, "output on the device");
        }
        Assert.Equal(results[0], results[1]);

        using var file = new MemoryStream();
        var onnx = new OnnxNetwork(output, recorded[0], [C, H, W], weights);
        onnx.Write(file, "test");
        ConvGoldenTests.Close(expected.Data, OnnxRun.Run(file.ToArray(), ("input", batch[0], [C, H, W])), 1e-5, "output of the ONNX file");
        var before = parameters.Select(p => p.Data.ToArray()).ToArray();
        foreach (var p in parameters) Array.Clear(p.Data);
        file.Position = 0;
        onnx.Read(file);
        for (int i = 0; i < parameters.Length; i++) Assert.Equal(before[i], parameters[i].Data);
    }

    private static (string, Tensor)[] Named(params IModule[] layers) => layers.SelectMany((l, i) => l.Parameters().Select((p, k) => ($"layer{i}.{k}", p))).ToArray();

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
