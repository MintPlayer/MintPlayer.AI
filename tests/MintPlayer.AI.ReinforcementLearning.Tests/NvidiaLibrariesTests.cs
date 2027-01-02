using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// cuBLAS and cuDNN beside our own kernels. Those that calculate need an NVIDIA card and the libraries, which are not in this
/// repository: set MINTPLAYER_NVIDIA_LIBRARIES to their folder.
/// </summary>
public class NvidiaLibrariesTests
{
    private static readonly string? Folder = Environment.GetEnvironmentVariable("MINTPLAYER_NVIDIA_LIBRARIES");

    private sealed class LibrariesTheoryAttribute : TheoryAttribute
    {
        public LibrariesTheoryAttribute() => Skip = string.IsNullOrEmpty(Folder) ? "MINTPLAYER_NVIDIA_LIBRARIES is not set." : null!;
    }

    private static float[] Noise(int length, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, length).Select(_ => rng.NextSingle() * 2 - 1)];
    }

    [Fact]
    public void Without_an_NVIDIA_card_they_are_refused()
    {
        var layer = new Conv1x1Layer(2, 2, 3, 4, new Xoshiro256StarStar(1));
        Tensor[] inputs = [Tensor.Zeros(1, 24), Tensor.Zeros(1, 24), Tensor.Zeros(1, 24)];
        using var backend = new IlgpuBackend(preferCpu: true);
        var loss = layer.Forward(inputs[0]).L1Loss(inputs[1], inputs[2]);
        Assert.Throws<NotSupportedException>(() => new DeviceGraphTrainer(backend, loss, inputs, layer.Parameters(), [], 1, new(Libraries: new("nowhere"))));
    }

    [LibrariesTheory]
    [InlineData(true, false, 1e-4)]
    [InlineData(false, false, 1e-2)]
    [InlineData(false, true, 3e-2)]
    public void The_whole_U_Net_has_the_same_gradients(bool full, bool half, double tolerance)
    {
        var net = new SplitterNet(new(), new Xoshiro256StarStar(3));
        var (loss, inputs) = net.Record();
        var (output, use) = net.RecordUse();
        Compare(loss, inputs, net.Parameters(), full, half, tolerance, output, use);
    }

    /// <summary>What the U-Net has not: a stride in one direction, padding that differs, and gaps.</summary>
    [LibrariesTheory]
    [InlineData(true, false, 1e-4)]
    [InlineData(false, false, 1e-2)]
    [InlineData(false, true, 3e-2)]
    public void Convolutions_of_all_kinds_have_the_same_gradients(bool full, bool half, double tolerance)
    {
        var rng = new Xoshiro256StarStar(4);
        var (a, b, c) = (new Conv2DLayer(new(2, 8, 24, 6, 3, 9, 1, 3, 1, 3), rng), new Conv2DLayer(new(6, 8, 8, 5, 3, 3, 1, 1, 2, 2, 2, 2), rng), new ConvTranspose2DLayer(new(5, 8, 8, 3, 4, 4, 2, 2, 1, 1), rng));
        Tensor[] inputs = [Tensor.Zeros(1, 2 * 8 * 24), Tensor.Zeros(1, 3 * 16 * 16), Tensor.Zeros(1, 3 * 16 * 16)];
        var output = c.Forward(b.Forward(a.Forward(inputs[0]).Relu()).Tanh());
        Compare(output.SquaredLoss(inputs[1], inputs[2]), inputs, [.. a.Parameters(), .. b.Parameters(), .. c.Parameters()], full, half, tolerance, output, [inputs[0]]);
    }

    /// <summary>Networks with bands against PyTorch, within the limits that were written down before (docs/prd/BANDS_ATTENTION_GROWTH_PRD.md §7).</summary>
    [LibrariesTheory]
    [InlineData("mixer", true, false, 1e-5, 1e-4)]
    [InlineData("mixer", false, false, 1e-3, 1e-2)]
    [InlineData("mixer", false, true, 1e-2, 3e-2)]
    [InlineData("attention4", true, false, 1e-5, 1e-4)]
    [InlineData("attention4", false, false, 1e-3, 1e-2)]
    [InlineData("attention4", true, true, 1e-2, 3e-2)]
    [InlineData("attention4", false, true, 1e-2, 3e-2)]
    [InlineData("attention6", true, false, 1e-5, 1e-4)]
    [InlineData("attention6", false, false, 1e-3, 1e-2)]
    [InlineData("attention6", false, true, 1e-2, 3e-2)]
    public void Networks_with_bands_match_PyTorch(string name, bool full, bool half, double tolerance, double gradientTolerance)
    {
        var (net, g, batch, n) = BandNetTests.FromPyTorch(name);
        var (loss, output, inputs) = net.Record();
        using var backend = new IlgpuBackend();
        var all = new DeviceTrainingOptions(Libraries: new(Folder!, full), HalfPrecision: half);
        var results = new List<float[][]>();
        foreach (var options in new[] { all, all with { KeepEverything = true }, all with { LargestTable = 72 }, all with { LargestTable = 1 } })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, options);
            // With 16 bits the libraries add up the gradient of a weight in 16 bits too, and at first the loss is made so large that it may not fit. Then
            // a step is skipped and the loss made smaller. A learning rate of 0 finds that scale and changes no weight.
            for (int s = 0; half && trainer.StepCount == 0 && s < 20; s++) trainer.Step(batch, 0f);
            results.Add(trainer.DebugGradients(batch).Gradients);
            BandNetTests.GradientsMatch(net, g, results[^1], gradientTolerance);
            using var forward = trainer.CreateForward(output, inputs[0], n, average: false);
            ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "output"), forward.Run(batch[0]), tolerance, "output");
        }
        Assert.Equal(results[0], results[1]); // made again is the same to the last bit
    }

    private static void Compare(Tensor loss, Tensor[] inputs, IEnumerable<Tensor> parameters, bool full, bool half, double tolerance, Tensor output, Tensor[] use)
    {
        const int n = 3;
        Tensor[] weights = [.. parameters];
        using var backend = new IlgpuBackend();
        float[][] batch = [.. inputs.Select((input, i) => Noise(n * input.Length, i))];
        using var ours = new DeviceGraphTrainer(backend, loss, inputs, weights, [], n, new());
        using var theirs = new DeviceGraphTrainer(backend, loss, inputs, weights, [], n, new(Libraries: new(Folder!, full), HalfPrecision: half));
        var (expected, got) = (ours.DebugGradients(batch), theirs.DebugGradients(batch));
        Assert.Equal(expected.Loss, got.Loss, tolerance * 10);
        for (int i = 0; i < weights.Length; i++) ConvGoldenTests.Close(expected.Gradients[i], got.Gradients[i], tolerance, $"parameter {i}");
        using var ourUse = ours.CreateForward(output, use, n, average: false);
        using var theirUse = theirs.CreateForward(output, use, n, average: false);
        ConvGoldenTests.Close(ourUse.Run([.. batch.Take(use.Length)]), theirUse.Run([.. batch.Take(use.Length)]), tolerance, "output");
    }
}
