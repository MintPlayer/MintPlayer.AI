using MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// The trainer that compiles a recorded network for the device, against the autograd on the CPU. It runs on ILGPU's CPU
/// accelerator, so on every machine; set MINTPLAYER_TEST_GPU=1 to run the same on the graphics card, whose larger work
/// groups the CPU accelerator does not have.
/// </summary>
public class DeviceGraphTrainerTests
{
    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    private static float[] Noise(int length, int seed, float scale = 1f)
    {
        var random = new System.Random(seed);
        return Enumerable.Range(0, length).Select(_ => (random.NextSingle() * 2f - 1f) * scale).ToArray();
    }

    /// <summary>A batch for the network: input, targets of 0, 0.5 and 1, and weights.</summary>
    private static float[][] Batch(NoteNet net, int n, int seed)
    {
        var random = new System.Random(seed);
        return [Noise(n * net.Shape.InputSize, seed + 1000, 1.5f),
            Enumerable.Range(0, n * net.Shape.OutputSize).Select(_ => random.Next(3) / 2f).ToArray(),
            Enumerable.Range(0, n * net.Shape.OutputSize).Select(_ => 1f + random.NextSingle() * 9f).ToArray()];
    }

    /// <summary>Records with a batch of one and trains with another, and puts back the statistics that the recording moved.</summary>
    private static DeviceGraphTrainer Trainer(IlgpuBackend backend, NoteNet net, int batch, DeviceTrainingOptions options)
    {
        var (loss, inputs) = NoteNetTraining.Record(net);
        return new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), net.Buffers(), batch, options);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Gradients_of_the_whole_network_match_the_autograd(bool reuse)
    {
        var (net, _, _) = ConvGoldenTests.SmallNet();
        const int n = 3;
        var batch = Batch(net, n, 1);
        using var backend = Backend();
        using var trainer = Trainer(backend, net, n, new(ReuseBuffers: reuse));
        var (loss, gradients) = trainer.DebugGradients(batch);

        var output = net.Forward(new Tensor(batch[0], n, net.Shape.InputSize));
        var expected = output.BceWithLogits(new Tensor(batch[1], n, net.Shape.OutputSize), new Tensor(batch[2], n, net.Shape.OutputSize));
        expected.Backward();

        Assert.Equal(expected.Data[0], loss, 4);
        foreach (var ((name, tensor), gradient) in net.NamedParameters().Zip(gradients))
            if (ConvGoldenTests.IsCancelled(name)) Assert.All(gradient, v => Assert.True(Math.Abs(v) < 1e-5, $"{name}: {v} instead of 0"));
            else ConvGoldenTests.Close(tensor.Grad!, gradient, 1e-4, name);
        // The statistics moved in the same way.
        var moved = net.Buffers().Select(b => b.Data.ToArray()).ToArray();
        trainer.CopyToNetwork(average: false);
        foreach (var (e, a) in moved.Zip(net.Buffers())) ConvGoldenTests.Close(e, a.Data, 1e-5, "running statistics");
    }

    [Fact]
    public void Giving_memory_out_again_changes_nothing_and_saves_much()
    {
        var results = new List<(float[] Weights, long Bytes)>();
        foreach (bool reuse in new[] { true, false })
        {
            var (net, _, _) = ConvGoldenTests.SmallNet();
            using var backend = Backend();
            using var trainer = Trainer(backend, net, 2, new(ClipNorm: 0.5f, AverageDecay: 0.9f, ReuseBuffers: reuse));
            for (int s = 0; s < 3; s++) trainer.Step(Batch(net, 2, s), 2e-3f);
            results.Add((trainer.Export().Weights, trainer.IntermediateBytes));
        }
        Assert.Equal(results[1].Weights, results[0].Weights); // to the last bit: no two results share a place
        Assert.True(results[0].Bytes < results[1].Bytes / 2, $"{results[0].Bytes} of {results[1].Bytes} bytes");
    }

    [Fact]
    public void Three_training_steps_match_PyTorch()
    {
        var (net, n, g) = ConvGoldenTests.SmallNet();
        using var backend = Backend();
        using var trainer = Trainer(backend, net, n, new(ClipNorm: 0.5f, AverageDecay: 0.9f));
        foreach (var step in g.GetProperty("steps").EnumerateArray())
        {
            float loss = trainer.Step(new[] { "x", "y", "w" }.Select(k => ConvGoldenTests.Floats(step, k)).ToArray(), step.GetProperty("lr").GetSingle());
            Assert.Equal(step.GetProperty("loss").GetSingle(), loss, 3);
        }
        foreach (bool average in new[] { false, true })
        {
            trainer.CopyToNetwork(average);
            foreach (var (name, tensor) in net.NamedParameters())
                if (!ConvGoldenTests.IsCancelled(name)) ConvGoldenTests.Close(ConvGoldenTests.Floats(g.GetProperty(average ? "average" : "end"), name), tensor.Data, 2e-3, name);
        }
    }

    [Fact]
    public void Training_continues_from_a_checkpoint_as_if_it_never_stopped()
    {
        var options = new DeviceTrainingOptions(ClipNorm: 0.5f, AverageDecay: 0.9f);
        var (net, _, _) = ConvGoldenTests.SmallNet();
        using var backend = Backend();
        byte[] saved;
        NetworkTrainingState whole;
        using (var trainer = Trainer(backend, net, 2, options))
        {
            for (int s = 0; s < 2; s++) trainer.Step(Batch(net, 2, s), 2e-3f);
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream)) trainer.Export().Write(writer);
            saved = stream.ToArray();
            for (int s = 2; s < 4; s++) trainer.Step(Batch(net, 2, s), 2e-3f);
            whole = trainer.Export();
        }

        var (other, _, _) = ConvGoldenTests.SmallNet();
        using var continued = Trainer(backend, other, 2, options);
        continued.Import(NetworkTrainingState.Read(new BinaryReader(new MemoryStream(saved))));
        for (int s = 2; s < 4; s++) continued.Step(Batch(net, 2, s), 2e-3f);
        var end = continued.Export();
        Assert.Equal((whole.Step, whole.AverageUpdates), (end.Step, end.AverageUpdates));
        Assert.Equal(whole.Weights, end.Weights);
        Assert.Equal(whole.FirstMoments, end.FirstMoments);
        Assert.Equal(whole.SecondMoments, end.SecondMoments);
        Assert.Equal(whole.Average, end.Average);
        Assert.Throws<InvalidDataException>(() => continued.Import(end with { Signature = "another network" }));
    }

    [Fact]
    public void The_network_in_use_matches_the_autograd()
    {
        var (net, _, _) = ConvGoldenTests.SmallNet();
        using var backend = Backend();
        using var trainer = Trainer(backend, net, 2, new(AverageDecay: 0.9f));
        for (int s = 0; s < 2; s++) trainer.Step(Batch(net, 2, s), 2e-3f);
        var (output, input) = NoteNetTraining.RecordUse(net);
        using var forward = trainer.CreateForward(output, input, batch: 3, average: true);
        var x = Noise(3 * net.Shape.InputSize, 9);
        var got = forward.Run(x);

        trainer.CopyToNetwork(average: true);
        net.Training = false;
        ConvGoldenTests.Close(net.Forward(new Tensor(x, 3, net.Shape.InputSize)).Data, got, 1e-5, "output");
    }

    /// <summary>Convolutions with settings that the note network does not have.</summary>
    [Theory]
    [InlineData(3, 2, 2, 3, 1, 0, 1, 1)]
    [InlineData(4, 3, 3, 1, 2, 1, 1, 2)]
    [InlineData(5, 5, 2, 2, 0, 2, 1, 1)]
    public void Other_strides_and_paddings_match_the_autograd(int kH, int kW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
    {
        var rng = new Core.Random.Xoshiro256StarStar(3);
        var first = new Conv2DLayer(new(2, 13, 11, 5, kH, kW, strideH, strideW, padH, padW, dilationH, dilationW), rng);
        int h = first.Shape.OutH, w = first.Shape.OutW;
        var second = new Conv2DLayer(new(5, h, w, 3, 3, 2, strideH, strideW, 1, 1, dilationH, dilationW), rng);
        var third = new DepthwiseConv2DLayer(new(3, second.Shape.OutH, second.Shape.OutW, 3, 2, 2, 2, 2, 1, 1), rng);
        int size = 3 * third.Shape.OutH * third.Shape.OutW;
        Tensor Loss(Tensor x, Tensor y, Tensor weight) => third.Forward(second.Forward(first.Forward(x))).BceWithLogits(y, weight);
        Tensor[] parameters = [.. first.Parameters(), .. second.Parameters(), .. third.Parameters()];

        Tensor[] recorded = [Tensor.Zeros(1, 2 * 13 * 11), Tensor.Zeros(1, size), Tensor.Zeros(1, size)];
        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, Loss(recorded[0], recorded[1], recorded[2]), recorded, parameters, [], batch: 2, new());
        float[][] batch = [Noise(2 * 2 * 13 * 11, 1), Noise(2 * size, 2), Noise(2 * size, 3)];
        var (_, gradients) = trainer.DebugGradients(batch);
        Loss(new Tensor(batch[0], 2, 2 * 13 * 11), new Tensor(batch[1], 2, size), new Tensor(batch[2], 2, size)).Backward();
        for (int p = 0; p < parameters.Length; p++) ConvGoldenTests.Close(parameters[p].Grad!, gradients[p], 1e-4, $"parameter {p}");
    }

    [Fact]
    public void What_it_cannot_run_is_refused_beforehand()
    {
        using var backend = Backend();
        var weight = new Tensor(new float[4], 2, 2) { RequiresGrad = true };
        var bias = new Tensor(new float[2], 2) { RequiresGrad = true };
        Tensor[] inputs = [Tensor.Zeros(1, 2), Tensor.Zeros(1, 2), Tensor.Zeros(1, 2)];
        DeviceGraphTrainer Make(Tensor output, Tensor[] parameters) => new(backend, output.BceWithLogits(inputs[1], inputs[2]), inputs, parameters, [], 1, new());

        var plain = inputs[0].Conv1x1(weight, bias, 2, 2);
        Assert.Contains("does not describe itself", Assert.Throws<NotSupportedException>(() => Make(plain.Square(), [weight, bias])).Message);
        Assert.Contains("missing from the list", Assert.Throws<ArgumentException>(() => Make(plain, [weight])).Message);
        Assert.Contains("two places", Assert.Throws<NotSupportedException>(() => Make(plain.Conv1x1(weight, bias, 2, 2), [weight, bias])).Message);
        using var fine = Make(plain, [weight, bias]);
        Assert.Throws<ArgumentException>(() => fine.Step([new float[2]], 1e-3f));
        Assert.Throws<ArgumentException>(() => fine.Step([new float[2], new float[2], new float[3]], 1e-3f));
        Assert.Throws<InvalidOperationException>(() => fine.CopyToNetwork(average: true));
    }
}
