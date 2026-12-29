using MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary><see cref="DeviceTrainingOptions.HalfPrecision"/>: the same training in half the memory, and what happens when a number does not fit.</summary>
public class HalfPrecisionTests
{
    private const int N = 2;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    private static float[] Noise(int length, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, length).Select(_ => rng.NextSingle() * 2 - 1)];
    }

    private static float[][] Batch(Tensor[] inputs, int seed) => [.. inputs.Select((input, i) => Noise(N * input.Length, 10 * seed + i).Select(v => i == inputs.Length - 1 ? 1.5f + v / 2 : v).ToArray())];

    [Fact]
    public void Gradients_and_output_are_close_to_those_of_32_bits_in_little_more_than_half_the_memory()
    {
        var net = new SplitterNet(new(Channels: 8, Height: 16, Width: 16), new Xoshiro256StarStar(3));
        var (loss, inputs) = net.Record();
        var (output, use) = net.RecordUse();
        var batch = Batch(inputs, 1);
        using var backend = Backend();
        using var full = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], N, new());
        using var half = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], N, new(HalfPrecision: true));
        Assert.Equal((1f, 65536f), (full.LossScale, half.LossScale));
        var (expected, got) = (full.DebugGradients(batch), half.DebugGradients(batch));
        Assert.Equal(expected.Loss, got.Loss, 1e-2);
        foreach (var ((name, _), i) in net.NamedParameters().Select((p, i) => (p, i))) ConvGoldenTests.Close(expected.Gradients[i], got.Gradients[i], 3e-2, name);
        Assert.True(half.IntermediateBytes < 0.75 * full.IntermediateBytes, $"{half.IntermediateBytes} of {full.IntermediateBytes} bytes");

        using var fullUse = full.CreateForward(output, use, N, average: false);
        using var halfUse = half.CreateForward(output, use, N, average: false);
        ConvGoldenTests.Close(fullUse.Run([batch[0], batch[1]]), halfUse.Run([batch[0], batch[1]]), 1e-2, "output");
    }

    /// <summary>With batch normalization, a sum of two paths, a bias per row and depthwise layers, which the U-Net has not.</summary>
    [Fact]
    public void The_note_network_learns_as_well()
    {
        var results = new List<float>();
        foreach (bool half in new[] { false, true })
        {
            var net = new NoteNet(new(Channels: 6, First: 4, Depth: 2, Frames: 16, Bins: 24, Wide1: 5, Wide2: 9), new Xoshiro256StarStar(5));
            var (loss, inputs) = NoteNetTraining.Record(net);
            var batch = Batch(inputs, 2);
            for (int i = 0; i < batch[1].Length; i++) batch[1][i] = batch[1][i] > 0 ? 1f : 0f;
            using var backend = Backend();
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), net.Buffers(), N, new(ClipNorm: 1f, HalfPrecision: half));
            float first = trainer.Step(batch, 3e-3f), last = first;
            for (int s = 0; s < 14; s++) last = trainer.Step(batch, 3e-3f);
            Assert.True(last < 0.95f * first, $"The loss went from {first} to {last}.");
            results.Add(last);
        }
        Assert.Equal(results[0], results[1], 0.03 * results[0]);
    }

    private static (DeviceGraphTrainer Trainer, Tensor[] Inputs) Small(IlgpuBackend backend, bool half = true)
    {
        var layer = new Conv1x1Layer(2, 2, 6, 8, new Xoshiro256StarStar(1));
        Tensor[] inputs = [Tensor.Zeros(1, 96), Tensor.Zeros(1, 96), Tensor.Zeros(1, 96)];
        return (new DeviceGraphTrainer(backend, layer.Forward(inputs[0]).Relu().SquaredLoss(inputs[1], inputs[2]), inputs, layer.Parameters(), [], N, new(HalfPrecision: half)), inputs);
    }

    [Fact]
    public void A_step_with_gradients_that_do_not_fit_is_skipped_and_the_scale_goes_down()
    {
        using var backend = Backend();
        var (trainer, inputs) = Small(backend);
        using var _ = trainer;
        float[][] good = Batch(inputs, 3), heavy = [good[0], good[1], [.. good[2].Select(w => 1e5f * w)]];
        var before = trainer.Export();
        trainer.Step(heavy, 1e-2f);
        var after = trainer.Export();
        Assert.Equal((0, 32768f), (trainer.StepCount, trainer.LossScale));
        Assert.Equal(before.Weights, after.Weights);
        Assert.Equal(before.FirstMoments, after.FirstMoments);
        Assert.True(float.IsFinite(trainer.Step([good, good], 1e-2f)));
        Assert.Equal(1, trainer.StepCount);
        Assert.NotEqual(before.Weights, trainer.Export().Weights);
    }

    [Fact]
    public void An_input_that_does_not_fit_is_reported_instead_of_skipping_forever()
    {
        using var backend = Backend();
        var (trainer, inputs) = Small(backend);
        using var _ = trainer;
        var batch = Batch(inputs, 4);
        batch[0][5] = 1e6f;
        var error = Assert.Throws<InvalidOperationException>(() =>
        {
            for (int s = 0; s < 40; s++) trainer.Step(batch, 1e-2f);
        });
        Assert.Contains("65,504", error.Message);
        Assert.Equal(0, trainer.StepCount);
    }

    [Fact]
    public void After_2000_good_steps_the_scale_doubles_and_a_stopped_run_continues_exactly()
    {
        using var backend = Backend();
        var (first, inputs) = Small(backend);
        var (second, _) = Small(backend);
        using var a = first;
        using var b = second;
        var batch = Batch(inputs, 5);
        a.Import(a.Export() with { LossScale = 1024f, GoodSteps = 1998 });
        a.Step(batch, 1e-3f);
        using var file = new MemoryStream();
        using (var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true)) a.Export().Write(writer);
        file.Position = 0;
        b.Import(NetworkTrainingState.Read(new BinaryReader(file)));
        Assert.Equal(1024f, b.LossScale);
        foreach (var trainer in new[] { a, b })
        {
            trainer.Step(batch, 1e-3f);
            Assert.Equal(2048f, trainer.LossScale);
            trainer.Step(batch, 1e-3f);
        }
        Assert.Equal(a.Export().Weights, b.Export().Weights);
    }

    [Fact]
    public void A_state_of_32_bits_can_be_continued_in_16_and_keeps_its_file()
    {
        using var backend = Backend();
        var (full, inputs) = Small(backend, half: false);
        var (half, _) = Small(backend);
        using var a = full;
        using var b = half;
        a.Step(Batch(inputs, 6), 1e-3f);
        using var file = new MemoryStream();
        using (var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true)) a.Export().Write(writer);
        file.Position = 0;
        Assert.Equal(1, CheckpointFormat.ReadHeader(new BinaryReader(file), "network-training", 2)); // older versions of the library can read it
        file.Position = 0;
        b.Import(NetworkTrainingState.Read(new BinaryReader(file)));
        Assert.Equal((1, 65536f), (b.StepCount, b.LossScale));
    }
}
