using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>Whole networks with bands (M78): against PyTorch, on the device in 32 and 16 bits, and as ONNX.</summary>
public class BandNetTests
{
    private static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "bands_golden.json"))).RootElement;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    private static (MixerNet Net, float[][] Batch, int N) FromPyTorch()
    {
        var net = new MixerNet(MixerNetShape.Small, new Xoshiro256StarStar(1));
        var g = Golden.GetProperty("mixer");
        foreach (var (name, tensor) in net.NamedParameters()) ConvGoldenTests.Floats(g.GetProperty("weights"), name).CopyTo(tensor.Data, 0);
        return (net, [.. g.GetProperty("inputs").EnumerateArray().Select(i => i.EnumerateArray().Select(v => v.GetSingle()).ToArray())], g.GetProperty("n").GetInt32());
    }

    [Fact]
    public void The_mixer_matches_PyTorch()
    {
        var (net, batch, n) = FromPyTorch();
        var g = Golden.GetProperty("mixer");
        Tensor[] inputs = [.. batch.Select(v => new Tensor(v, n, v.Length / n))];
        var output = net.Forward(inputs[0]);
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "output"), output.Data, 1e-5, "output");
        var loss = output.L1Loss(inputs[1], inputs[2]);
        loss.Backward();
        Assert.Equal(g.GetProperty("loss").GetSingle(), loss.Data[0], 4);
        foreach (var (name, tensor) in net.NamedParameters()) ConvGoldenTests.Close(ConvGoldenTests.Floats(g.GetProperty("gradients"), name), tensor.Grad!, 1e-5, name);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_mixer_on_the_device_matches_PyTorch(bool half)
    {
        var (net, batch, n) = FromPyTorch();
        var g = Golden.GetProperty("mixer");
        var (loss, output, inputs) = net.Record();
        using var backend = Backend();
        var results = new List<float[][]>();
        foreach (bool reuse in new[] { true, false })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new(ReuseBuffers: reuse, HalfPrecision: half));
            var (value, gradients) = trainer.DebugGradients(batch);
            Assert.Equal(g.GetProperty("loss").GetSingle(), value, half ? 1e-2 : 1e-4);
            foreach (var ((name, _), gradient) in net.NamedParameters().Zip(gradients)) ConvGoldenTests.Close(ConvGoldenTests.Floats(g.GetProperty("gradients"), name), gradient, half ? 3e-2 : 1e-4, name);
            results.Add(gradients);
            using var forward = trainer.CreateForward(output, inputs[0], n, average: false);
            ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "output"), forward.Run(batch[0]), half ? 1e-2 : 1e-5, "output");
        }
        Assert.Equal(results[0], results[1]);
    }

    [Fact]
    public void The_mixer_learns_and_its_file_gives_the_same()
    {
        var (net, batch, n) = FromPyTorch();
        var (loss, _, inputs) = net.Record();
        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new(WeightDecay: 0f));
        float first = trainer.Step(batch, 1e-2f), last = 0;
        for (int s = 0; s < 30; s++) last = trainer.Step(batch, 1e-2f);
        Assert.True(last < 0.8f * first, $"The loss went from {first} to {last}.");
        trainer.CopyToNetwork(average: false);

        using var file = new MemoryStream();
        net.Onnx().Write(file, "mixer");
        var expected = net.Forward(new Tensor(batch[0], n, batch[0].Length / n)).Data;
        ConvGoldenTests.Close(expected, OnnxRun.Run(file.ToArray(), ("input", batch[0], [1, net.Shape.Moments, net.Shape.In.Sum()])), 1e-5, "ONNX");
        var other = new MixerNet(net.Shape, new Xoshiro256StarStar(2));
        file.Position = 0;
        other.Onnx().Read(file);
        foreach (var ((name, a), (_, b)) in net.NamedParameters().Zip(other.NamedParameters())) Assert.True(a.Data.AsSpan().SequenceEqual(b.Data), name);
    }
}
