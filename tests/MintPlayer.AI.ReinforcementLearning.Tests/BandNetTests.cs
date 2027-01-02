using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>Whole networks with bands (M78): against PyTorch, on the device in 32 and 16 bits, and as ONNX. Two of them have attention, with heads of different sizes.</summary>
public class BandNetTests
{
    internal static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "bands_golden.json"))).RootElement;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    private static BandNet Make(string name, ulong seed) => name switch
    {
        "mixer" => new MixerNet(MixerNetShape.Small, new Xoshiro256StarStar(seed)),
        "attention4" => new AttentionNet(AttentionNetShape.Small(heads: 2, headSize: 4), new Xoshiro256StarStar(seed)),
        _ => new AttentionNet(AttentionNetShape.Small(heads: 3, headSize: 6), new Xoshiro256StarStar(seed)),
    };

    internal static (BandNet Net, JsonElement Golden, float[][] Batch, int N) FromPyTorch(string name)
    {
        var net = Make(name, 1);
        var g = Golden.GetProperty(name);
        foreach (var (weight, tensor) in net.NamedParameters())
        {
            float[] numbers = ConvGoldenTests.Floats(g.GetProperty("weights"), weight);
            Assert.Equal(tensor.Length, numbers.Length);
            numbers.CopyTo(tensor.Data, 0);
        }
        return (net, g, [.. g.GetProperty("inputs").EnumerateArray().Select(i => i.EnumerateArray().Select(v => v.GetSingle()).ToArray())], g.GetProperty("n").GetInt32());
    }

    internal static void GradientsMatch(BandNet net, JsonElement g, float[][] gradients, double tolerance)
    {
        foreach (var ((name, _), gradient) in net.NamedParameters().Zip(gradients)) ConvGoldenTests.Close(ConvGoldenTests.Floats(g.GetProperty("gradients"), name), gradient, tolerance, name);
    }

    [Theory]
    [InlineData("mixer")]
    [InlineData("attention4")]
    [InlineData("attention6")]
    public void A_network_matches_PyTorch(string name)
    {
        var (net, g, batch, n) = FromPyTorch(name);
        Tensor[] inputs = [.. batch.Select(v => new Tensor(v, n, v.Length / n))];
        var output = net.Forward(inputs[0]);
        ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "output"), output.Data, 1e-5, "output");
        var loss = output.L1Loss(inputs[1], inputs[2]);
        loss.Backward();
        Assert.Equal(g.GetProperty("loss").GetSingle(), loss.Data[0], 4);
        GradientsMatch(net, g, [.. net.Parameters().Select(p => p.Grad!)], 1e-5);
    }

    [Theory]
    [InlineData("mixer", false)]
    [InlineData("mixer", true)]
    [InlineData("attention4", false)]
    [InlineData("attention4", true)]
    [InlineData("attention6", false)]
    [InlineData("attention6", true)]
    public void On_the_device_it_matches_PyTorch_however_it_uses_memory(string name, bool half)
    {
        var (net, g, batch, n) = FromPyTorch(name);
        var (loss, output, inputs) = net.Record();
        using var backend = Backend();
        var all = new DeviceTrainingOptions(HalfPrecision: half);
        var results = new List<(float[][] Gradients, float[] Output)>();
        // Tables of all rows at once, of two rows and then one, of one row; and everything kept instead of made again.
        foreach (var options in new[] { all, all with { ReuseBuffers = false }, all with { LargestTable = 72 }, all with { LargestTable = 36 }, all with { LargestTable = 1 }, all with { KeepEverything = true } })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, options);
            var (value, gradients) = trainer.DebugGradients(batch);
            Assert.Equal(g.GetProperty("loss").GetSingle(), value, half ? 1e-2 : 1e-4);
            GradientsMatch(net, g, gradients, half ? 3e-2 : 1e-4);
            using var forward = trainer.CreateForward(output, inputs[0], n, average: false);
            results.Add((gradients, forward.Run(batch[0])));
            ConvGoldenTests.Close(ConvGoldenTests.Floats(g, "output"), results[^1].Output, half ? 1e-2 : 1e-5, "output");
        }
        foreach (var (gradients, same) in results.Skip(1))
        {
            Assert.Equal(results[0].Gradients, gradients);
            Assert.Equal(results[0].Output, same);
        }
    }

    [Fact]
    public void Making_results_again_saves_memory()
    {
        var net = Make("attention4", 1);
        var (loss, _, inputs) = net.Record();
        using var backend = new IlgpuBackend(preferCpu: true);
        long Needs(bool keep) => DeviceGraphTrainer.Measure(backend, loss, inputs, net.Parameters(), [], 64, new(HalfPrecision: true) { KeepEverything = keep }).Intermediate;
        Assert.True(Needs(false) < 0.9 * Needs(true), $"{Needs(false)} bytes, and {Needs(true)} when everything is kept");
    }

    [Theory]
    [InlineData("mixer")]
    [InlineData("attention4")]
    [InlineData("attention6")]
    public void It_learns_and_its_file_gives_the_same(string name)
    {
        var (net, _, batch, n) = FromPyTorch(name);
        var (loss, _, inputs) = net.Record();
        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new(WeightDecay: 0f));
        float first = trainer.Step(batch, 1e-2f), last = 0;
        for (int s = 0; s < 30; s++) last = trainer.Step(batch, 1e-2f);
        Assert.True(last < 0.8f * first, $"The loss went from {first} to {last}.");
        trainer.CopyToNetwork(average: false);

        var expected = net.Forward(new Tensor(batch[0], n, batch[0].Length / n)).Data;
        foreach (long largest in new long[] { 1 << 27, 600, 1 }) // all rows at once, some at a time, one at a time
        {
            using var file = new MemoryStream();
            net.Onnx(largest).Write(file, name);
            ConvGoldenTests.Close(expected, OnnxRun.Run(file.ToArray(), ("input", batch[0], net.InputShape)), 1e-5, $"ONNX, {largest}");
            var other = Make(name, 2);
            file.Position = 0;
            other.Onnx().Read(file);
            foreach (var ((weight, a), (_, b)) in net.NamedParameters().Zip(other.NamedParameters())) Assert.True(a.Data.AsSpan().SequenceEqual(b.Data), weight);
        }
    }
}
