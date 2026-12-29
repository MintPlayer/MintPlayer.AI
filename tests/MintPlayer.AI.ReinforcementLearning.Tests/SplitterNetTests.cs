using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>A whole U-Net with all operations of M77: against PyTorch, on the device, and as ONNX with two inputs.</summary>
public class SplitterNetTests
{
    private static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "splitter_golden.json"))).RootElement;

    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    private static (SplitterNet Net, float[][] Batch, int N) FromPyTorch()
    {
        var net = new SplitterNet(new(), new Xoshiro256StarStar(1));
        foreach (var (name, tensor) in net.NamedParameters()) ConvGoldenTests.Floats(Golden.GetProperty("weights"), name).CopyTo(tensor.Data, 0);
        return (net, [.. Golden.GetProperty("inputs").EnumerateArray().Select(i => i.EnumerateArray().Select(v => v.GetSingle()).ToArray())], Golden.GetProperty("n").GetInt32());
    }

    private static Tensor[] Leaves(float[][] batch, int n) => [.. batch.Select(v => new Tensor(v, n, v.Length / n))];

    [Fact]
    public void Output_loss_and_gradients_match_PyTorch()
    {
        var (net, batch, n) = FromPyTorch();
        var inputs = Leaves(batch, n);
        ConvGoldenTests.Close(ConvGoldenTests.Floats(Golden, "output"), net.Together(net.Forward(inputs[0], inputs[1])).Data, 1e-5, "output");
        var loss = net.Loss(inputs);
        loss.Backward();
        Assert.Equal(Golden.GetProperty("loss").GetSingle(), loss.Data[0], 4);
        foreach (var (name, tensor) in net.NamedParameters()) ConvGoldenTests.Close(ConvGoldenTests.Floats(Golden.GetProperty("gradients"), name), tensor.Grad!, 1e-4, name);
    }

    [Fact]
    public void Gradients_on_the_device_match_PyTorch_and_giving_memory_out_again_changes_nothing()
    {
        var (net, batch, n) = FromPyTorch();
        var (loss, inputs) = net.Record();
        using var backend = Backend();
        var results = new List<(float[][] Gradients, long Bytes)>();
        foreach (bool reuse in new[] { true, false })
        {
            using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new(ReuseBuffers: reuse));
            var (value, gradients) = trainer.DebugGradients(batch);
            Assert.Equal(Golden.GetProperty("loss").GetSingle(), value, 4);
            foreach (var ((name, _), gradient) in net.NamedParameters().Zip(gradients)) ConvGoldenTests.Close(ConvGoldenTests.Floats(Golden.GetProperty("gradients"), name), gradient, 1e-4, name);
            results.Add((gradients, trainer.IntermediateBytes));
        }
        Assert.Equal(results[1].Gradients, results[0].Gradients);
        Assert.True(results[0].Bytes < results[1].Bytes * 0.7, $"{results[0].Bytes} of {results[1].Bytes} bytes");
    }

    [Fact]
    public void After_training_the_device_the_CPU_and_the_ONNX_file_give_the_same_parts()
    {
        var (net, batch, n) = FromPyTorch();
        var (loss, inputs) = net.Record();
        using var backend = Backend();
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new(WeightDecay: 0f));
        float first = trainer.Step(batch, 1e-2f), last = 0;
        for (int s = 0; s < 20; s++) last = trainer.Step([batch, batch], 1e-2f);
        Assert.True(last < 0.9f * first, $"The loss went from {first} to {last}.");
        Assert.Equal(net.Shape.Parts + 1, trainer.LastLosses.Count);
        trainer.CopyToNetwork(average: false);

        var expected = net.Together(net.Forward(new Tensor(batch[0], n, batch[0].Length / n), new Tensor(batch[1], n, batch[1].Length / n))).Data;
        var (output, use) = net.RecordUse();
        using var forward = trainer.CreateForward(output, use, n, average: false);
        ConvGoldenTests.Close(expected, forward.Run([batch[0], batch[1]]), 1e-5, "device");
        Assert.Throws<ArgumentException>(() => forward.Run(batch[0]));
        Assert.Throws<ArgumentException>(() => forward.Run([batch[1], batch[0]]));

        using var file = new MemoryStream();
        net.Onnx().Write(file, "splitter");
        var (h, w) = (net.Shape.Height, net.Shape.Width);
        ConvGoldenTests.Close(expected, OnnxRun.Run(file.ToArray(), ("picture", batch[0], [2, h, w]), ("mix", batch[1], [4, h, w])), 1e-5, "ONNX");

        var other = new SplitterNet(net.Shape, new Xoshiro256StarStar(2));
        file.Position = 0;
        other.Onnx().Read(file);
        foreach (var ((name, a), (_, b)) in net.NamedParameters().Zip(other.NamedParameters())) Assert.True(a.Data.AsSpan().SequenceEqual(b.Data), name);
    }

    [Fact]
    public void Inputs_that_do_not_fit_the_network_are_refused_by_name()
    {
        var a = new Conv1x1Layer(2, 2, 3, 4, new Xoshiro256StarStar(1));
        Tensor x = Tensor.Zeros(1, 24), y = Tensor.Zeros(1, 24);
        int[] shape = [2, 3, 4];
        (string, Tensor)[] named = [("w", a.Weight), ("b", a.Bias)];
        var masked = a.Forward(x).Mul(y);
        _ = new OnnxNetwork(masked, [("x", x, shape), ("y", y, shape)], named);
        Assert.Contains("'y'", Assert.Throws<ArgumentException>(() => new OnnxNetwork(a.Forward(x), [("x", x, shape), ("y", y, shape)], named)).Message);
        Assert.Contains("inputs alone", Assert.Throws<ArgumentException>(() => new OnnxNetwork(masked, [("x", x, shape)], named)).Message);
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(masked, [("x", x, shape), ("x", y, shape)], named));
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(masked, [("x", x, shape), ("w", y, shape)], named));
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(masked, [("x", x, [2, 3, 5]), ("y", y, shape)], named));

        using var backend = Backend();
        Tensor[] inputs = [x, y, Tensor.Zeros(1, 24)];
        using var trainer = new DeviceGraphTrainer(backend, masked.L1Loss(y, inputs[2]), inputs, a.Parameters(), [], 1, new());
        Assert.Contains("inputs alone", Assert.Throws<NotSupportedException>(() => trainer.CreateForward(a.Forward(x).Mul(y.Relu()), [x, y], 1, false)).Message);
        Assert.Throws<ArgumentException>(() => trainer.CreateForward(a.Forward(x), [x, y], 1, false));
    }

    [Fact]
    public void A_profile_tells_what_each_kernel_took()
    {
        var (net, batch, n) = FromPyTorch();
        var (loss, inputs) = net.Record();
        using var backend = new IlgpuBackend(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1", profile: true);
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), [], n, new());
        trainer.Step(batch, 1e-3f);
        var profile = backend.TakeProfile();
        Assert.Contains(profile, k => k is { Kernel: "AdamWUpdate", Launches: 1 });
        Assert.Contains(profile, k => k.Kernel.StartsWith("ConvForwardLayout") && k.Milliseconds >= 0);
        Assert.Empty(backend.TakeProfile()); // taken is taken
        using var plain = Backend();
        Assert.Throws<InvalidOperationException>(() => plain.TakeProfile());
    }
}
