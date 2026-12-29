using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Onnx;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// Networks to and from ONNX. <c>note_net_ours.onnx</c> is what this library wrote, and what ONNX's own checker and
/// evaluator approved (tools/onnx_goldens.py check); the others were exported by PyTorch (tools/onnx_goldens.py make).
/// </summary>
public class OnnxNetworkTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name);

    /// <summary>The small network with the weights after its training steps, or fresh ones.</summary>
    private static (NoteNet Net, JsonElement Golden) Net(bool trained)
    {
        var (net, _, golden) = ConvGoldenTests.SmallNet();
        if (trained)
            foreach (var (name, tensor) in net.NamedParameters().Concat(net.NamedBuffers())) ConvGoldenTests.Floats(golden.GetProperty("end"), name).CopyTo(tensor.Data, 0);
        return (net, golden);
    }

    private static float[] Answer(NoteNet net, JsonElement golden)
    {
        net.Training = false;
        return net.Forward(new Tensor(ConvGoldenTests.Floats(golden, "evalX"), golden.GetProperty("n").GetInt32(), net.Shape.InputSize)).Data;
    }

    [Fact]
    public void Writes_the_file_that_the_ONNX_checker_approved()
    {
        var (net, _) = Net(trained: true);
        using var file = new MemoryStream();
        NoteNetTraining.Onnx(net).Write(file, "notes", new Dictionary<string, string> { ["step"] = "3" });
        // To renew it: MINTPLAYER_WRITE_ONNX=<file>, then the check in Python.
        if (Environment.GetEnvironmentVariable("MINTPLAYER_WRITE_ONNX") is { } path) File.WriteAllBytes(path, file.ToArray());
        else Assert.Equal(File.ReadAllBytes(Fixture("note_net_ours.onnx")), file.ToArray());
    }

    [Fact]
    public void The_engine_of_the_browser_gives_the_same_output()
    {
        var (net, golden) = Net(trained: true);
        using var file = new MemoryStream();
        NoteNetTraining.Onnx(net).Write(file, "notes");
        var output = OnnxRun.Run(file.ToArray(), ("input", ConvGoldenTests.Floats(golden, "evalX"), [NoteNetShape.Harmonics, net.Shape.Frames, net.Shape.Bins]));
        ConvGoldenTests.Close(Answer(net, golden), output, 1e-5, "output");
    }

    [Fact]
    public void Reads_its_own_file_to_the_last_bit()
    {
        var (trained, golden) = Net(trained: true);
        var (net, _) = Net(trained: false);
        using var file = File.OpenRead(Fixture("note_net_ours.onnx"));
        var metadata = NoteNetTraining.Onnx(net).Read(file);
        Assert.Equal("3", metadata["step"]);
        foreach (var ((name, expected), (_, got)) in trained.NamedParameters().Concat(trained.NamedBuffers()).Zip(net.NamedParameters().Concat(net.NamedBuffers())))
            Assert.True(expected.Data.AsSpan().SequenceEqual(got.Data), name);
        ConvGoldenTests.Close(ConvGoldenTests.Floats(golden, "evalY"), Answer(net, golden), 1e-5, "output");
    }

    [Fact]
    public void Reads_a_network_that_PyTorch_exported()
    {
        // Three of its normalizations have equal numbers, which PyTorch keeps once and passes on by an Identity.
        var (net, golden) = Net(trained: false);
        using var file = File.OpenRead(Fixture("note_net_pytorch.onnx"));
        NoteNetTraining.Onnx(net).Read(file);
        var expected = JsonDocument.Parse(File.ReadAllText(Fixture("note_net_pytorch.json"))).RootElement.EnumerateArray().Select(v => v.GetSingle()).ToArray();
        ConvGoldenTests.Close(expected, Answer(net, golden), 1e-5, "output");
    }

    [Fact]
    public void Refuses_what_cannot_be_trained_or_does_not_fit_and_changes_nothing()
    {
        var (net, _) = Net(trained: true);
        var before = net.Parameters().Select(p => p.Data.ToArray()).ToArray();
        using (var fused = File.OpenRead(Fixture("note_net_pytorch_fused.onnx")))
            Assert.Contains("layers put together", Assert.Throws<InvalidDataException>(() => NoteNetTraining.Onnx(net).Read(fused)).Message);

        var other = new NoteNet(net.Shape with { Channels = net.Shape.Channels + 1 }, new Core.Random.Xoshiro256StarStar(1));
        using var file = new MemoryStream();
        NoteNetTraining.Onnx(other).Write(file, "other");
        file.Position = 0;
        Assert.Contains("this network has", Assert.Throws<InvalidDataException>(() => NoteNetTraining.Onnx(net).Read(file)).Message);
        Assert.Throws<InvalidDataException>(() => NoteNetTraining.Onnx(net).Read(new MemoryStream(file.ToArray()[..5000])));
        foreach (var (e, a) in before.Zip(net.Parameters())) Assert.Equal(e, a.Data);
    }

    [Fact]
    public void Refuses_a_recording_in_training_and_operations_without_ONNX()
    {
        var (net, _) = Net(trained: false);
        var input = Tensor.Zeros(1, net.Shape.InputSize);
        int[] shape = [NoteNetShape.Harmonics, net.Shape.Frames, net.Shape.Bins];
        var named = net.NamedParameters().Concat(net.NamedBuffers()).ToArray();
        net.Training = true;
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(net.Forward(input), input, shape, named));
        net.Training = false;
        Assert.Throws<NotSupportedException>(() => new OnnxNetwork(net.Forward(input).Square(), input, shape, named));
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(net.Forward(input), input, shape, named.Skip(1)));
        Assert.Throws<ArgumentException>(() => new OnnxNetwork(net.Forward(input), input, [1, 2, 3], named));
    }
}
