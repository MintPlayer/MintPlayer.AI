using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>
/// The convolution layers and the note network against PyTorch, from numbers in a file
/// (<c>tools/generate_conv_goldens.py</c>): outputs, gradients, running statistics, and three whole training steps.
/// </summary>
public class ConvGoldenTests
{
    internal static readonly JsonElement Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "conv_golden.json"))).RootElement;

    internal static float[] Floats(JsonElement parent, string name) => parent.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();

    /// <summary>The distance between two arrays as a part of their size, so that a small gradient has to be right too.</summary>
    internal static void Close(float[] expected, float[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, size = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            difference += Math.Pow((double)expected[i] - actual[i], 2);
            size += Math.Pow(expected[i], 2);
        }
        Assert.True(Math.Sqrt(difference) <= tolerance * Math.Sqrt(size) + 1e-9, $"{what}: off by {Math.Sqrt(difference):E2} of {Math.Sqrt(size):E2}");
    }

    private static Tensor Leaf(float[] data, params int[] shape) => new(data, shape) { RequiresGrad = true };

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    public void Convolutions_match_PyTorch(int index)
    {
        var g = Golden.GetProperty("convs")[index];
        int n = g.GetProperty("n").GetInt32();
        var s = g.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var shape = new Conv2DShape(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
        bool depthwise = g.GetProperty("depthwise").GetBoolean();
        var x = Floats(g, "x");
        var ways = depthwise
            ? new Func<Tensor, Tensor, Tensor, Tensor>[] { (i, w, b) => i.DepthwiseConv2D(w, b, shape) }
            : shape.IsPointwise ? [(i, w, b) => i.Conv2D(w, b, shape), (i, w, b) => i.Conv1x1(w, b, shape.InC, shape.OutC)] : [(i, w, b) => i.Conv2D(w, b, shape)];

        foreach (var way in ways)
        {
            var input = Leaf(x, n, x.Length / n);
            var weight = depthwise ? Leaf(Floats(g, "weight"), shape.InC, shape.KH * shape.KW) : Leaf(Floats(g, "weight"), shape.InC * shape.KH * shape.KW, shape.OutC);
            var bias = Leaf(Floats(g, "bias"), shape.OutC);
            var y = way(input, weight, bias);
            y.Mul(new Tensor(Floats(g, "seed"), y.Shape)).Sum().Backward();

            Close(Floats(g, "y"), y.Data, 1e-6, "output");
            Close(Floats(g, "dx"), input.Grad!, 1e-6, "gradient of the input");
            Close(Floats(g, "dweight"), weight.Grad!, 1e-6, "gradient of the weights");
            Close(Floats(g, "dbias"), bias.Grad!, 1e-6, "gradient of the bias");
        }
    }

    [Fact]
    public void Batch_normalization_matches_PyTorch_in_training_and_in_use()
    {
        var g = Golden.GetProperty("norm");
        int n = g.GetProperty("n").GetInt32(), channels = g.GetProperty("channels").GetInt32();
        var norm = new BatchNorm2D(channels);
        Floats(g, "gamma").CopyTo(norm.Gamma.Data, 0);
        Floats(g, "beta").CopyTo(norm.Beta.Data, 0);
        foreach (var step in g.GetProperty("steps").EnumerateArray())
        {
            norm.Training = step.GetProperty("training").GetBoolean();
            norm.Gamma.ZeroGrad();
            norm.Beta.ZeroGrad();
            var x = Leaf(Floats(step, "x"), n, Floats(step, "x").Length / n);
            var y = norm.Forward(x);
            y.Mul(new Tensor(Floats(step, "seed"), y.Shape)).Sum().Backward();

            Close(Floats(step, "y"), y.Data, 1e-6, "output");
            Close(Floats(step, "dx"), x.Grad!, 1e-5, "gradient of the input");
            Close(Floats(step, "dgamma"), norm.Gamma.Grad!, 1e-5, "gradient of gamma");
            Close(Floats(step, "dbeta"), norm.Beta.Grad!, 1e-5, "gradient of beta");
            Close(Floats(step, "mean"), norm.RunningMean.Data, 1e-6, "running mean");
            Close(Floats(step, "var"), norm.RunningVariance.Data, 1e-6, "running variance");
        }
    }

    [Fact]
    public void Weighted_cross_entropy_matches_PyTorch_at_large_logits_too()
    {
        var g = Golden.GetProperty("bce");
        var x = Leaf(Floats(g, "x"), 2, 12);
        var loss = x.BceWithLogits(new Tensor(Floats(g, "y"), 2, 12), new Tensor(Floats(g, "w"), 2, 12));
        loss.Backward();
        Assert.Equal(g.GetProperty("loss").GetSingle(), loss.Data[0], 5);
        Close(Floats(g, "dx"), x.Grad!, 1e-6, "gradient");
    }

    /// <summary>
    /// The bias of a convolution right before a normalization, which takes it out again: its true gradient is zero, and
    /// what is calculated is rounding. AdamW makes steps of ordinary size out of that, so this bias (and the running
    /// mean that follows it) drifts in its own way in every library, without a trace in the output.
    /// </summary>
    internal static bool IsCancelled(string name) => name == "first.bias" || name.EndsWith(".a.bias") || name.EndsWith(".b.bias");

    private static void CloseAfterTraining(JsonElement expected, string name, float[] actual, string what)
    {
        bool drifts = IsCancelled(name) || name == "fn.running_mean" || name.EndsWith(".n.running_mean");
        if (!drifts) Close(Floats(expected, name), actual, 1e-3, what);
        else
            foreach (var (e, a) in Floats(expected, name).Zip(actual)) Assert.True(Math.Abs(e - a) < 0.01, $"{what}: {a} instead of {e}");
    }

    /// <summary>The network of the file, with its starting weights.</summary>
    internal static (NoteNet Net, int Batch, JsonElement Golden) SmallNet()
    {
        var g = Golden.GetProperty("net");
        int Int(string name) => g.GetProperty(name).GetInt32();
        var wide = g.GetProperty("wide");
        var net = new NoteNet(new(Int("channels"), Int("first"), Int("depth"), Int("frames"), Int("bins"), wide[0].GetInt32(), wide[1].GetInt32()), new Xoshiro256StarStar(1));
        foreach (var (name, tensor) in net.NamedParameters().Concat(net.NamedBuffers())) Floats(g.GetProperty("start"), name).CopyTo(tensor.Data, 0);
        return (net, Int("n"), g);
    }

    [Fact]
    public void Three_training_steps_of_the_note_network_match_PyTorch()
    {
        var (net, n, g) = SmallNet();
        Assert.Equal(g.GetProperty("start").EnumerateObject().Count(), net.NamedParameters().Count() + net.NamedBuffers().Count());
        var optimizer = new AdamW(net.Parameters(), weightDecay: 1e-2f);
        var average = new WeightAverage(net.Parameters().Concat(net.Buffers()), 0.9f);
        foreach (var step in g.GetProperty("steps").EnumerateArray())
        {
            Tensor Input(string name, int columns) => new(Floats(step, name), n, columns);
            optimizer.LearningRate = step.GetProperty("lr").GetSingle();
            optimizer.ZeroGrad();
            var output = net.Forward(Input("x", net.Shape.InputSize));
            var loss = output.BceWithLogits(Input("y", net.Shape.OutputSize), Input("w", net.Shape.OutputSize));
            loss.Backward();
            Assert.Equal(step.GetProperty("loss").GetSingle(), loss.Data[0], 4);
            if (step.TryGetProperty("grads", out var grads))
            {
                Close(Floats(step, "out"), output.Data, 1e-5, "output");
                foreach (var (name, tensor) in net.NamedParameters())
                    if (IsCancelled(name)) Assert.All(tensor.Grad!, v => Assert.True(Math.Abs(v) < 1e-6, $"{name}: {v} instead of 0"));
                    else Close(Floats(grads, name), tensor.Grad!, 1e-4, name);
            }
            Assert.Equal(step.GetProperty("norm").GetSingle(), optimizer.ClipGradNorm(0.5f), 3);
            optimizer.Step();
            average.Update();
        }

        var all = net.NamedParameters().Concat(net.NamedBuffers()).ToArray();
        foreach (var (name, tensor) in all) CloseAfterTraining(g.GetProperty("end"), name, tensor.Data, name);
        net.Training = false;
        using (GradMode.NoGrad())
            Close(Floats(g, "evalY"), net.Forward(new Tensor(Floats(g, "evalX"), n, net.Shape.InputSize)).Data, 1e-3, "output in use");
        using (average.Use())
            foreach (var (name, tensor) in all) CloseAfterTraining(g.GetProperty("average"), name, tensor.Data, "average of " + name);
        foreach (var (name, tensor) in all) CloseAfterTraining(g.GetProperty("end"), name, tensor.Data, name + " after the average");
    }

    [Fact]
    public void The_full_network_has_the_size_of_the_PyTorch_one()
        => Assert.Equal(312_022, new NoteNet(new(), new Xoshiro256StarStar(1)).Parameters().Sum(p => p.Length));
}
