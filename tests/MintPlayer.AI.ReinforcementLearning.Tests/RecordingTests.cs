using System.Runtime.CompilerServices;
using MintPlayer.AI.ReinforcementLearning.Core.Nn;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>What a recorded network keeps in memory (#86): nothing once it is compiled, and no numbers with <see cref="GradMode.ShapesOnly"/>.</summary>
public class RecordingTests
{
    private static IlgpuBackend Backend() => new(preferCpu: Environment.GetEnvironmentVariable("MINTPLAYER_TEST_GPU") != "1");

    /// <summary>Every result in the recording, held weakly. Not inlined, so that no variable of the test keeps one alive.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (DeviceGraphTrainer Trainer, DeviceGraphForward Forward, WeakReference[] Results) Compile(IlgpuBackend backend, string network, bool half)
    {
        var rng = new Xoshiro256StarStar(1);
        Tensor loss, output;
        Tensor[] inputs, use, parameters, buffers = [];
        if (network == "splitter")
        {
            var net = new SplitterNet(new(), rng);
            ((loss, inputs), (output, use)) = (net.Record(), net.RecordUse());
            parameters = [.. net.Parameters()];
        }
        else if (network != "note")
        {
            BandNet net = network == "mixer" ? new MixerNet(MixerNetShape.Small, rng) : new AttentionNet(AttentionNetShape.Small(2, 4), rng);
            (loss, output, inputs) = net.Record();
            (use, parameters) = ([inputs[0]], [.. net.Parameters()]);
        }
        else
        {
            var net = new NoteNet(new(Channels: 6, First: 4, Depth: 2, Frames: 16, Bins: 24, Wide1: 5, Wide2: 9), rng);
            (loss, inputs) = NoteNetTraining.Record(net);
            (output, use) = (loss.Parents[0], [inputs[0]]);
            (parameters, buffers) = ([.. net.Parameters()], [.. net.Buffers()]);
        }
        var results = new HashSet<Tensor>();
        var ahead = new Stack<Tensor>([loss, output]);
        while (ahead.TryPop(out var tensor))
            if (tensor.Parents.Count > 0 && results.Add(tensor))
                foreach (var parent in tensor.Parents) ahead.Push(parent);

        var trainer = new DeviceGraphTrainer(backend, loss, inputs, parameters, buffers, 2, new(HalfPrecision: half));
        return (trainer, trainer.CreateForward(output, use, 2, average: false), [.. results.Select(r => new WeakReference(r))]);
    }

    [Theory]
    [InlineData("note", false)]
    [InlineData("note", true)]
    [InlineData("splitter", false)]
    [InlineData("splitter", true)]
    [InlineData("mixer", false)]
    [InlineData("mixer", true)]
    [InlineData("attention", false)]
    [InlineData("attention", true)]
    public void A_compiled_graph_keeps_no_recorded_result(string network, bool half)
    {
        using var backend = Backend();
        var (trainer, forward, results) = Compile(backend, network, half);
        using (trainer)
        using (forward)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            Assert.True(results.Length > 10);
            Assert.Equal(0, results.Count(r => r.IsAlive));
            GC.KeepAlive(trainer);
            GC.KeepAlive(forward);
        }
    }

    [Fact]
    public void Without_numbers_a_recording_takes_no_memory_and_the_rest_keeps_its_numbers()
    {
        var net = new SplitterNet(new(Channels: 8, Height: 64, Width: 64), new Xoshiro256StarStar(1));
        long Allocated(Func<object> make)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            GC.KeepAlive(make());
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }
        net.Record(); // what is only made once
        long inputs = Allocated(() => Enumerable.Range(0, net.Shape.Parts + 4).Select(_ => Tensor.Zeros(1, SplitterNetShape.Mix * net.Shape.Pixels)).ToArray());
        long with = Allocated(() => net.Record()), without = Allocated(() =>
        {
            using (GradMode.ShapesOnly()) return net.Record();
        });
        Assert.True(without < inputs + 200_000 && without < with / 10, $"{without} bytes without numbers, {with} with, {inputs} for the inputs");
    }

    [Fact]
    public void Only_described_operations_can_be_recorded_without_numbers()
    {
        var a = new Conv1x1Layer(2, 2, 3, 4, new Xoshiro256StarStar(1));
        var x = Tensor.Zeros(1, 24);
        Tensor y;
        using (GradMode.ShapesOnly())
        {
            y = a.Forward(x).Relu();
            Assert.Throws<InvalidOperationException>(() => y.Square());
        }
        Assert.Equal([1, 24], y.Shape);
        Assert.Throws<InvalidOperationException>(() => y.Sum().Backward());
        Assert.Equal(24, a.Forward(x).Data.Length); // and afterwards everything is calculated again
    }

    [Fact]
    public void Without_numbers_BatchNorm_does_not_move_its_statistics()
    {
        var norm = new BatchNorm2D(2);
        var a = new Conv1x1Layer(2, 2, 3, 4, new Xoshiro256StarStar(1));
        using (GradMode.ShapesOnly()) norm.Forward(a.Forward(Tensor.Zeros(1, 24)));
        Assert.All(norm.RunningMean.Data, v => Assert.Equal(0f, v));
        Assert.All(norm.RunningVariance.Data, v => Assert.Equal(1f, v));
        norm.Forward(a.Forward(Tensor.Zeros(1, 24)));
        Assert.All(norm.RunningVariance.Data, v => Assert.NotEqual(1f, v));
    }
}
