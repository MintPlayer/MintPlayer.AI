using System.Diagnostics;
using MintPlayer.AI.ReinforcementLearning.Core.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>
/// <c>graph-bench [note|splitter|mixer|attention|memory] [folder of NVIDIA's libraries, or -] [full] [half] [batch2]</c>: a training step on the graphics card, in time, in
/// memory and per kernel. Run it with nothing else on the card.
/// </summary>
internal static class GraphBench
{
    private static readonly SplitterNetShape Splitter = new(Channels: 16, Levels: 3, Height: 256, Width: 512, Parts: 4, Neck: 16, Groups: 4);

    public static void Run(string[] args)
    {
        string what = args.FirstOrDefault() ?? "";
        var options = new DeviceTrainingOptions(ClipNorm: 1f, AverageDecay: 0.999f, Libraries: args.Length > 1 && args[1] != "-" ? new(args[1], args.Contains("full")) : null, HalfPrecision: args.Contains("half"));
        if (what is "memory")
        {
            Memory();
            return;
        }
        if (what is "" or "note")
        {
            var net = new NoteNet(new(), new Xoshiro256StarStar(1));
            var (loss, inputs) = NoteNetTraining.Record(net);
            Measure("Note network", loss, inputs, net.Parameters(), net.Buffers(), 16, options);
        }
        if (what is "" or "splitter")
        {
            var net = new SplitterNet(Splitter, new Xoshiro256StarStar(1));
            var (loss, inputs) = net.Record();
            Measure("U-Net", loss, inputs, net.Parameters(), [], 4, options);
        }
        if (what is "mixer" or "attention")
        {
            var large = AttentionNetShape.Large();
            BandNet net = what is "mixer" ? new MixerNet(new(large.In, large.Out, large.Channels, large.Moments, 10), new Xoshiro256StarStar(1)) : new AttentionNet(large, new Xoshiro256StarStar(1));
            var (loss, _, inputs) = net.Record();
            Measure(what, loss, inputs, net.Parameters(), [], args.Contains("batch2") ? 2 : 4, options);
        }
    }

    private static void Measure(string name, Tensor loss, Tensor[] recorded, IEnumerable<Tensor> parameters, IEnumerable<Tensor> buffers, int batch, DeviceTrainingOptions options)
    {
        Tensor[] weights = [.. parameters], statistics = [.. buffers];
        var random = new Random(1);
        var inputs = recorded.Select((r, i) => Enumerable.Range(0, batch * r.Length).Select(_ => i == recorded.Length - 1 ? 1f : random.NextSingle()).ToArray()).ToArray();
        foreach (bool profile in new[] { false, true })
        {
            using var backend = new IlgpuBackend(preferCpu: false, profile);
            if (!backend.IsGpu) throw new InvalidOperationException("There is no graphics card here.");
            long? free = backend.FreeMemory();
            using var trainer = new DeviceGraphTrainer(backend, loss, recorded, weights, statistics, batch, options);
            for (int s = 0; s < 3; s++) trainer.Step(inputs, 1e-4f);
            if (!profile) Console.WriteLine($"{name}, batch {batch}: {trainer.Memory}\n  the card had {free / 1073741824.0:F2} GB free before, and {backend.FreeMemory() / 1073741824.0:F2} GB after three steps");
            if (profile) backend.TakeProfile();
            var times = new double[9];
            for (int s = 0; s < times.Length; s++)
            {
                long from = Stopwatch.GetTimestamp();
                trainer.Step(inputs, 1e-4f);
                times[s] = Stopwatch.GetElapsedTime(from).TotalMilliseconds;
            }
            Array.Sort(times);
            Console.WriteLine($"{name}, {weights.Sum(w => w.Length):N0} weights, batch {batch}{(profile ? ", with profiling" : "")}: {times[times.Length / 2]:F0} ms per step, {trainer.IntermediateBytes / 1e6:F0} MB for intermediate results");
            if (!profile) continue;
            var kernels = backend.TakeProfile();
            double all = kernels.Sum(k => k.Milliseconds) / times.Length;
            foreach (var (kernel, launches, ms) in kernels.Take(22)) Console.WriteLine($"  {ms / times.Length,7:F1} ms {ms / times.Length / all,6:P0} {launches / times.Length,4}x  {kernel}");
            Console.WriteLine($"  {all,7:F1} ms in all");
        }
    }

    /// <summary>What fits: the plan is made without running anything, and without a graphics card.</summary>
    private static void Memory()
    {
        using var backend = new IlgpuBackend(preferCpu: true);
        foreach (var shape in new[] { Splitter with { Channels = 8 }, Splitter, Splitter with { Channels = 24 }, Splitter with { Channels = 32 }, Splitter with { Levels = 4 } })
        {
            var net = new SplitterNet(shape, new Xoshiro256StarStar(1));
            var (loss, inputs) = net.Record();
            var row = new[] { 1, 2, 4, 6 }.Select(batch =>
            {
                long bytes = DeviceGraphTrainer.Measure(backend, loss, inputs, net.Parameters(), [], batch, new()).Intermediate;
                return $"batch {batch}: {bytes / 1e6,6:F0} MB";
            });
            Console.WriteLine($"{shape.Channels,3} channels, {shape.Levels} levels, {net.Parameters().Sum(p => p.Length),10:N0} weights  {string.Join("   ", row)}");
        }
        // The network of rule 4 in D4 of docs/prd/BANDS_ATTENTION_GROWTH_PRD.md.
        var bands = new AttentionNet(AttentionNetShape.Large(), new Xoshiro256StarStar(1));
        var recorded = bands.Record();
        foreach (bool keep in new[] { false, true })
            foreach (int batch in new[] { 4, 2 })
                Console.WriteLine($"Attention, 5 blocks, {bands.Parameters().Sum(p => p.Length):N0} weights, 16 bits, batch {batch}{(keep ? ", everything kept" : "")}: {DeviceGraphTrainer.Measure(backend, recorded.Loss, recorded.Inputs, bands.Parameters(), [], batch, new(HalfPrecision: true) { KeepEverything = keep })}");
    }
}
