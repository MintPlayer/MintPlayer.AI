using System.Diagnostics;
using MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>
/// <c>bench notes [batch]</c>: what a training step of the note network costs on the graphics card (PLAN M76, spikes S4 and
/// S5). Memory for every intermediate result apart is what a Tensor on the device would take (OPTIMIZATIONS.md, F.1).
/// Run it with nothing else on the card.
/// </summary>
internal static class NoteNetBench
{
    public static void Run(int batch)
    {
        using var backend = new IlgpuBackend();
        Console.WriteLine($"Note network, batch {batch}, {backend.AcceleratorName}{(backend.IsGpu ? "" : "  <- not a graphics card: the times say nothing")}");
        Console.WriteLine($"  {"blocks",-8}{"memory given out again",-24}{"intermediate results",-22}{"ms per step (middle of 15)",-28}steps/s");
        foreach (var (depth, reuse, run) in new[] { (1, true, true), (1, false, true), (8, false, false), (8, true, true) })
        {
            var net = new NoteNet(new(Depth: depth), new Xoshiro256StarStar(1));
            var (loss, recorded) = NoteNetTraining.Record(net);
            using var trainer = new DeviceGraphTrainer(backend, loss, recorded, net.Parameters(), net.Buffers(), batch, new(ClipNorm: 1f, AverageDecay: 0.999f, ReuseBuffers: reuse));
            string row = $"  {depth,-8}{(reuse ? "yes" : "no"),-24}{trainer.IntermediateBytes / 1e6,8:F0} MB{"",-11}";
            if (!run)
            {
                Console.WriteLine(row + "(not run: does not fit)");
                continue;
            }
            var random = new System.Random(1);
            var inputs = recorded.Select((r, i) => Enumerable.Range(0, batch * r.Length).Select(_ => i == 0 ? random.NextSingle() * 4f - 2f : i == 1 ? random.Next(20) / 19 : 1f).ToArray()).ToArray();
            float first = trainer.Step(inputs, 1e-3f), last = 0;
            var times = new double[15];
            for (int s = 0; s < times.Length; s++)
            {
                long from = Stopwatch.GetTimestamp();
                last = trainer.Step(inputs, 1e-3f);
                times[s] = Stopwatch.GetElapsedTime(from).TotalMilliseconds;
            }
            Array.Sort(times);
            Console.WriteLine($"{row}{times[7],-28:F1}{1000 / times[7]:F2}    loss {first:F4} -> {last:F4}, slowest {times[^1]:F0} ms");
        }
    }
}
