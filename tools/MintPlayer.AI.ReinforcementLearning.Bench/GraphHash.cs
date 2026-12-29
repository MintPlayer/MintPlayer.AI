using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.AI.ReinforcementLearning.Tests.Networks;

/// <summary>
/// Trains the note network for a few steps on fixed random numbers and prints a hash of all that it learned. The same hash
/// before and after a change to the device graph means that existing networks train to the last bit as they did (PLAN
/// M77.0). Compare on one computer only: another processor or card rounds differently.
/// </summary>
internal static class GraphHash
{
    /// <param name="cpu">A small network on ILGPU's CPU accelerator, instead of the real one on the card.</param>
    public static void Run(bool cpu, int steps = 3)
    {
        var shape = cpu ? new NoteNetShape(Channels: 6, First: 4, Depth: 4, Frames: 20, Bins: 36, Wide1: 5, Wide2: 7) : new NoteNetShape();
        int batch = cpu ? 2 : 16;
        var net = new NoteNet(shape, new Xoshiro256StarStar(77));
        var (loss, inputs) = NoteNetTraining.Record(net);
        using var backend = new IlgpuBackend(preferCpu: cpu);
        if (!cpu && !backend.IsGpu) throw new InvalidOperationException("There is no graphics card here; use graph-hash cpu.");
        using var trainer = new DeviceGraphTrainer(backend, loss, inputs, net.Parameters(), net.Buffers(), batch, new(ClipNorm: 1f, AverageDecay: 0.9f));

        var random = new Random(77);
        var watch = Stopwatch.StartNew();
        for (int s = 0; s < steps; s++)
        {
            float[] x = Numbers(shape.InputSize, () => random.NextSingle() * 2f - 1f), y = Numbers(shape.OutputSize, () => random.Next(3) / 2f), w = Numbers(shape.OutputSize, () => 1f + random.NextSingle() * 9f);
            Console.WriteLine($"  step {s + 1}: loss {trainer.Step([x, y, w], 2e-3f):R}");
        }

        var state = trainer.Export();
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var values in new[] { state.Weights, state.FirstMoments, state.SecondMoments, state.Average }) hash.AppendData(MemoryMarshal.AsBytes(values.AsSpan()));
        Console.WriteLine($"graph-hash {backend.AcceleratorName}, batch {batch}, {steps} steps, {watch.Elapsed.TotalSeconds:F1} s, {trainer.IntermediateBytes / 1e6:F0} MB");
        Console.WriteLine(Convert.ToHexString(hash.GetHashAndReset()));

        float[] Numbers(int perExample, Func<float> next)
        {
            var values = new float[batch * perExample];
            for (int i = 0; i < values.Length; i++) values[i] = next();
            return values;
        }
    }
}
