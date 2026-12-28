using System.Numerics;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.NoteHearing;

namespace MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;

/// <summary>What the network gets in one step: pictures of sound, what it should hear, and how much each answer counts.</summary>
public sealed record NoteBatch(float[] Pictures, float[] Targets, float[] Weights);

/// <summary>
/// Makes practice examples out of clips: about two seconds, mixed anew each time, as if played by others in another room
/// through other loudspeakers. The recipe is that of the first trial (example, tilts and loss_of in its train.py).
/// </summary>
public sealed class NoteExamples(IReadOnlyList<Clip> clips, SoundPicture picture)
{
    private const int Window = SoundPicture.Window, Frames = SoundPicture.Frames, Keys = Recording.Keys, Voices = NoteNetShape.Voices;
    private const int TargetSize = NoteNetShape.Outputs * Frames * Keys;

    /// <summary>Fills a batch. The same seed and step give the same batch, so a run that continues practises as if it had not stopped.</summary>
    public void Fill(NoteBatch batch, ulong seed, long step, int threads)
    {
        int n = batch.Targets.Length / TargetSize;
        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            var random = new Xoshiro256StarStar(unchecked(seed * 0x9E3779B97F4A7C15UL + (ulong)step * 1_000_003UL + (ulong)i));
            var targets = batch.Targets.AsSpan(i * TargetSize, TargetSize);
            var sound = Mix(random, targets);
            picture.Draw(sound, Tilt(random), batch.Pictures.AsSpan(i * SoundPicture.Size, SoundPicture.Size));
            Weigh(targets, batch.Weights.AsSpan(i * TargetSize, TargetSize));
        });
    }

    /// <summary>
    /// Notes are rare, so an answer counts up to ten times where a note begins and five times where one sounds; all voices
    /// together count as four families. Seven makes a mean over the voices out of a mean over the answers.
    /// </summary>
    internal static void Weigh(ReadOnlySpan<float> targets, Span<float> weights)
    {
        int voice = Frames * Keys;
        for (int i = 0; i < targets.Length; i++)
        {
            int v = i / voice;
            weights[i] = 7f * (v % Voices == 0 ? 4f : 1f) * (1f + (v < Voices ? 9f : 4f) * targets[i]);
        }
    }

    private float[] Mix(Xoshiro256StarStar random, Span<float> targets)
    {
        var clip = clips[random.NextInt(clips.Count)];
        int at = random.NextInt(clip.Samples - Window);
        var used = Enumerable.Range(0, clip.Parts.Length).Where(_ => clip.Parts.Length == 1 || random.NextDouble() < 0.88).ToList();
        if (used.Count == 0) used.Add(0);
        float[] mix = new float[Window], sound = new float[Window];
        foreach (int p in used)
        {
            var part = clip.Parts[p];
            clip.Read(p, at, sound);
            float gain = (float)Math.Pow(10, random.NextDouble(-14, 0) / 20);
            // A voice or a string is never still.
            if (part.Family is 2 or 4 or 5 && part.Role == "melody" && random.NextDouble() < 0.5) sound = Slide(sound, random);
            for (int i = 0; i < Window; i++) mix[i] += gain * sound[i];
        }
        AddTargets(used.Select(p => clip.Parts[p]), at / (double)SoundPicture.Rate, targets);

        if (random.NextDouble() < 0.35) mix = InARoom(mix, random);
        float peak = mix.Max(Math.Abs) + 1e-6f;
        if (random.NextDouble() < 0.15)
        {
            float drive = (float)random.NextDouble(1, 4) / peak;
            for (int i = 0; i < Window; i++) mix[i] = MathF.Tanh(drive * mix[i]);
            peak = 1f;
        }
        if (random.NextDouble() < 0.5)
        {
            double noise = peak * Math.Pow(10, random.NextDouble(-75, -32) / 20);
            for (int i = 0; i < Window; i++) mix[i] += (float)(noise * Normal(random));
        }
        return mix;
    }

    /// <summary>
    /// What should be heard from <paramref name="start"/> on, at [beginnings, sounding][all, each family][frame][key].
    /// </summary>
    internal static void AddTargets(IEnumerable<ClipPart> parts, double start, Span<float> targets)
    {
        targets.Clear();
        ReadOnlySpan<(int Off, float Value)> beginning = [(0, 1f), (1, 1f), (-1, 0.5f), (2, 0.5f)];
        foreach (var part in parts.Where(p => p.Family >= 0))
            foreach (var note in part.Notes)
            {
                double from = (note.Start - start) * SoundPicture.Rate / SoundPicture.Hop, to = (note.End - start) * SoundPicture.Rate / SoundPicture.Hop;
                if (to < 0 || from > Frames - 1) continue;
                int first = (int)Math.Round(from), key = note.Key - 21;
                foreach (int voice in new[] { 0, 1 + part.Family })
                {
                    for (int f = Math.Max(0, first); f < Math.Min(Frames, Math.Max(1, Math.Max(first + 1, (int)Math.Round(to)))); f++) targets[((Voices + voice) * Frames + f) * Keys + key] = 1f;
                    foreach (var (off, value) in beginning)
                        if (first + off is >= 0 and < Frames)
                        {
                            ref float target = ref targets[(voice * Frames + first + off) * Keys + key];
                            target = Math.Max(target, value);
                        }
                }
            }
    }

    /// <summary>Up to half a semitone up and down: a vibrato that comes and goes, and slow drifting.</summary>
    private static float[] Slide(float[] sound, Xoshiro256StarStar random)
    {
        double rate = random.NextDouble(4, 7), depth = random.NextDouble(5, 45), phase = random.NextDouble(0, 6);
        double[] strength = Points(6, 0.6, random), drift = Points(9, 14, random), place = new double[Window];
        double at = 0;
        for (int i = 0; i < Window; i++)
        {
            double cents = depth * Math.Sin(2 * Math.PI * rate * i / SoundPicture.Rate + phase) * Math.Clamp(Between(strength, i, Window) + 0.5, 0, 1) + Math.Clamp(Between(drift, i, Window), -30, 30);
            double step = Math.Pow(2, cents / 1200);
            if (i > 0) at += step;
            place[i] = at;
        }
        // It ends where it ended, so that the notes stay in their places.
        double error = (place[^1] - (Window - 1)) / (Window - 1);
        var slid = new float[Window];
        for (int i = 0; i < Window; i++)
        {
            double p = Math.Clamp(place[i] - error * i, 0, Window - 1);
            int below = Math.Min((int)p, Window - 2);
            slid[i] = (float)(sound[below] + (p - below) * (sound[below + 1] - sound[below]));
        }
        return slid;
    }

    private static float[] InARoom(float[] sound, Xoshiro256StarStar random)
    {
        int length = (int)(random.NextDouble(0.05, 0.6) * SoundPicture.Rate);
        var room = new double[length];
        double power = 0;
        for (int i = 0; i < length; i++)
        {
            room[i] = Normal(random) * Math.Exp(-6.9 * i / length);
            power += room[i] * room[i];
        }
        double level = random.NextDouble(0.1, 0.9) / Math.Sqrt(power);
        for (int i = 0; i < length; i++) room[i] *= level;
        room[0] += 1;
        return Convolve(sound, room);
    }

    /// <summary>The sound as each of its samples echoes as <paramref name="echo"/>, as long as it was.</summary>
    internal static float[] Convolve(float[] sound, double[] echo)
    {
        // Two real signals go through one transform, as the real and the imaginary part.
        int size = (int)BitOperations.RoundUpToPowerOf2((uint)(sound.Length + echo.Length));
        var both = new Complex[size];
        for (int i = 0; i < size; i++) both[i] = new(i < sound.Length ? sound[i] : 0, i < echo.Length ? echo[i] : 0);
        Transform(both);
        var product = new Complex[size];
        for (int i = 0; i < size; i++)
        {
            Complex a = both[i], b = Complex.Conjugate(both[(size - i) % size]);
            product[i] = Complex.Conjugate((a + b) * (a - b) / new Complex(0, 4)); // conjugated, so that the same transform goes back
        }
        Transform(product);
        var result = new float[sound.Length];
        for (int i = 0; i < result.Length; i++) result[i] = (float)(product[i].Real / size);
        return result;
    }

    /// <summary>The Fourier transform in place; the length is a power of two.</summary>
    private static void Transform(Complex[] x)
    {
        int n = x.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) (x[i], x[j]) = (x[j], x[i]);
        }
        var turns = new Complex[n / 2];
        for (int i = 0; i < turns.Length; i++) turns[i] = Complex.FromPolarCoordinates(1, -2 * Math.PI * i / n);
        for (int half = 1; half < n; half *= 2)
            for (int from = 0; from < n; from += 2 * half)
                for (int i = 0, turn = 0; i < half; i++, turn += n / (2 * half))
                {
                    Complex a = x[from + i], b = x[from + i + half] * turns[turn];
                    (x[from + i], x[from + i + half]) = (a + b, a - b);
                }
    }

    /// <summary>What a loudspeaker and a microphone do: another level for each half octave, in dB for each tone.</summary>
    private static float[] Tilt(Xoshiro256StarStar random)
    {
        const int points = 18;
        if (random.NextDouble() >= 0.7) return [];
        var levels = Points(points, random.NextDouble(1, 7), random);
        double slope = Normal(random);
        for (int i = 0; i < points; i++) levels[i] += slope * (i - 9);
        if (random.NextDouble() < 0.3) // a small one has no bass
        {
            double until = random.NextDouble(3, 7), steep = random.NextDouble(2, 9);
            for (int i = 0; i < points; i++) levels[i] -= Math.Max(0, until - i) * steep;
        }
        return Enumerable.Range(0, SoundPicture.Tones).Select(t => (float)Between(levels, t, SoundPicture.Tones)).ToArray();
    }

    private static double[] Points(int count, double size, Xoshiro256StarStar random)
    {
        var points = new double[count];
        for (int i = 0; i < count; i++) points[i] = size * Normal(random);
        return points;
    }

    /// <summary>The value at <paramref name="i"/> of <paramref name="count"/>, on straight lines between the points.</summary>
    private static double Between(double[] points, int i, int count)
    {
        double at = (double)i * (points.Length - 1) / (count - 1);
        int below = Math.Min((int)at, points.Length - 2);
        return points[below] + (at - below) * (points[below + 1] - points[below]);
    }

    private static double Normal(Xoshiro256StarStar random) => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
}

/// <summary>Makes the batches of the coming steps while the device works on this one, in a fixed number of buffers.</summary>
public sealed class NoteBatchQueue : IDisposable
{
    private readonly NoteExamples _examples;
    private readonly ulong _seed;
    private readonly int _threads;
    private readonly Queue<Task<NoteBatch>> _ready = new();
    private long _next;
    private Task _last = Task.CompletedTask;
    private NoteBatch? _lent;
    private volatile bool _stopped;

    public NoteBatchQueue(NoteExamples examples, int batch, ulong seed, long firstStep, int threads, int ahead = 3)
    {
        (_examples, _seed, _next, _threads) = (examples, seed, firstStep, threads);
        int targets = batch * NoteNetShape.Outputs * SoundPicture.Frames * Recording.Keys;
        for (int i = 0; i < ahead; i++) Prepare(new(new float[batch * SoundPicture.Size], new float[targets], new float[targets]));
    }

    private void Prepare(NoteBatch buffers)
    {
        long step = _next++;
        // One batch after the other: the examples of one are already spread over the threads.
        var task = _last.ContinueWith(before =>
        {
            before.GetAwaiter().GetResult();
            if (!_stopped) _examples.Fill(buffers, _seed, step, _threads);
            return buffers;
        }, TaskScheduler.Default);
        _last = task;
        _ready.Enqueue(task);
    }

    /// <summary>The batch of the next step. The one before it is filled anew, so it must be done with.</summary>
    public NoteBatch Next()
    {
        if (_lent is not null) Prepare(_lent);
        return _lent = _ready.Dequeue().GetAwaiter().GetResult();
    }

    /// <summary>Stops after the batch that is being made now, and waits for that. What went wrong with it does not matter any more.</summary>
    public void Dispose()
    {
        _stopped = true;
        Task.WhenAny(_last).Wait();
    }
}
