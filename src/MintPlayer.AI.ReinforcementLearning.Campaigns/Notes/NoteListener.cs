using MintPlayer.NoteHearing;

namespace MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;

/// <summary>What a network heard in a recording: for each frame and key how sure it is that it sounds, and that it begins.</summary>
public sealed record Heard(float[] Sounding, float[] Beginning, int Frames)
{
    public IReadOnlyList<Note> Notes(NoteSettings settings) => Recording.Notes(Sounding, Beginning, Frames, settings);
}

/// <summary>Lets a network listen to whole recordings.</summary>
/// <param name="network">Pictures of <paramref name="batch"/> windows in, logits out.</param>
public sealed class NoteListener(SoundPicture picture, Func<float[], float[]> network, int batch)
{
    private const int Frames = SoundPicture.Frames, Keys = Recording.Keys, Kept = Recording.Kept;

    /// <summary>Listens to all of them; windows of several recordings share a batch.</summary>
    public IReadOnlyList<Heard> Listen(IReadOnlyList<float[]> recordings)
    {
        var heard = recordings.Select(r => (Sounding: new float[Recording.WindowsIn(r.Length) * Kept * Keys], Beginning: new float[Recording.WindowsIn(r.Length) * Kept * Keys])).ToArray();
        var windows = recordings.SelectMany((r, i) => Enumerable.Range(0, Recording.WindowsIn(r.Length)).Select(w => (Recording: i, Window: w))).ToArray();
        var pictures = new float[batch * SoundPicture.Size];
        const int outputs = NoteNetShape.Outputs * Frames * Keys;
        foreach (var some in windows.Chunk(batch))
        {
            Parallel.For(0, some.Length, i =>
            {
                var sound = new float[SoundPicture.Window];
                Recording.CopyWindow(recordings[some[i].Recording], some[i].Window, sound);
                picture.Draw(sound, [], pictures.AsSpan(i * SoundPicture.Size, SoundPicture.Size));
            });
            var logits = network(pictures);
            for (int i = 0; i < some.Length; i++)
            {
                var (sounding, beginning) = heard[some[i].Recording];
                Keep(logits.AsSpan(i * outputs), beginning, some[i].Window);
                Keep(logits.AsSpan(i * outputs + NoteNetShape.Voices * Frames * Keys), sounding, some[i].Window);
            }
        }
        return heard.Select((h, i) => new Heard(h.Sounding, h.Beginning, Recording.FramesIn(recordings[i].Length))).ToArray();
    }

    /// <summary>All voices together, without the edges of the window.</summary>
    private static void Keep(ReadOnlySpan<float> logits, float[] into, int window)
    {
        for (int i = 0; i < Kept * Keys; i++) into[window * Kept * Keys + i] = 1f / (1f + MathF.Exp(-logits[Recording.Edge * Keys + i]));
    }

    /// <summary>The settings to try. With a network of our own, a note may be as short as four frames.</summary>
    private static readonly NoteSettings[] Settings = [.. from onset in new[] { 0.5, 0.6, 0.7, 0.8, 0.9 } from frame in new[] { 0.4, 0.5, 0.6, 0.7 } select new NoteSettings(onset, frame, 3)];

    /// <summary>The settings with the best score within 50 ms. Choose on music that is not in the final score.</summary>
    public static NoteSettings Choose(IReadOnlyList<Heard> heard, IReadOnlyList<IReadOnlyList<Note>> truth)
        => Settings.AsParallel().AsOrdered().Select(s => (Settings: s, Score(heard, truth, s, 0.05).F)).MaxBy(s => s.F).Settings;

    public static NoteScore Score(IReadOnlyList<Heard> heard, IReadOnlyList<IReadOnlyList<Note>> truth, NoteSettings settings, double tolerance)
    {
        var score = new NoteScore();
        for (int i = 0; i < heard.Count; i++) score.Add(truth[i], heard[i].Notes(settings), tolerance);
        return score;
    }
}
