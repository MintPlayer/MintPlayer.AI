using Core = MintPlayer.NoteHearing.Core;

namespace MintPlayer.NoteHearing;

/// <summary>
/// The picture of about two seconds of sound that the network looks at, as [8 harmonics, 172 moments, 264 tones].
/// </summary>
/// <param name="weights">The weights of Basic Pitch, or as much of them as holds its tone filters (see NOTICE.md).</param>
public sealed class SoundPicture(float[] weights)
{
    public const int Rate = 22_050, Hop = 256, Window = 43_844, Frames = 172, Tones = 309, Bins = 264, Harmonics = 8;
    public const int Size = Harmonics * Frames * Bins;

    /// <summary>What <paramref name="weights"/> must have at least.</summary>
    public const int FilterNumbers = 2 * 256 * 36 + 256 + Tones;

    private readonly Core.Front _front = new(ToList(weights.Length >= FilterNumbers ? weights : throw new ArgumentException($"The tone filters are {FilterNumbers} numbers, not {weights.Length}.")));

    /// <summary>May be called from many threads at once.</summary>
    /// <param name="sound"><see cref="Window"/> samples at <see cref="Rate"/>.</param>
    /// <param name="offsets">In dB for each of the <see cref="Tones"/>, as another loudspeaker or microphone would do; empty for none.</param>
    /// <param name="picture"><see cref="Size"/> numbers.</param>
    public void Draw(ReadOnlySpan<float> sound, ReadOnlySpan<float> offsets, Span<float> picture)
    {
        if (sound.Length != Window) throw new ArgumentException($"A window has {Window} samples, not {sound.Length}.");
        if (offsets.Length is not (0 or Tones)) throw new ArgumentException($"There are {Tones} tones to give an offset, not {offsets.Length}.");
        if (picture.Length != Size) throw new ArgumentException($"The picture takes {Size} numbers, not {picture.Length}.");
        var drawn = _front.picture(ToList(sound), ToList(offsets));
        for (int i = 0; i < picture.Length; i++) picture[i] = (float)drawn[i];
    }

    internal static List<double> ToList(ReadOnlySpan<float> values)
    {
        var list = new List<double>(values.Length);
        foreach (float v in values) list.Add(v);
        return list;
    }
}

/// <summary>A note that was heard. Times are in seconds.</summary>
public readonly record struct Note(double Key, double Start, double End, double Level);

/// <summary>From many notes with more wrong ones to few that are nearly all right.</summary>
/// <param name="Onset">How sure a beginning must be, 0 to 1.</param>
/// <param name="Frame">How sure it must be that a key still sounds.</param>
/// <param name="Shortest">Notes of this many frames or fewer are left out.</param>
public readonly record struct NoteSettings(double Onset, double Frame, int Shortest);

/// <summary>A whole recording: in windows for the network, and from its answers to notes.</summary>
public static class Recording
{
    public const int Keys = 88;
    /// <summary>Frames of each window that count, from <see cref="Edge"/> on; the others are left to the neighbouring windows.</summary>
    public const int Kept = 142, Edge = 15;

    public static int WindowsIn(int samples) => Core.Windows.count(samples);

    /// <summary>Frames of the recording, after joining what counts of each window.</summary>
    public static int FramesIn(int samples) => Core.Windows.framesIn(samples);

    /// <summary>Copies one window; where the recording has not begun or has ended, it is silent.</summary>
    public static void CopyWindow(ReadOnlySpan<float> sound, int index, Span<float> window)
    {
        int start = Core.Windows.startOf(index);
        for (int i = 0; i < window.Length; i++) window[i] = start + i >= 0 && start + i < sound.Length ? sound[start + i] : 0f;
    }

    /// <param name="sounding">How sure it is that each key sounds, [frame, key], 0 to 1.</param>
    /// <param name="beginning">That it begins.</param>
    public static IReadOnlyList<Note> Notes(ReadOnlySpan<float> sounding, ReadOnlySpan<float> beginning, int frames, NoteSettings settings)
        => Core.NoteFinder.find(SoundPicture.ToList(sounding), SoundPicture.ToList(beginning), frames, settings.Onset, settings.Frame, settings.Shortest)
            .Select(n => new Note(n.key, n.start, n.end, n.level)).ToArray();
}

/// <summary>Counts over any number of recordings how many notes were found, and how many of them are right.</summary>
public sealed class NoteScore
{
    private readonly Core.Score _score = new();

    /// <param name="tolerance">Seconds that a beginning may be off.</param>
    public void Add(IReadOnlyList<Note> truth, IReadOnlyList<Note> heard, double tolerance)
        => _score.add(Values(truth, n => n.Key), Values(truth, n => n.Start), Values(heard, n => n.Key), Values(heard, n => n.Start), tolerance);

    /// <summary>In percent: of the true notes, how many were found; of the notes that were heard, how many are right; and both in one number.</summary>
    public double Found => _score.found();
    public double Precise => _score.precise();
    public double F => _score.f();

    /// <summary>Two instruments that begin the same key together are one note.</summary>
    public static IReadOnlyList<Note> Once(IReadOnlyList<Note> notes)
        => Core.Score.once(Values(notes, n => n.Key), Values(notes, n => n.Start)).Select(i => notes[i]).ToArray();

    private static List<double> Values(IReadOnlyList<Note> notes, Func<Note, double> value) => notes.Select(value).ToList();
}
