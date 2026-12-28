using System.Buffers.Binary;
using System.Text.Json;
using MintPlayer.NoteHearing;

namespace MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;

/// <summary>A note as it is in a clip. Times are in seconds.</summary>
public readonly record struct ClipNote(int Key, float Start, float End);

/// <summary>One instrument of a clip.</summary>
/// <param name="Family">Which of the families of the network; below 0 for drums, which play no notes.</param>
public sealed record ClipPart(int Family, string Role, ClipNote[] Notes);

/// <summary>Some seconds of music with each instrument apart, and the notes that it plays.</summary>
public sealed record Clip(string Name, string SoundFile, ClipPart[] Parts, int Samples)
{
    /// <summary>Reads a piece of one instrument.</summary>
    public void Read(int part, int at, Span<float> sound)
    {
        var bytes = new byte[sound.Length * 2];
        using var file = File.OpenHandle(SoundFile);
        for (int read = 0; read < bytes.Length;)
        {
            int n = RandomAccess.Read(file, bytes.AsSpan(read), ((long)part * Samples + at) * 2 + read);
            read += n > 0 ? n : throw new EndOfStreamException($"{SoundFile} is shorter than its description says.");
        }
        for (int i = 0; i < sound.Length; i++) sound[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(i * 2)) / 32768f;
    }
}

/// <summary>A recording to listen to, and the notes in it.</summary>
public sealed record TestRecording(string Name, float[] Sound, IReadOnlyList<Note> Notes);

/// <summary>
/// A set of practice clips. A file describes it, so that a set that was made in another way is refused instead of
/// misread:
/// <code>{ "format": "mintplayer-note-clips", "version": 1, "rate": 22050, "clips": "folder", "unseen": 60, "recordings": "folder" }</code>
/// Of each clip there is <c>name.json</c>, a list of <c>{ role, family, notes: [[key, start, end, velocity]] }</c>, and
/// <c>name.pcm</c>, with the 16-bit samples of those instruments one after the other. The first <c>unseen</c> clips are kept
/// apart. Recordings are optional: <c>name.wav</c>, with <c>name.json</c> as <c>[[key, start]]</c>.
/// </summary>
public sealed class NoteClips
{
    public const string Format = "mintplayer-note-clips";
    public const int Version = 1;

    /// <summary>To practise with.</summary>
    public required IReadOnlyList<Clip> Practice { get; init; }
    /// <summary>Of the same kind, but never practised with.</summary>
    public required IReadOnlyList<Clip> Unseen { get; init; }
    /// <summary>Real music, made by others.</summary>
    public required IReadOnlyList<TestRecording> Recordings { get; init; }

    public static NoteClips Load(string descriptionFile)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(descriptionFile));
        var root = document.RootElement;
        string? format = root.TryGetProperty("format", out var f) ? f.GetString() : null;
        int version = root.TryGetProperty("version", out var v) ? v.GetInt32() : 0;
        if (format != Format || version != Version) throw new InvalidDataException($"{descriptionFile} describes '{format}' version {version}; only '{Format}' version {Version} is known.");
        if (root.GetProperty("rate").GetInt32() != SoundPicture.Rate) throw new InvalidDataException($"The clips must have {SoundPicture.Rate} samples in a second.");

        string home = Path.GetDirectoryName(Path.GetFullPath(descriptionFile))!;
        var clips = Directory.EnumerateFiles(Path.Combine(home, root.GetProperty("clips").GetString()!), "*.json").Order(StringComparer.Ordinal)
            .AsParallel().AsOrdered().Select(LoadClip).OfType<Clip>().ToArray();
        int unseen = root.GetProperty("unseen").GetInt32();
        if (clips.Length <= unseen) throw new InvalidDataException($"There are {clips.Length} clips, of which {unseen} are kept apart: nothing is left to practise with.");
        return new()
        {
            Unseen = clips[..unseen],
            Practice = clips[unseen..],
            Recordings = root.TryGetProperty("recordings", out var r) && r.GetString() is { } folder
                ? Directory.EnumerateFiles(Path.Combine(home, folder), "*.wav").Order(StringComparer.Ordinal).Select(LoadRecording).ToArray()
                : [],
        };
    }

    /// <summary>Null for a clip whose sound is not there (yet).</summary>
    private static Clip? LoadClip(string file)
    {
        var sound = new FileInfo(Path.ChangeExtension(file, ".pcm"));
        if (!sound.Exists || sound.Length == 0) return null;
        using var document = JsonDocument.Parse(File.ReadAllBytes(file));
        var parts = document.RootElement.EnumerateArray().Select(p => new ClipPart(p.GetProperty("family").GetInt32(), p.GetProperty("role").GetString()!,
            p.GetProperty("notes").EnumerateArray().Select(n => new ClipNote(n[0].GetInt32(), n[1].GetSingle(), n[2].GetSingle())).ToArray())).ToArray();
        long samples = parts.Length == 0 ? 0 : sound.Length / 2 / parts.Length;
        if (samples <= SoundPicture.Window || samples * 2 * parts.Length != sound.Length) throw new InvalidDataException($"{sound.FullName} does not hold {parts.Length} instruments of equal length.");
        return new(Path.GetFileNameWithoutExtension(file), sound.FullName, parts, (int)samples);
    }

    private static TestRecording LoadRecording(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.ChangeExtension(file, ".json")));
        var notes = document.RootElement.EnumerateArray().Select(n => new Note(n[0].GetDouble(), n[1].GetDouble(), 0, 1)).ToArray();
        return new(Path.GetFileNameWithoutExtension(file), ReadWave(File.ReadAllBytes(file)), NoteScore.Once(notes));
    }

    /// <summary>16 bits and the rate of the network; more channels are averaged.</summary>
    internal static float[] ReadWave(ReadOnlySpan<byte> file)
    {
        if (file.Length < 12 || !file[..4].SequenceEqual("RIFF"u8) || !file[8..12].SequenceEqual("WAVE"u8)) throw new InvalidDataException("This is not a WAV file.");
        int channels = 0;
        for (int at = 12; at + 8 <= file.Length;)
        {
            var name = file.Slice(at, 4);
            int length = BinaryPrimitives.ReadInt32LittleEndian(file[(at + 4)..]);
            var chunk = file.Slice(at + 8, Math.Min(length, file.Length - at - 8));
            if (name.SequenceEqual("fmt "u8))
            {
                channels = BinaryPrimitives.ReadInt16LittleEndian(chunk[2..]);
                int rate = BinaryPrimitives.ReadInt32LittleEndian(chunk[4..]), bits = BinaryPrimitives.ReadInt16LittleEndian(chunk[14..]);
                if (rate != SoundPicture.Rate || bits != 16) throw new InvalidDataException($"The WAV file has {bits} bits at {rate} Hz; it must have 16 at {SoundPicture.Rate}.");
            }
            else if (name.SequenceEqual("data"u8) && channels > 0)
            {
                var sound = new float[chunk.Length / 2 / channels];
                for (int i = 0; i < sound.Length; i++)
                {
                    int sum = 0;
                    for (int c = 0; c < channels; c++) sum += BinaryPrimitives.ReadInt16LittleEndian(chunk[((i * channels + c) * 2)..]);
                    sound[i] = sum / (32768f * channels);
                }
                return sound;
            }
            at += 8 + length + (length & 1);
        }
        throw new InvalidDataException("The WAV file has no sound.");
    }
}
