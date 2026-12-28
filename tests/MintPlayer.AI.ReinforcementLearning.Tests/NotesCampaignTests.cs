using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;
using MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.NoteHearing;

namespace MintPlayer.AI.ReinforcementLearning.Tests;

/// <summary>The practice material of the note network, and its campaign from clips to a file for the browser.</summary>
public sealed class NotesCampaignTests : IDisposable
{
    private const int Samples = SoundPicture.Rate * 3;
    private readonly string _folder = Directory.CreateTempSubdirectory("notes").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    /// <summary>Three clips of a tone and a drum, a recording, and their description.</summary>
    private string MakeSet(object? description = null)
    {
        string clips = Directory.CreateDirectory(Path.Combine(_folder, "clips")).FullName, recordings = Directory.CreateDirectory(Path.Combine(_folder, "recordings")).FullName;
        for (int c = 0; c < 3; c++)
        {
            int key = 60 + 4 * c;
            var tone = Enumerable.Range(0, Samples).Select(i => (short)(9000 * Math.Sin(2 * Math.PI * 440 * Math.Pow(2, (key - 69) / 12.0) * i / SoundPicture.Rate) * (i % 11025 < 8000 ? 1 : 0))).ToArray();
            var notes = Enumerable.Range(0, 6).Select(n => new[] { key, n * 0.5, n * 0.5 + 0.36, 80 }).ToArray();
            File.WriteAllBytes(Path.Combine(clips, $"{c}.pcm"), [.. MemoryMarshal.AsBytes(tone.AsSpan()), .. MemoryMarshal.AsBytes(tone.Reverse().ToArray().AsSpan())]);
            File.WriteAllText(Path.Combine(clips, $"{c}.json"), JsonSerializer.Serialize(new object[] { new { role = "melody", family = 4, notes }, new { role = "drums", family = -1, notes = new[] { new[] { 36.0, 0, 1, 90 } } } }));
            if (c > 0) continue;
            File.WriteAllBytes(Path.Combine(recordings, "song.wav"), Wave(tone, channels: 1));
            File.WriteAllText(Path.Combine(recordings, "song.json"), JsonSerializer.Serialize(notes.Select(n => new[] { n[0], n[1] })));
        }
        File.WriteAllText(Path.Combine(clips, "unfinished.json"), "[]"); // its sound is not there yet
        string file = Path.Combine(_folder, "clips.json");
        File.WriteAllText(file, JsonSerializer.Serialize(description ?? new { format = "mintplayer-note-clips", version = 1, rate = 22050, clips = "clips", unseen = 1, recordings = "recordings" }));
        return file;
    }

    private static byte[] Wave(short[] sound, short channels, int rate = 22050)
    {
        var header = new byte[44];
        "RIFF"u8.CopyTo(header);
        "WAVEfmt "u8.CopyTo(header.AsSpan(8));
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(16), 16);
        BinaryPrimitives.WriteInt16LittleEndian(header.AsSpan(20), 1);
        BinaryPrimitives.WriteInt16LittleEndian(header.AsSpan(22), channels);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(24), rate);
        BinaryPrimitives.WriteInt16LittleEndian(header.AsSpan(34), 16);
        "data"u8.CopyTo(header.AsSpan(36));
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(40), sound.Length * 2);
        return [.. header, .. MemoryMarshal.AsBytes(sound.AsSpan())];
    }

    [Fact]
    public void Reads_a_described_set_and_refuses_another_version()
    {
        var set = NoteClips.Load(MakeSet());
        Assert.Equal(["0", "|", "1", "2"], [.. set.Unseen.Select(c => c.Name), "|", .. set.Practice.Select(c => c.Name)]);
        Assert.Equal((2, Samples, 4, -1), (set.Practice[0].Parts.Length, set.Practice[0].Samples, set.Practice[0].Parts[0].Family, set.Practice[0].Parts[1].Family));
        Assert.Equal((Samples, 6), (set.Recordings.Single().Sound.Length, set.Recordings.Single().Notes.Count));
        float[] tone = new float[100], drum = new float[100];
        set.Unseen[0].Read(0, 1000, tone);
        set.Unseen[0].Read(1, Samples - 1100, drum);
        Assert.Equal(set.Recordings[0].Sound[1000..1100], tone);
        Assert.Equal(tone.Reverse(), drum);

        object With(string format = "mintplayer-note-clips", int version = 1, int rate = 22050, int unseen = 1) => new { format, version, rate, clips = "clips", unseen };
        Assert.Contains("version 2", Assert.Throws<InvalidDataException>(() => NoteClips.Load(MakeSet(With(version: 2)))).Message);
        Assert.Throws<InvalidDataException>(() => NoteClips.Load(MakeSet(With(format: "other"))));
        Assert.Throws<InvalidDataException>(() => NoteClips.Load(MakeSet(With(rate: 44100))));
        Assert.Throws<InvalidDataException>(() => NoteClips.Load(MakeSet(With(unseen: 3))));
    }

    [Fact]
    public void Reads_waves_and_refuses_other_rates()
    {
        Assert.Equal([0.5f, -0.25f], NoteClips.ReadWave(Wave([16384, 16384, -16384, 0], channels: 2)));
        Assert.Throws<InvalidDataException>(() => NoteClips.ReadWave(Wave([1, 2], 1, rate: 44100)));
        Assert.Throws<InvalidDataException>(() => NoteClips.ReadWave(new byte[60]));
    }

    [Fact]
    public void Targets_lie_where_the_notes_are()
    {
        const int voice = SoundPicture.Frames * Recording.Keys;
        const double frame = 256 / 22050.0;
        var targets = new float[NoteNetShape.Outputs * voice];
        // Key 60 from frame 10 up to 20 after the start; key 62 began before it; drums; a note that is over.
        NoteExamples.AddTargets([new(2, "chords", [new(60, (float)(1 + 10 * frame), (float)(1 + 20 * frame)), new(62, 0.5f, (float)(1 + 5 * frame)), new(70, 0, 0.9f)]), new(-1, "drums", [new(50, 1, 2)])], 1, targets);
        float At(int output, int f, int key) => targets[(output * SoundPicture.Frames + f) * Recording.Keys + key - 21];
        foreach (int family in new[] { 0, 3 }) // all together, and family 2
        {
            Assert.Equal([0, 0.5f, 1, 1, 0.5f, 0], Enumerable.Range(8, 6).Select(f => At(family, f, 60)));
            Assert.Equal(Enumerable.Range(0, 172).Select(f => f is >= 10 and < 20 ? 1f : 0f), Enumerable.Range(0, 172).Select(f => At(7 + family, f, 60)));
            Assert.Equal(Enumerable.Range(0, 172).Select(f => f < 5 ? 1f : 0f), Enumerable.Range(0, 172).Select(f => At(7 + family, f, 62)));
            Assert.Equal(0, At(family, 0, 62));
        }
        Assert.Equal(2 * (3f + 15f), targets.Sum());

        var weights = new float[targets.Length];
        NoteExamples.Weigh(targets, weights);
        float Weight(int output, int f, int key) => weights[(output * SoundPicture.Frames + f) * Recording.Keys + key - 21];
        Assert.Equal((280f, 154f, 28f, 70f, 7f), (Weight(0, 10, 60), Weight(0, 9, 60), Weight(0, 0, 21), Weight(3, 10, 60), Weight(3, 0, 21)));
        Assert.Equal((140f, 28f, 35f, 7f), (Weight(7, 10, 60), Weight(7, 0, 21), Weight(10, 10, 60), Weight(10, 0, 21)));
    }

    [Fact]
    public void An_echo_is_the_sum_of_what_came_before()
    {
        var random = new System.Random(1);
        var sound = Enumerable.Range(0, 300).Select(_ => random.NextSingle() - 0.5f).ToArray();
        var echo = Enumerable.Range(0, 90).Select(_ => random.NextDouble() - 0.5).ToArray();
        var expected = Enumerable.Range(0, 300).Select(i => (float)Enumerable.Range(0, Math.Min(90, i + 1)).Sum(k => echo[k] * sound[i - k])).ToArray();
        ConvGoldenTests.Close(expected, NoteExamples.Convolve(sound, echo), 1e-5, "echo");
    }

    [Fact]
    public void A_step_always_has_the_same_examples()
    {
        var examples = new NoteExamples(NoteClips.Load(MakeSet()).Practice, new SoundPicture(NoteHearingTests.Filters()));
        NoteBatchQueue Queue(long from) => new(examples, batch: 2, seed: 5, from, threads: 2, ahead: 2);
        static NoteBatch Copy(NoteBatch b) => new([.. b.Pictures], [.. b.Targets], [.. b.Weights]);
        using var queue = Queue(0);
        var steps = Enumerable.Range(0, 4).Select(_ => Copy(queue.Next())).ToArray();
        using var later = Queue(3);
        var continued = later.Next();
        Assert.Equal(steps[3].Pictures, continued.Pictures);
        Assert.Equal(steps[3].Targets, continued.Targets);
        Assert.Equal(steps[3].Weights, continued.Weights);
        Assert.NotEqual(steps[0].Pictures, steps[1].Pictures);
        Assert.NotEqual(steps[0].Pictures[..SoundPicture.Size], steps[0].Pictures[SoundPicture.Size..]);
        Assert.All(steps, s => Assert.True(s.Pictures.All(v => v is >= -2.0001f and <= 2.0001f) && s.Targets.Any(t => t == 1f)));
    }

    [Fact]
    public void Trains_saves_continues_and_exports()
    {
        string filters = Path.Combine(_folder, "filters.bin"), onnx = Path.Combine(_folder, "net.onnx");
        File.WriteAllBytes(filters, MemoryMarshal.AsBytes(NoteHearingTests.Filters().AsSpan()).ToArray());
        var options = new NotesOptions { Clips = MakeSet(), Filters = filters, Batch = 1, ListenBatch = 1, Steps = 2, Shape = new(Channels: 2, First: 1, Depth: 1, Wide1: 3), OnnxFile = onnx, Threads = 2 };
        NotesCampaign Campaign(NotesOptions o) => new(o, new IlgpuBackend(preferCpu: true));
        var store = new FileModelStore(Path.Combine(_folder, "store"));

        float[] trained;
        using (var campaign = Campaign(options))
        {
            Assert.False(campaign.Resume(store));
            Assert.Equal(2, campaign.TrainChunk());
            Assert.True(campaign.IsComplete);
            var metrics = campaign.Evaluate().Metrics.ToDictionary(m => m.Name, m => m.Value);
            Assert.Equal(2, metrics["step"]);
            Assert.True(double.IsFinite(metrics["loss"]));
            Assert.Contains("recordings_f_50ms", metrics.Keys);
            campaign.Checkpoint(store);
            trained = [.. campaign.Network.Parameters().SelectMany(p => p.Data)];
            campaign.Dispose(); // the runner does this, and the container again
        }
        using (var continued = Campaign(options))
        {
            Assert.True(continued.Resume(store));
            Assert.True(continued.IsComplete);
        }
        // Another run may begin with the network of this one.
        using var other = Campaign(options with { StartFrom = onnx, Seed = 9 });
        Assert.False(other.Resume(new FileModelStore(Path.Combine(_folder, "empty"))));
        Assert.Equal(trained, other.Network.Parameters().SelectMany(p => p.Data));
    }

    [Fact]
    public void The_learning_rate_goes_up_and_then_down()
    {
        var options = new NotesOptions { Clips = "", Filters = "", Steps = 10_000, LearningRate = 2e-3f };
        Assert.Equal(1.4e-5f, NotesCampaign.RateAt(options, 0), 7);
        Assert.Equal(2e-3f, NotesCampaign.RateAt(options, 500), 4);
        Assert.Equal(1.01e-3f, NotesCampaign.RateAt(options, 5_000), 5);
        Assert.Equal(1e-5f, NotesCampaign.RateAt(options, 10_000), 7);
    }
}
