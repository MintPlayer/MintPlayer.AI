using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using MintPlayer.AI.ReinforcementLearning.Core.Checkpoints;
using MintPlayer.AI.ReinforcementLearning.Core.Random;
using MintPlayer.AI.ReinforcementLearning.Core.Training;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;
using MintPlayer.NoteHearing;

namespace MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;

/// <summary>Settings of a <see cref="NotesCampaign"/>.</summary>
public sealed record NotesOptions
{
    /// <summary>The description of the practice clips, see <see cref="NoteClips"/>.</summary>
    public required string Clips { get; init; }
    /// <summary>The weights of Basic Pitch, for the tone filters of <see cref="SoundPicture"/>.</summary>
    public required string Filters { get; init; }
    /// <summary>Where each save also puts the network to use, with the running average of its weights; null for nowhere.</summary>
    public string? OnnxFile { get; init; }
    /// <summary>An ONNX file to take the first weights from, when there is no checkpoint to continue.</summary>
    public string? StartFrom { get; init; }
    public ulong Seed { get; init; } = 1;
    public int Batch { get; init; } = 16;
    /// <summary>Windows at once when it listens to recordings.</summary>
    public int ListenBatch { get; init; } = 8;
    /// <summary>Training ends here; the learning rate goes down towards it, so a run that continues must keep it.</summary>
    public int Steps { get; init; } = 25_000;
    public float LearningRate { get; init; } = 2e-3f;
    public NoteNetShape Shape { get; init; } = new();
    /// <summary>Threads that make examples; one is left for the device.</summary>
    public int Threads { get; init; } = Math.Max(1, System.Environment.ProcessorCount - 1);
}

/// <summary>
/// Teaches a <see cref="NoteNet"/> to hear notes (PLAN M76, <c>--game notes</c>): with labels instead of rewards, but on
/// the same runner as the games. Its score is that of whole recordings, from sound to notes: the settings are chosen on
/// clips that it never practised with, and then used as they are on music of others.
/// </summary>
public sealed class NotesCampaign : ITrainingCampaign
{
    private const string StateId = "notenet";
    private const int WarmUp = 500;

    private readonly NotesOptions _options;
    private readonly IlgpuBackend _backend;
    private readonly NoteClips _clips;
    private readonly SoundPicture _picture;
    private readonly DeviceGraphTrainer _trainer;
    private readonly DeviceGraphForward _forward;
    private readonly IReadOnlyList<float[]> _unseen;
    private readonly IReadOnlyList<IReadOnlyList<Note>> _unseenNotes;
    private readonly Stopwatch _training = new(), _waiting = new();
    private NoteBatchQueue? _batches;
    private double _loss;
    private int _losses;
    private bool _disposed;

    /// <param name="backend">Disposed together with the campaign.</param>
    public NotesCampaign(NotesOptions options, IlgpuBackend backend)
    {
        (_options, _backend) = (options, backend);
        _clips = NoteClips.Load(options.Clips);
        _picture = new SoundPicture(MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(options.Filters)).ToArray());
        Network = new NoteNet(options.Shape, new Xoshiro256StarStar(options.Seed));
        var (loss, inputs) = NoteNetTraining.Record(Network);
        _trainer = new DeviceGraphTrainer(backend, loss, inputs, Network.Parameters(), Network.Buffers(), options.Batch, new(ClipNorm: 1f, AverageDecay: 0.999f));
        var (output, input) = NoteNetTraining.RecordUse(Network);
        _forward = _trainer.CreateForward(output, input, options.ListenBatch, average: true);
        _unseen = _clips.Unseen.Select(Together).ToArray();
        _unseenNotes = _clips.Unseen.Select(c => NoteScore.Once(c.Parts.Where(p => p.Family >= 0).SelectMany(p => p.Notes).Select(n => new Note(n.Key, n.Start, n.End, 1)).ToArray())).ToArray();
    }

    public string Environment => "notes";
    public NoteNet Network { get; }
    public bool IsComplete => _trainer.StepCount >= _options.Steps;

    public bool Resume(IModelStore store)
    {
        using var stream = store.TryOpenRead(Environment, StateId);
        if (stream is null)
        {
            if (_options.StartFrom is null) return false;
            using var file = File.OpenRead(_options.StartFrom);
            NoteNetTraining.Onnx(Network).Read(file);
            _trainer.CopyFromNetwork();
            return false;
        }
        using var reader = new BinaryReader(stream);
        _trainer.Import(NetworkTrainingState.Read(reader));
        return true;
    }

    public long TrainChunk()
    {
        _batches ??= new NoteBatchQueue(new NoteExamples(_clips.Practice, _picture), _options.Batch, _options.Seed, _trainer.StepCount, _options.Threads);
        for (int i = 0; i < 20 && !IsComplete; i++)
        {
            _training.Start();
            _waiting.Start();
            var batch = _batches.Next();
            _waiting.Stop();
            float loss = _trainer.Step([batch.Pictures, batch.Targets, batch.Weights], RateAt(_options, _trainer.StepCount));
            _training.Stop();
            if (!float.IsFinite(loss)) throw new InvalidOperationException($"The loss is {loss} at step {_trainer.StepCount}. The last checkpoint is still good.");
            _loss += loss;
            _losses++;
        }
        return _trainer.StepCount;
    }

    /// <summary>Up in the first steps, and then down along a cosine.</summary>
    internal static float RateAt(NotesOptions options, int step)
        => (float)(options.LearningRate * Math.Min(1.0, (step + 1.0) / WarmUp) * (0.5 + 0.5 * Math.Cos(Math.PI * Math.Min(1.0, (double)step / options.Steps))) + 1e-5);

    public CampaignEval Evaluate()
    {
        double loss = _losses == 0 ? double.NaN : _loss / _losses, ms = _losses == 0 ? double.NaN : _training.Elapsed.TotalMilliseconds / _losses;
        double waiting = _losses == 0 ? double.NaN : 100 * _waiting.Elapsed / _training.Elapsed;
        (_loss, _losses) = (0, 0);
        _training.Reset();
        _waiting.Reset();
        var metrics = new List<CampaignMetric> { new("step", _trainer.StepCount, "0"), new("loss", loss, "F4"), new("ms_per_step", ms, "F0"), new("waiting_percent", waiting, "F0") };
        var text = string.Create(CultureInfo.InvariantCulture, $"step {_trainer.StepCount}, loss {loss:F4}, {ms:F0} ms per step ({waiting:F0}% waiting for examples)");
        if (_trainer.StepCount > 0)
        {
            var listener = new NoteListener(_picture, _forward.Run, _options.ListenBatch);
            var unseen = listener.Listen(_unseen);
            var settings = NoteListener.Choose(unseen, _unseenNotes);
            Add("unseen", unseen, _unseenNotes);
            if (_clips.Recordings.Count > 0) Add("recordings", listener.Listen([.. _clips.Recordings.Select(r => r.Sound)]), [.. _clips.Recordings.Select(r => r.Notes)]);
            metrics.Add(new("onset", settings.Onset, "F1"));
            metrics.Add(new("frame", settings.Frame, "F1"));

            void Add(string name, IReadOnlyList<Heard> heard, IReadOnlyList<IReadOnlyList<Note>> truth)
            {
                foreach (int tolerance in new[] { 50, 100 })
                {
                    var score = NoteListener.Score(heard, truth, settings, tolerance / 1000.0);
                    metrics.Add(new($"{name}_f_{tolerance}ms", score.F, "F1"));
                    text += string.Create(CultureInfo.InvariantCulture, $", {name} {tolerance} ms {score.Found:F0}/{score.Precise:F0}={score.F:F1}");
                }
            }
        }
        return new(metrics, text);
    }

    /// <summary>The checkpoint is to go on training, the ONNX file to use the network elsewhere. Both know their step.</summary>
    public void Checkpoint(IModelStore store)
    {
        store.Save(Environment, StateId, stream =>
        {
            using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true);
            _trainer.Export().Write(writer);
        });
        if (_options.OnnxFile is null || _trainer.StepCount == 0) return;
        _trainer.CopyToNetwork(average: true);
        string unfinished = _options.OnnxFile + ".tmp";
        using (var stream = File.Create(unfinished))
            NoteNetTraining.Onnx(Network).Write(stream, "notes", new Dictionary<string, string> { ["step"] = _trainer.StepCount.ToString(CultureInfo.InvariantCulture) });
        File.Move(unfinished, _options.OnnxFile, overwrite: true);
    }

    /// <summary>All instruments of a clip, as loud as fits.</summary>
    private static float[] Together(Clip clip)
    {
        float[] mix = new float[clip.Samples], part = new float[clip.Samples];
        for (int p = 0; p < clip.Parts.Length; p++)
        {
            clip.Read(p, 0, part);
            for (int i = 0; i < mix.Length; i++) mix[i] += part[i];
        }
        float loudest = mix.Max(Math.Abs) + 1e-6f;
        for (int i = 0; i < mix.Length; i++) mix[i] /= loudest;
        return mix;
    }

    /// <summary>The runner does this, and then the container that made the campaign.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _batches?.Dispose();
        _forward.Dispose();
        _trainer.Dispose();
        _backend.Dispose();
    }
}
