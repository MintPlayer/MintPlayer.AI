using Microsoft.Extensions.DependencyInjection;
using MintPlayer.AI.ReinforcementLearning.Campaigns.Notes;
using MintPlayer.AI.ReinforcementLearning.Core.Training;
using MintPlayer.AI.ReinforcementLearning.Ilgpu;

/// <summary>
/// `--game notes` entry point: teaches the note network of Mintbeats (PLAN M76) on the graphics card.
/// <c>--clips</c> is the description of the practice clips (see <see cref="NoteClips"/>), <c>--filters</c> the weights
/// of Basic Pitch. Stop it when you like: the same command continues at the last checkpoint. Each save also writes
/// <c>notenet.onnx</c>, for Python and the browser; <c>--from</c> starts from such a file.
/// </summary>
internal static class NotesLab
{
    public static void Run(string[] args)
    {
        var options = Parse(new CliArgs(args), out double hours, out string dataDir, out bool evalOnly);
        LabHost.Run(args, dataDir, hours, evalOnly, useGpu: false,
            services => services.AddSingleton<ITrainingCampaign>(_ =>
            {
                var backend = new IlgpuBackend();
                Console.WriteLine($"training on {backend.AcceleratorName}{(backend.IsGpu ? "" : ", which is not a graphics card: this will take months")}");
                return new NotesCampaign(options, backend);
            }),
            CampaignCli.ConsoleAndCsv(Path.Combine(dataDir, "logs", "notes.csv")),
            firstEvalMinutes: new CliArgs(args).Dbl("--first-eval", 2), evalEveryMinutes: new CliArgs(args).Dbl("--eval-every", 10));
    }

    internal static NotesOptions Parse(CliArgs a, out double hours, out string dataDir, out bool evalOnly)
    {
        hours = a.Dbl("--hours", 9);
        dataDir = a.Str("--data", Path.Combine("data", "notes"));
        evalOnly = a.Has("--eval-only");
        return new NotesOptions
        {
            Clips = a.Str("--clips", Path.Combine(dataDir, "clips.json")),
            Filters = a.Str("--filters", Path.Combine(dataDir, "basic-pitch.bin")),
            OnnxFile = Path.Combine(dataDir, "notenet.onnx"),
            StartFrom = a.Str("--from", "") is { Length: > 0 } file ? file : null,
            Seed = a.ULong("--seed", 1),
            Batch = a.Int("--batch", 16),
            Steps = a.Int("--steps", 25_000),
            LearningRate = a.Flt("--lr", 2e-3f),
        };
    }
}
