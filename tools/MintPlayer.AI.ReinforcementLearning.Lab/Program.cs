// MintPlayer.AI.ReinforcementLearning.Lab — long-running training-campaign launcher.
// Each `--game` dispatches to its ITrainingCampaign on the shared CampaignRunner (PLAN M25);
// the runner owns the loop/resume/eval cadence/checkpointing, the per-game *Lab files own the flags.
//
// Usage: MintPlayer.AI.ReinforcementLearning.Lab [--game rushhour|snake|suika|cube|cube-policy|cube-davi|connect4|chess|draughts|notes]
//                                                [--hours H] [--data DIR] [--seed S] [--lr LR] [--eval-only]
//                                                [--viz [port]] ...
// Default game: rushhour (the original Kociemba-free BFS-oracle imitation campaign, PLAN M16).

// Unbuffered stdout. When the Lab's output is REDIRECTED (`> run.log`, nohup, a CI step, an agent harness)
// .NET block-buffers it, so a live run can look completely silent for many minutes. That is not cosmetic: a
// run was once declared dead from an empty log, relaunched over the top of the live one, and the two
// processes silently interleaved their CSV and checkpoints. TrainingDirectoryLock now refuses the second
// run, but the misdiagnosis it came from is worth removing at the source rather than documenting.
// Progress appears as it happens; the cost is a flush per eval line, i.e. nothing on a 10-minute cadence.
Console.SetOut(new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true });
Console.SetError(new StreamWriter(Console.OpenStandardError()) { AutoFlush = true });

// The Lab is a development tool: default to the Development environment (unless the operator set one) so the
// `--viz` live network viewer — gated to Development on purpose — works out of the box. Set
// DOTNET_ENVIRONMENT=Production to run without ever exposing the viewer socket.
if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("DOTNET_ENVIRONMENT"))
    && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("ASPNETCORE_ENVIRONMENT")))
    Environment.SetEnvironmentVariable("DOTNET_ENVIRONMENT", "Development");

for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--game" && i + 1 < args.Length)
    {
        string game = args[i + 1];
        if (game.Equals("cube-davi", StringComparison.OrdinalIgnoreCase)) { CubeDaviLab.Run(args); return; }
        if (game.Equals("cube-policy", StringComparison.OrdinalIgnoreCase)) { CubePolicyLab.Run(args); return; }
        if (game.Equals("cube", StringComparison.OrdinalIgnoreCase)) { CubeLab.Run(args); return; }
        if (game.Equals("rushhour", StringComparison.OrdinalIgnoreCase)) { RushHourLab.Run(args); return; }
        if (game.Equals("blockdude", StringComparison.OrdinalIgnoreCase)) { BlockDudeLab.Run(args); return; }
        if (game.Equals("snake", StringComparison.OrdinalIgnoreCase)) { SnakeLab.Run(args); return; }
        if (game.Equals("suika", StringComparison.OrdinalIgnoreCase)
            || game.Equals("fruitcake", StringComparison.OrdinalIgnoreCase)) { SuikaLab.Run(args); return; } // fruitcake = pre-rename alias
        if (game.Equals("crazyfruits", StringComparison.OrdinalIgnoreCase)) { CrazyFruitsLab.Run(args); return; }
        if (game.Equals("tetris", StringComparison.OrdinalIgnoreCase)) { TetrisLab.Run(args); return; }
        if (game.Equals("connect4", StringComparison.OrdinalIgnoreCase)) { Connect4Lab.Run(args); return; }
        if (game.Equals("chess", StringComparison.OrdinalIgnoreCase)) { ChessLab.Run(args); return; }
        if (game.Equals("notes", StringComparison.OrdinalIgnoreCase)) { NotesLab.Run(args); return; }
        if (game.Equals("draughts", StringComparison.OrdinalIgnoreCase)
            || game.Equals("checkers", StringComparison.OrdinalIgnoreCase)) { DraughtsLab.Run(args); return; }
    }
}

RushHourLab.Run(args);
