# Handover: `MintPlayer.NoteHearing` moves to MintPlayer.Spark

For whoever does this in MintPlayer.Spark. Everything needed is here and in `src/MintPlayer.NoteHearing/` of
MintPlayer.AI. It is M76.10 of `CONV_GRAPH_TRAINER_PRD.md` (decision D6): the code was written here first, and is checked;
it belongs next to the app.

## What it is

What a program needs around a network that hears notes, written once in Polyglot for .NET and the browser:

| File | Content | Replaces in Spark |
|---|---|---|
| `pg/front.pg` | `Front`: 43,844 samples → the picture for our own network, [8 harmonics, 172 frames, 264 tones] | nothing yet; `net.ts` keeps its own for Basic Pitch |
| `pg/notes.pg` | `Windows`, `NoteFinder`, `Score`, `Order` | `listen.ts` (windows), `notes.ts` (`notesOf`); the score is that of the trial script `score.ts` |
| `NoteHearing.cs` | The public C# API: `SoundPicture`, `Recording`, `NoteScore`. The generated code is internal | |

**`Front` is not the front of `net.ts`.** Both use the tone filters of Basic Pitch, but ours measures against the loudest
tone (80 dB below it is silence, then `(dB + 40) / 20`), where Basic Pitch scales between the softest and the loudest.
A network must get the picture that it was trained with. `net.ts` also puts the tone and the tuning right first
(`toneOf`, `tuningOf`); our network was trained without that.

## Steps

1. Copy `src/MintPlayer.NoteHearing/` to `libs/music/note-hearing/MintPlayer.NoteHearing/`, set up like
   `libs/music/mp3`: package metadata in the `.csproj`, `PolyglotTargets` = `csharp`, the `output` in `pgconfig.json` to
   `../src/generated/%(RecursiveDir)%(Filename)`, a `project.json` with the `generate` target, and the project in
   `MintPlayer.Spark.slnx`. **Target `net10.0`** (also or only): MintPlayer.AI is on .NET 10, and a package for
   `net11.0` alone cannot be used there.
2. Copy the tests from `tests/MintPlayer.AI.ReinforcementLearning.Tests/`: `NoteHearingTests.cs`, `note_hearing_check.mjs`,
   `Fixtures/sound_picture_golden.json`, `Fixtures/notes_golden.json`, and the generators
   `tools/generate_note_hearing_goldens.py` and `tools/generate_note_goldens.mjs`.
3. `NOTICE.md` goes along: the filters and the way of finding notes are after Basic Pitch (Apache 2.0). The numbers of
   the filters are not in the package; whoever uses `SoundPicture` brings `basic-pitch.bin` with its licence.
4. Publish `MintPlayer.NoteHearing`.
5. In MintPlayer.AI, on branch `m76-conv-ops-graph-trainer`: replace the two project references (Campaigns and Tests) by the
   package, delete `src/MintPlayer.NoteHearing/`, its tests and fixtures, its line in `.gitignore` and in the solution.
   `NotesCampaignTests` uses `NoteHearingTests.Filters()`; keep that one method there.

## In the app, when our own network replaces Basic Pitch

- The network is `notenet.onnx`: input `input` [batch, 8, 172, 264], output `output` [batch, 14, 172, 88], logits. It has
  only `Conv`, `BatchNormalization`, `Add` and `Relu`. Its metadata has `step`.
- Of the 14 outputs, 0 is "a note begins" and 7 is "a note sounds", for all instruments together. 1 to 6 and 8 to 13 are
  the same for bass, keys, guitar, strings and organ, voice and winds, lead.
- Take a sigmoid, keep frames 15 to 156 of each window, and give both to `NoteFinder.find` with the settings that the
  training reports.

## Checked

In C# and in TypeScript, against the same fixtures: the picture against PyTorch (within 0.002), the notes and the score
against today's `notes.ts` and the trial script. With the network that PyTorch trained, the whole chain in C# gives the
scores of the Python and TypeScript scripts in every digit.
