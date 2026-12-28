// What the note finder of MintPlayer.Spark (libs/music/transcribe/src/notes.ts) makes of made-up network answers, and how the
// score counts them, for the tests of src/MintPlayer.NoteHearing:
//
//   node tools/generate_note_goldens.mjs <folder of MintPlayer.Spark>
//
// Both sides make the answers with `answers` below; it uses only operations that are exact in every language.
import { writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

registerHooks({ resolve: (name, context, next) => next(name.startsWith('.') && !/\.\w+$/.test(name) ? name + '.ts' : name, context) });
const spark = process.argv[2];
if (!spark) throw new Error('Give the folder of MintPlayer.Spark.');
const { notesOf } = await import(pathToFileURL(join(spark, 'libs/music/transcribe/src/notes.ts')).href);

// Notes at random places that fade, over a floor of noise.
function answers(frames, seed) {
  let state = seed;
  const next = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const notes = new Float32Array(frames * 88), onsets = new Float32Array(frames * 88);
  for (let i = 0; i < notes.length; i++) { notes[i] = next() * 0.3; onsets[i] = next() * 0.2; }
  for (let n = 0; n < frames; n++) {
    const k = Math.floor(next() * 88), from = Math.floor(next() * frames), length = 3 + Math.floor(next() * 40), level = 0.4 + next() * 0.6, clear = next();
    for (let f = from; f < Math.min(frames, from + length); f++) notes[f * 88 + k] = Math.max(notes[f * 88 + k], level * (1 - (f - from) / (2 * length)));
    if (clear < 0.7) { onsets[from * 88 + k] = level; if (from + 1 < frames) onsets[(from + 1) * 88 + k] = level * 0.8; }
  }
  return { frames, notes, onsets };
}

// As in the script that scored the networks trained in Python.
const hits = (truth, heard, tolerance) => {
  const free = new Set(heard.keys());
  let n = 0;
  for (const t of [...truth].sort((x, y) => x.from - y.from)) {
    let [k, d] = [-1, tolerance];
    for (const i of free) { const e = Math.abs(heard[i].from - t.from); if (Math.abs(heard[i].key - t.key) <= 0.6 && e <= d) [k, d] = [i, e]; }
    if (k >= 0) { free.delete(k); n++; }
  }
  return n;
};
const once = (l) => [...l].sort((x, y) => x.key - y.key || x.from - y.from).filter((n, i, all) => i === 0 || all[i - 1].key !== n.key || n.from - all[i - 1].from > 0.05);

const cases = [];
for (const [frames, seed, onset, frame, shortest] of [[150, 1, 0.5, 0.4, 5], [400, 2, 0.7, 0.5, 3], [400, 3, 0.6, 0.4, 5], [13, 4, 0.4, 0.3, 3], [600, 5, 0.9, 0.7, 3]]) {
  const answer = answers(frames, seed);
  const found = notesOf(answer, { onset, frame, shortest });
  // Something else to compare with: what a milder setting finds, sung a little beside the key and moved in time.
  const truth = notesOf(answer, { onset: 0.4, frame: 0.3, shortest: 3 }).map((n, i) => ({ key: n.key + ((i % 5) - 2) * 0.3, from: n.from + ((i % 7) - 3) * 0.03 }));
  const double = [...found, ...found.map((n, i) => ({ ...n, from: n.from + (i % 3) * 0.04 }))];
  cases.push({ frames, seed, onset, frame, shortest, notes: found.map((n) => [n.key, n.from, n.to, n.level]), truth: truth.map((n) => [n.key, n.from]), hits: [0.05, 0.1].map((t) => hits(truth, found, t)), once: once(double).map((n) => [n.key, n.from]) });
  console.log(frames, 'frames:', found.length, 'notes,', truth.length, 'true, right', cases.at(-1).hits.join('/'), ', once', cases.at(-1).once.length, 'of', double.length);
}
writeFileSync(new URL('../tests/MintPlayer.AI.ReinforcementLearning.Tests/Fixtures/notes_golden.json', import.meta.url), JSON.stringify(cases) + '\n');
