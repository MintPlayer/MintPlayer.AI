// The TypeScript that Polyglot makes of src/MintPlayer.NoteHearing against the same fixtures as the C#. NoteHearingTests runs it:
//   node note_hearing_check.mjs <folder of the generated TypeScript> <folder of the fixtures>
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [generated, fixtures] = process.argv.slice(2);
const load = (name) => import(pathToFileURL(join(resolve(generated), name)).href);
const golden = (name) => JSON.parse(readFileSync(join(fixtures, name), 'utf8'));
const { Front } = await load('front.ts');
const { NoteFinder, Score } = await load('notes.ts');
const fail = (text) => { console.error(text); process.exit(1); };
const near = (a, b, most, what) => { if (a.length !== b.length) fail(`${what}: ${a.length} instead of ${b.length}`); a.forEach((v, i) => { if (!(Math.abs(v - b[i]) <= most)) fail(`${what} ${i}: ${v} instead of ${b[i]}`); }); };

const f32 = Math.fround, range = (n, f) => Array.from({ length: n }, (_, i) => f32(f(i)));
const hann = (i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 256), turn = (i) => 2 * Math.PI * Math.floor(i / 36) * (0.12 + 0.0065 * (i % 36));
const weights = [
  ...range(9216, (i) => hann(Math.floor(i / 36)) * Math.cos(turn(i))), ...range(9216, (i) => hann(Math.floor(i / 36)) * Math.sin(turn(i))),
  ...range(256, (i) => { const n = i - 127.5, x = (Math.PI * n) / 2; return ((0.5 * Math.sin(x)) / x) * (0.5 + 0.5 * Math.cos((Math.PI * n) / 128)); }), ...range(309, (i) => 0.05 + 0.001 * i)];
const sound = range(43844, (t) => 0.4 * Math.sin(t * 0.0627) + 0.2 * Math.sin(t * 0.2071 + 1) * Math.exp(-t / 9000) + 0.05 * Math.sin(t * 1.37) + 0.01 * Math.sin(t * t * 0.00003));
const front = new Front(weights), pictures = golden('sound_picture_golden.json');
for (const [name, offsets] of [['plain', []], ['tilted', range(309, (i) => 6 * Math.sin(i * 0.05))]])
  near(front.picture(sound, offsets).filter((_, i) => i % pictures.step === 0), pictures[name], 2e-3, `picture ${name}`);

for (const x of [1 / 3, 0.1, 1e-9, 0, 1]) if (NoteFinder.single(x) !== Math.fround(x)) fail(`${x} is not rounded to 32 bits`);

for (const c of golden('notes_golden.json')) {
  let state = c.seed;
  const next = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const notes = new Float32Array(c.frames * 88), onsets = new Float32Array(c.frames * 88);
  for (let i = 0; i < notes.length; i++) { notes[i] = next() * 0.3; onsets[i] = next() * 0.2; }
  for (let n = 0; n < c.frames; n++) {
    const k = Math.floor(next() * 88), from = Math.floor(next() * c.frames), length = 3 + Math.floor(next() * 40), level = 0.4 + next() * 0.6, clear = next();
    for (let f = from; f < Math.min(c.frames, from + length); f++) notes[f * 88 + k] = Math.max(notes[f * 88 + k], level * (1 - (f - from) / (2 * length)));
    if (clear < 0.7) { onsets[from * 88 + k] = level; if (from + 1 < c.frames) onsets[(from + 1) * 88 + k] = level * 0.8; }
  }
  const found = NoteFinder.find([...notes], [...onsets], c.frames, c.onset, c.frame, c.shortest);
  near(found.flatMap((n) => [n.key, n.start, n.end, n.level]), c.notes.flat(), 1e-9, `notes of seed ${c.seed}`);
  [0.05, 0.1].forEach((tolerance, i) => {
    const score = new Score();
    score.add(c.truth.map((t) => t[0]), c.truth.map((t) => t[1]), found.map((n) => n.key), found.map((n) => n.start), tolerance);
    near([score.right, score.truth, score.heard], [c.hits[i], c.truth.length, c.notes.length], 0, `score of seed ${c.seed}`);
  });
}
console.log('same');
