// Beam search for a legal drop sequence that merges two watermelons. Buckets by "mass" (tier t = 2^(t-1)),
// which merges conserve, so states inside a bucket are directly comparable.
//
// Regenerates the plan behind the Suika "Demo" button (needed when the physics or fruit radii change).
// From the repo root (takes about 5 minutes; randomised, so re-run or widen the beam if it finds nothing):
//   node tools/suika_demo_search.mts 40 src/RLDemo.Web/ClientApp/src/app/suika/suika-demo-plan.ts
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { writeFileSync } from 'node:fs';
import { PgSuikaWorld } from '../src/RLDemo.Web/ClientApp/src/app/suika/suika_solver.ts';

type Drop = [tier: number, x: number, waitSteps: number]; // wait = steps simulated BEFORE this drop
interface State { b: number[][]; above: number; wait: number; mass: number; score: number; plan: Drop[]; won?: boolean }

const DT = 1 / 60, R = [24, 32, 40, 56, 64, 72, 84, 96, 128, 160, 192];
const MIN = 36, MAX = 200, GRACE = 1.4;

function load(s: State): any {
  const w: any = new PgSuikaWorld(true);
  for (const [t, x, y, vx, vy, a, av] of s.b) {
    const n = w.spawnFruit(t, x, y); n.vx = vx; n.vy = vy; n.angle = a; n.angularVel = av;
  }
  return w;
}

function evaluate(w: any): number {
  const f = [...w.bodies].sort((a: any, b: any) => b.tier - a.tier || b.y - a.y);
  let s = 0, top = 850;
  for (const a of f) { s -= a.r * a.r / 4000; top = Math.min(top, a.y - a.r); }
  for (let i = 1; i < f.length; i++) {
    const a = f[i - 1], b = f[i];
    const gap = Math.max(0, Math.hypot(a.x - b.x, a.y - b.y) - a.r - b.r);
    s -= gap / 60 * (b.tier >= 5 ? 1 : 0.5);
    if (b.y > a.y + a.r * 0.3) s -= 1.5; // small fruit buried under a bigger one
    if (a.tier === b.tier) s -= 1;
  }
  for (const a of f) if (a.tier >= 9) s -= Math.min(a.x - a.r, 620 - a.x - a.r) / 40; // big fruit hug a wall
  s -= Math.max(0, 260 - top) / 40;
  return s + Math.random() * 0.8;
}

function expand(s: State, tiers: number[], cols: number): State[] {
  const out: State[] = [];
  for (const t of tiers) {
    const lo = R[t - 1] + 6, hi = 620 - lo;
    for (let c = 0; c < cols; c++) {
      const x = Math.round(lo + (hi - lo) * Math.min(1, Math.max(0, (c + (c && c < cols - 1 ? Math.random() - 0.5 : 0)) / (cols - 1))));
      const w = load(s);
      w.spawnFruit(t, x, 150 - R[t - 1] - 4);
      let above = s.above, dead = false, won = false, n = 0;
      for (; n < MAX && !dead && !won; n++) {
        w.step(DT);
        for (const e of w.lastMerges) if (e.resultTier == null) won = true;
        let rest = false, sp = 0;
        for (const b of w.bodies) {
          const v = Math.hypot(b.vx, b.vy); sp = Math.max(sp, v);
          if (b.y < 0) dead = true;
          if (b.y < 150 && v < 40) rest = true;
        }
        above = rest ? above + DT : 0;
        if (above >= GRACE) dead = true;
        if (n + 1 >= MIN && (sp < 12 || above > 0.5)) { n++; break; }
      }
      if (dead) continue;
      out.push({
        b: w.bodies.map((b: any) => [b.tier, b.x, b.y, b.vx, b.vy, b.angle, b.angularVel]), above, wait: n,
        mass: s.mass + 2 ** (t - 1), score: won ? 1e9 : evaluate(w), plan: [...s.plan, [t, x, s.wait]], won,
      });
    }
  }
  return out;
}

if (!isMainThread) {
  parentPort!.on('message', ({ s, tiers, cols }) => parentPort!.postMessage(expand(s, tiers, cols)));
} else {
  const W = Number(process.argv[2] ?? 48), out = process.argv[3];
  const workers = Array.from({ length: 7 }, () => new Worker(new URL(import.meta.url)));
  const run = (states: State[], tiers: number[], cols: number) => new Promise<State[]>(res => {
    let i = 0, pending = states.length; const acc: State[] = [];
    for (const wk of workers) {
      wk.removeAllListeners('message');
      const next = () => { if (i < states.length) wk.postMessage({ s: states[i++], tiers, cols }); };
      wk.on('message', (r: State[]) => { acc.push(...r); if (--pending === 0) res(acc); else next(); });
      next();
    }
  });
  const buckets = new Map<number, State[]>([[0, [{ b: [], above: 0, wait: 0, mass: 0, score: 0, plan: [] }]]]);
  const t0 = Date.now(); let bestMass = 0;
  for (let m = 0; m <= 2600; m += 4) {
    const all = buckets.get(m); buckets.delete(m);
    if (!all) continue;
    all.sort((a, b) => b.score - a.score);
    const seen = new Set<string>(), keep: State[] = [];
    for (const s of all) {
      const key = s.b.map(b => `${b[0]}:${Math.round(b[1] / 25)}:${Math.round(b[2] / 25)}`).sort().join();
      if (seen.has(key)) continue;
      seen.add(key); keep.push(s); if (keep.length >= W) break;
    }
    bestMass = m;
    if (m % 64 === 0) console.log(`${((Date.now() - t0) / 1000).toFixed(0)}s mass=${m} n=${keep.length} best=${keep[0].score.toFixed(1)} tiers=${keep[0].b.map(b => b[0]).sort((a, b) => b - a)}`);
    const late = m >= 1200;
    const kids = await run(keep, late ? [5, 4, 3] : [5], late ? 14 : 12);
    const win = kids.find(k => k.won);
    if (win) {
      const rows: string[] = [];
      for (let i = 0; i < win.plan.length; i += 8) rows.push('  ' + win.plan.slice(i, i + 8).map(p => `[${p.join(', ')}],`).join(' '));
      writeFileSync(out, `/**
 * The drops of the two-watermelon demo: [tier, x in px, steps (1/60 s) to wait after the previous drop].
 * Generated by tools/suika_demo_search.mts; replaying it is exact, so don't edit by hand.
 */
export const DEMO_PLAN: ReadonlyArray<readonly [tier: number, xPx: number, waitSteps: number]> = [
${rows.join('\n')}
];
`);
      console.log(`WON after ${win.plan.length} drops, mass=${win.mass}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
      process.exit(0);
    }
    for (const k of kids) { let a = buckets.get(k.mass); if (!a) buckets.set(k.mass, a = []); a.push(k); }
  }
  console.log(`no win; furthest mass=${bestMass}`);
  process.exit(1);
}
