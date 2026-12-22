import { SuikaAudio } from './suika-audio';
import { DEMO_PLAN } from './suika-demo-plan';
import { SuikaGame } from './suika-game';

/**
 * The "two watermelons" demo: a scripted game that shows the top of the merge chain is reachable.
 * Only the fruit order and the drop positions are scripted. The physics, the drop cooldown, the
 * droppable tiers (1–5) and the danger line are those of the normal game.
 *
 * It replays exactly because the solver is deterministic at a fixed step, so drops are timed in
 * steps, never in wall-clock time. A change to the physics or the fruit radii invalidates the plan;
 * suika-demo.spec.ts fails when that happens.
 */
export class SuikaDemo {
  static readonly Step = 1 / 60;

  readonly game: SuikaGame;
  /** True once two watermelons have merged. */
  won = false;

  private dropped = 0;
  private stepsSinceDrop = 0;

  constructor(audio: SuikaAudio) {
    this.game = new SuikaGame(audio, DEMO_PLAN.map(([tier]) => tier));
    this.game.onWatermelonPair = () => (this.won = true);
  }

  /** Playback speed: the build-up runs 3x, the last few drops at normal speed. The physics step is unchanged. */
  get speed(): number {
    return this.dropped < DEMO_PLAN.length - 4 ? 3 : 1;
  }

  /** Advance one fixed step ({@link Step} seconds), dropping the next scripted fruit when it is due. */
  step(): void {
    if (this.dropped < DEMO_PLAN.length) {
      const [, x, waitSteps] = DEMO_PLAN[this.dropped];
      if (this.stepsSinceDrop >= waitSteps) {
        this.game.aimTo(x);
        this.game.drop();
        this.dropped++;
        this.stepsSinceDrop = 0;
      } else {
        this.game.aimTo(this.game.aimXPx + (x - this.game.aimXPx) * 0.15); // glide there, purely visual
      }
    }
    this.game.step(SuikaDemo.Step);
    this.stepsSinceDrop++;
  }
}
