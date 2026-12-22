// Behaviour mirror: the C# training env is src/MintPlayer.AI.ReinforcementLearning.Environments/Suika/SuikaEnv.cs
// (training subset of these rules) — keep in sync (PRD docs/prd/SUIKA_AI_PRD.md §4.8).
import { SuikaAudio } from './suika-audio';
import { Effects } from './suika-effects';
import { byTier, DROPPABLE, FruitTheme, THEMES } from './suika-fruits';
import { FruitWorld, MergeEvent } from './suika-physics';

export enum GamePhase {
  Playing,
  GameOver,
}

const SCORE_KEY = 'suika:score';
const THEME_KEY = 'suika:theme';
const MUSIC_KEY = 'suika:music';
const SNAPSHOT_KEY = 'suika:snapshot';
/** Keys were `fruitcake:*` before the game was renamed to Suika — carried over once so scores survive. */
const LEGACY_KEY_PREFIX = 'fruitcake:';

interface Snapshot {
  score: number;
  currentTier: number;
  nextTier: number;
  aimXPx: number;
  cooldownRemaining: number;
  fruits: Array<{ tier: number; x: number; y: number }>;
}

/**
 * The playable game: a drop queue (current + next, tiers 1–5), pointer aiming, a drop cooldown,
 * scoring, danger-line game-over, and restart. The component forwards pointer position to
 * {@link aimTo}, taps to {@link drop}/{@link restart}, time to {@link step}, and renders from the
 * exposed state. All game rules live here. High score, theme, music choice, and an in-progress
 * game are persisted to `localStorage`.
 */
export class SuikaGame {
  static readonly DropCooldownSeconds = 0.5;
  static readonly GraceSeconds = 1.5; // rest-above-line grace
  private static readonly RestSpeedPx = 40; // "settled" threshold
  private static readonly WallInset = 6; // keep the held fruit clear of the walls

  world!: FruitWorld;
  readonly effects = new Effects();

  phase = GamePhase.Playing;
  score = 0;
  highScore = 0;
  currentTier = 1;
  nextTier = 1;
  /** Horizontal aim position of the held fruit (px), clamped inside the walls. */
  aimXPx = FruitWorld.ContainerWidthPx / 2;
  /** Seconds until the next drop is allowed (0 = ready). */
  cooldownRemaining = 0;
  /** True while a fruit is settled above the danger line — drives the red pulse. */
  dangerActive = false;

  muted = false;
  colorblindLabels = false;
  musicOn = false;
  themeIndex = 0;
  /** When set, big-merge screen shake and the watermelon flash are suppressed (accessibility). */
  reduceMotion = false;

  /** Called when two watermelons merge. */
  onWatermelonPair: (() => void) | null = null;

  private aboveLineSeconds = 0;
  /** Position in {@link scriptedTiers}. */
  private scriptIndex = 0;
  /**
   * Set by the first user gesture. Music must never start before it: an AudioContext created without a
   * gesture stays suspended, and the first landing thud's resume() would then wake a drone that the
   * player never asked to hear "now" (the never-ending buzz bug).
   */
  private audioUnlocked = false;

  /**
   * With `scriptedTiers` the fruit come in that order instead of at random (the demo), and nothing is
   * read from or written to `localStorage`, so the player's own game and high score stay untouched.
   */
  constructor(
    private readonly audio: SuikaAudio,
    private readonly scriptedTiers: readonly number[] | null = null,
  ) {
    this.migrateLegacyKeys();
    this.highScore = this.getInt(SCORE_KEY, 0);
    this.themeIndex = Math.min(THEMES.length - 1, Math.max(0, this.getInt(THEME_KEY, 0)));
    this.musicOn = this.getInt(MUSIC_KEY, 0) !== 0; // off by default; opt in via the 'mus' button
    this.reduceMotion = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches === true;
    this.restart();
    this.tryResume();
    // No music here: it waits for unlockAudio() (first user gesture).
  }

  /** Call from every user gesture (pointer down). Starts opted-in music on the first one. */
  unlockAudio(): void {
    if (this.audioUnlocked) return;
    this.audioUnlocked = true;
    this.syncMusic();
  }

  private syncMusic(): void {
    this.audio.setMusic(this.audioUnlocked && this.musicOn && !this.muted);
  }

  get theme(): FruitTheme {
    return THEMES[this.themeIndex];
  }

  get canDrop(): boolean {
    return this.phase === GamePhase.Playing && this.cooldownRemaining <= 0;
  }

  /** Y at which the held/next fruit sits, just above the danger line. */
  static heldYPx(tier: number): number {
    return FruitWorld.DangerLineYPx - byTier(tier).radiusPx - 4;
  }

  /** Start a fresh game. */
  restart(): void {
    this.world = new FruitWorld();
    this.world.onMerged = e => this.onMerged(e);
    this.world.onLanded = impact => this.onLanded(impact);
    this.phase = GamePhase.Playing;
    this.score = 0;
    this.cooldownRemaining = 0;
    this.aboveLineSeconds = 0;
    this.dangerActive = false;
    this.scriptIndex = 0;
    this.currentTier = this.takeTier();
    this.nextTier = this.takeTier();
    this.aimXPx = FruitWorld.ContainerWidthPx / 2;
  }

  /** Aim the held fruit to a horizontal pixel position (clamped to stay inside the walls). */
  aimTo(xPx: number): void {
    const margin = byTier(this.currentTier).radiusPx + SuikaGame.WallInset;
    this.aimXPx = Math.min(FruitWorld.ContainerWidthPx - margin, Math.max(margin, xPx));
  }

  /** Drop the held fruit. No-op (returns false) during cooldown or game-over. */
  drop(): boolean {
    if (!this.canDrop) return false;
    this.world.spawnFruit(this.currentTier, this.aimXPx, SuikaGame.heldYPx(this.currentTier));
    this.currentTier = this.nextTier;
    this.nextTier = this.takeTier();
    this.cooldownRemaining = SuikaGame.DropCooldownSeconds;
    this.aimTo(this.aimXPx); // re-clamp for the new (possibly larger) current fruit
    this.saveSnapshot();
    return true;
  }

  step(dt: number): void {
    this.effects.update(dt); // let popups/particles finish even into game-over
    if (this.phase !== GamePhase.Playing) return;
    if (this.cooldownRemaining > 0) this.cooldownRemaining = Math.max(0, this.cooldownRemaining - dt);
    this.world.step(dt);
    this.checkGameOver(dt);
  }

  toggleMute(): void {
    this.muted = !this.muted;
    this.audioUnlocked = true; // a button press is a gesture
    this.syncMusic(); // mute silences everything, music included
  }

  toggleColorblindLabels(): void {
    this.colorblindLabels = !this.colorblindLabels;
  }

  toggleMusic(): void {
    this.musicOn = !this.musicOn;
    this.setInt(MUSIC_KEY, this.musicOn ? 1 : 0);
    this.audioUnlocked = true;
    this.syncMusic();
  }

  cycleTheme(): void {
    this.themeIndex = (this.themeIndex + 1) % THEMES.length;
    this.setInt(THEME_KEY, this.themeIndex);
  }

  private checkGameOver(dt: number): void {
    let restingAbove = false;
    for (const f of this.world.fruits) {
      if (f.yPx < 0) {
        this.endGame();
        return;
      } // ejected over the rim — instant
      if (f.yPx < FruitWorld.DangerLineYPx && f.speedPx < SuikaGame.RestSpeedPx) restingAbove = true;
    }

    this.dangerActive = restingAbove;
    this.aboveLineSeconds = restingAbove ? this.aboveLineSeconds + dt : 0;
    if (this.aboveLineSeconds >= SuikaGame.GraceSeconds) this.endGame();
  }

  private endGame(): void {
    this.phase = GamePhase.GameOver;
    this.dangerActive = false;
    this.remove(SNAPSHOT_KEY); // a finished game isn't resumable
  }

  private onMerged(e: MergeEvent): void {
    this.score += e.points;
    if (!this.scriptedTiers && this.score > this.highScore) { // a scripted game never sets a high score
      this.highScore = this.score;
      this.setInt(SCORE_KEY, this.highScore);
    }

    const watermelonPair = e.resultTier === null; // two watermelons → the climax
    this.effects.burst(e.xPx, e.yPx, e.points, byTier(e.sourceTier).color, watermelonPair ? 18 : 0);
    if (!this.muted) this.audio.playMerge(e.resultTier ?? e.sourceTier);
    if (watermelonPair) this.onWatermelonPair?.();

    if (!this.reduceMotion) {
      if (watermelonPair) {
        this.effects.shake(16);
        this.effects.flash(0.7);
      } else if (e.resultTier !== null && e.resultTier >= 9) {
        this.effects.shake(4 + (e.resultTier - 9) * 3); // pineapple and above
      }
    }
  }

  private onLanded(impact: number): void {
    if (!this.muted) this.audio.playLand(impact);
  }

  private takeTier(): number {
    if (this.scriptedTiers) return this.scriptedTiers[this.scriptIndex++] ?? 1; // past the end: never dropped
    return DROPPABLE[Math.floor(Math.random() * DROPPABLE.length)].tier;
  }

  // ── persistence ────────────────────────────────────────────────────────────────────────

  /** Persist the in-progress game so it can be resumed after navigating away or a reload. */
  saveSnapshot(): void {
    if (this.phase !== GamePhase.Playing) return;
    const snap: Snapshot = {
      score: this.score,
      currentTier: this.currentTier,
      nextTier: this.nextTier,
      aimXPx: this.aimXPx,
      cooldownRemaining: this.cooldownRemaining,
      fruits: this.world.fruits.map(f => ({ tier: f.tier, x: f.xPx, y: f.yPx })),
    };
    this.set(SNAPSHOT_KEY, JSON.stringify(snap));
  }

  private tryResume(): void {
    const json = this.get(SNAPSHOT_KEY);
    if (!json) return;
    let snap: Snapshot;
    try {
      snap = JSON.parse(json) as Snapshot;
    } catch {
      this.remove(SNAPSHOT_KEY); // corrupt snapshot — discard
      return;
    }
    this.score = snap.score;
    this.currentTier = snap.currentTier;
    this.nextTier = snap.nextTier;
    this.aimXPx = snap.aimXPx;
    this.cooldownRemaining = snap.cooldownRemaining;
    for (const f of snap.fruits) this.world.spawnFruit(f.tier, f.x, f.y);
  }

  /** One-time copy of the pre-rename `fruitcake:*` keys to `suika:*` (never overwrites a newer value). */
  private migrateLegacyKeys(): void {
    for (const key of [SCORE_KEY, THEME_KEY, MUSIC_KEY, SNAPSHOT_KEY]) {
      const legacy = LEGACY_KEY_PREFIX + key.slice(key.indexOf(':') + 1);
      const old = this.get(legacy);
      if (old === null) continue;
      if (this.get(key) === null) this.set(key, old);
      this.remove(legacy);
    }
  }

  private getInt(key: string, fallback: number): number {
    const raw = this.get(key);
    const n = raw === null ? NaN : Number.parseInt(raw, 10);
    return Number.isFinite(n) ? n : fallback;
  }

  private setInt(key: string, value: number): void {
    this.set(key, String(value));
  }

  private get(key: string): string | null {
    if (this.scriptedTiers) return null;
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  private set(key: string, value: string): void {
    if (this.scriptedTiers) return;
    try {
      localStorage.setItem(key, value);
    } catch {
      /* storage unavailable (private mode) — non-fatal */
    }
  }

  private remove(key: string): void {
    if (this.scriptedTiers) return;
    try {
      localStorage.removeItem(key);
    } catch {
      /* non-fatal */
    }
  }
}
