import { describe, expect, it } from 'vitest';

import { SuikaAudio } from './suika-audio';
import { SuikaDemo } from './suika-demo';
import { DEMO_PLAN } from './suika-demo-plan';
import { MAX_DROPPABLE_TIER } from './suika-fruits';
import { GamePhase } from './suika-game';

describe('SuikaDemo', () => {
  it('merges two watermelons under the normal game rules', () => {
    const silent = { playMerge() {}, playLand() {}, setMusic() {} } as unknown as SuikaAudio;
    const demo = new SuikaDemo(silent);

    const maxSteps = DEMO_PLAN.reduce((sum, [, , wait]) => sum + wait, 0) + 600;
    for (let i = 0; i < maxSteps && !demo.won; i++) demo.step();

    expect(DEMO_PLAN.every(([tier]) => tier >= 1 && tier <= MAX_DROPPABLE_TIER)).toBe(true);
    expect(demo.won).toBe(true);
    expect(demo.game.phase).toBe(GamePhase.Playing); // never crossed the danger line
  });
});
