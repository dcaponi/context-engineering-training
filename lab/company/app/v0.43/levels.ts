import { track } from './analytics';
import { inventory } from './inventory';

export const FIRST_LEVEL = 1; // the tutorial is level 1

export function startLevel(level: number) {
  track('level_start', { level }); // once per attempt, also for a second attempt
}

export function finishLevel(level: number, lanternsLit: number, lanternsNeeded: number) {
  if (lanternsLit >= lanternsNeeded) {
    completeLevel(level);
  } else {
    track('level_fail', { level });
  }
}

// A skip token finishes a level without a win.
export function skipLevel(level: number) {
  inventory.use('skip');
  track('item_used', { level, item: 'skip' });
  completeLevel(level);
}

function completeLevel(level: number) {
  track('level_complete', { level });
  openNextLevel(level + 1);
}

function openNextLevel(level: number) {
  // moves the lamp on the map
}
