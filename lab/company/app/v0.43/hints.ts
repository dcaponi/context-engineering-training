import { track } from './analytics';

export function offerHint(level: number) {
  showHintButton();
}

export function useHint(level: number) {
  track('hint_used', { level }); // the player pressed the button and saw the hint
  highlightNextLantern();
}

function showHintButton() {}
function highlightNextLantern() {}
