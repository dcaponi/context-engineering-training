import { AppState } from 'react-native';
import { track } from './analytics';

// Runs once, when the app starts from cold.
export function onLaunch() {
  track('session_start');
}

// The player returns to an app that is still open. This is the same session.
export function onStateChange(next: string) {
  if (next === 'active') {
    refreshLanterns();
  }
}

AppState.addEventListener('change', onStateChange);

function refreshLanterns() {
  // lanterns fill again over time
}
