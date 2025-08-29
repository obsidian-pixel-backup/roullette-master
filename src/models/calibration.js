// Calibration utilities for probability outputs
// Maintains rolling Brier score window and dynamic temperature/clamping adjustments
import { loadFromStorage, saveToStorage } from "../utils/storage";

const CAL_STATE_KEY = "calibration_state";

const defaultState = {
  history: [], // store recent { brier, acc }
  temperature: 1.0,
  clampMin: 0.05,
  clampMax: 0.9,
  brierAvg: null,
  accuracyAvg: null,
};

export function loadCalibrationState() {
  return { ...defaultState, ...loadFromStorage(CAL_STATE_KEY, {}) };
}

export function saveCalibrationState(state) {
  saveToStorage(CAL_STATE_KEY, state);
}

export function brierScore(probs, actual) {
  let sum = 0;
  for (let k = 0; k < probs.length; k++) {
    const ok = actual === k ? 1 : 0;
    const diff = probs[k] - ok;
    sum += diff * diff;
  }
  return sum / probs.length;
}

export function recordCalibration(state, { probs, actual, predicted }) {
  const brier = brierScore(probs, actual);
  const acc = predicted === actual ? 1 : 0;
  state.history.push({ brier, acc, ts: Date.now() });
  if (state.history.length > 500) state.history.shift();
  const recent = state.history.slice(-100);
  state.brierAvg = recent.reduce((s, r) => s + r.brier, 0) / recent.length;
  state.accuracyAvg = recent.reduce((s, r) => s + r.acc, 0) / recent.length;
  return state;
}

export function calibrateProbs(probs, state, hyperparams) {
  const t = hyperparams.temperature || state.temperature || 1.0;
  const clampMin = hyperparams.clampMin ?? state.clampMin;
  const clampMax = hyperparams.clampMax ?? state.clampMax;
  const shrink = hyperparams.brierShrinkage ?? 0.1;
  const raised = probs.map((p) => Math.pow(p, 1 / t));
  const sum = raised.reduce((a, b) => a + b, 0) || 1;
  let scaled = raised.map((r) => r / sum);
  const brier = state.brierAvg ?? 0.25;
  const shrinkFactor = Math.min(1, brier * shrink * 4);
  if (shrinkFactor > 0) {
    const uniform = 1 / scaled.length;
    scaled = scaled.map((p) => p * (1 - shrinkFactor) + uniform * shrinkFactor);
  }
  scaled = scaled.map((p) => Math.min(clampMax, Math.max(clampMin, p)));
  const s2 = scaled.reduce((a, b) => a + b, 0) || 1;
  scaled = scaled.map((p) => p / s2);
  return scaled;
}

export function adjustCalibration(state) {
  if (state.brierAvg != null) {
    if (state.brierAvg > 0.27) {
      state.temperature = Math.min(1.2, state.temperature + 0.02);
      state.clampMax = Math.max(0.75, state.clampMax - 0.01);
      state.clampMin = Math.min(0.08, state.clampMin + 0.002);
    } else if (state.brierAvg < 0.2) {
      state.temperature = Math.max(0.85, state.temperature - 0.02);
      state.clampMax = Math.min(0.95, state.clampMax + 0.01);
      state.clampMin = Math.max(0.02, state.clampMin - 0.002);
    }
  }
  return state;
}
