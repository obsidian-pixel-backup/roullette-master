import { loadFromStorage, saveToStorage } from "../utils/storage";
import { markovProbs } from "./stats";

const DQN_KEY = "dqn_state_v1";
const HYPER_KEY = "auto_hypers_v1";

function softmax(logits) {
  const m = Math.max(...logits);
  const ex = logits.map((v) => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0) || 1;
  return ex.map((v) => v / s);
}
function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

export function monteCarloMarkov(history, { numSims = 200 } = {}) {
  markovProbs(history); // ensure matrix updated
  const matrix = loadFromStorage("markov_matrix", null);
  if (!matrix || !history.length) return [0.25, 0.25, 0.25, 0.25];
  const last = history[history.length - 1];
  const row = matrix[last];
  const sum = row.reduce((a, b) => a + b, 0) || 1;
  const base = row.map((v) => v / sum);
  const counts = [0, 0, 0, 0];
  for (let i = 0; i < numSims; i++) {
    const r = Math.random();
    let acc = 0;
    let pick = 0;
    for (let k = 0; k < 4; k++) {
      acc += base[k];
      if (r <= acc) {
        pick = k;
        break;
      }
    }
    counts[pick]++;
  }
  return counts.map((c) => c / numSims || 0);
}

class SimpleDQN {
  constructor() {
    const saved = loadFromStorage(DQN_KEY, null);
    if (saved) {
      this.q = saved.q || {};
      this.weights = saved.weights || [0.4, 0.4, 0.2];
      this.epsilon = saved.epsilon ?? 0.2;
      this.lr = saved.lr ?? 0.05;
    } else {
      this.q = {};
      this.weights = [0.4, 0.4, 0.2];
      this.epsilon = 0.2;
      this.lr = 0.05;
    }
    this.actions = [0, 1, 2];
    this.last = null;
  }
  discretizeState(p) {
    return p.map((v) => Math.round(v * 10) / 10).join("|");
  }
  pickAction(stateVec) {
    const key = this.discretizeState(stateVec);
    if (Math.random() < this.epsilon) {
      const a = this.actions[Math.floor(Math.random() * this.actions.length)];
      this.last = { stateKey: key, action: a };
      return a;
    }
    let best = this.actions[0],
      bestQ = -Infinity;
    for (const a of this.actions) {
      const qv = this.q[key]?.[a] ?? 0;
      if (qv > bestQ) {
        bestQ = qv;
        best = a;
      }
    }
    this.last = { stateKey: key, action: best };
    return best;
  }
  update(reward, nextStateVec) {
    if (!this.last) return;
    const { stateKey, action } = this.last;
    if (!this.q[stateKey]) this.q[stateKey] = {};
    const nextKey = this.discretizeState(nextStateVec);
    const maxNext = Math.max(
      ...this.actions.map((a) => this.q[nextKey]?.[a] ?? 0)
    );
    const old = this.q[stateKey][action] ?? 0;
    const target = reward + 0.9 * maxNext;
    this.q[stateKey][action] = old + this.lr * (target - old);
    const delta = 0.05;
    if (action === 0) this.weights[0] += delta;
    if (action === 1) this.weights[1] += delta;
    if (action === 2) this.weights[2] += delta;
    const sum = this.weights.reduce((a, b) => a + b, 0) || 1;
    this.weights = this.weights.map((w) => w / sum);
    this.epsilon = clamp(this.epsilon * 0.995, 0.01, 0.5);
    saveToStorage(DQN_KEY, {
      q: this.q,
      weights: this.weights,
      epsilon: this.epsilon,
      lr: this.lr,
    });
  }
}

export function loadDQN() {
  if (!globalThis.__dqn_instance) globalThis.__dqn_instance = new SimpleDQN();
  return globalThis.__dqn_instance;
}

export function autoTune(hypers, spins, predictions) {
  const stored = loadFromStorage(HYPER_KEY, {});
  let merged = { ...hypers, ...stored };
  if (spins.length < 50) return merged;
  const window = spins.slice(-Math.min(100, spins.length));
  const predsWindow = predictions.slice(-window.length);
  let correct = 0,
    brier = 0,
    count = 0;
  for (let i = 0; i < window.length; i++) {
    const p = predsWindow[i];
    if (!p) continue;
    const actual = window[i];
    const probs = p.probs || p;
    if (p.predicted === actual) correct++;
    for (let k = 0; k < 4; k++) {
      const y = k === actual ? 1 : 0;
      const diff = probs[k] - y;
      brier += diff * diff;
    }
    count++;
  }
  if (!count) return merged;
  brier /= count * 4;
  const acc = correct / count;
  if (brier > 0.28) {
    merged.clampMax = clamp((merged.clampMax || 0.9) - 0.02, 0.3, 0.95);
    merged.brierShrinkage = clamp(
      (merged.brierShrinkage || 0.15) + 0.01,
      0.05,
      0.4
    );
  } else if (brier < 0.18) {
    merged.clampMax = clamp((merged.clampMax || 0.9) + 0.015, 0.3, 0.95);
  }
  if (acc < 0.3) {
    merged.temperature = clamp((merged.temperature || 1.0) * 0.95, 0.6, 1.4);
    merged.ewmaLambda = clamp((merged.ewmaLambda || 0.3) + 0.02, 0.05, 0.6);
  } else if (acc > 0.4) {
    merged.temperature = clamp((merged.temperature || 1.0) * 1.02, 0.6, 1.4);
    merged.ewmaLambda = clamp((merged.ewmaLambda || 0.3) - 0.01, 0.05, 0.6);
  }
  merged.lastAcc = acc;
  merged.lastBrier = brier;
  merged.lastTuneSpin = spins.length;
  saveToStorage(HYPER_KEY, merged);
  return merged;
}

export function blendProbs({ stats, ml, mcMarkov }, dqnWeights, hypers) {
  function toLogits(p) {
    return p.map((v) => Math.log(Math.max(1e-9, v)));
  }
  const ws = dqnWeights || [0.33, 0.33, 0.34];
  const lStats = toLogits(stats || [0.25, 0.25, 0.25, 0.25]);
  const lMl = toLogits(ml || [0.25, 0.25, 0.25, 0.25]);
  const lMc = toLogits(mcMarkov || [0.25, 0.25, 0.25, 0.25]);
  const logits = lStats.map(
    (_, i) => ws[0] * lStats[i] + ws[1] * lMl[i] + ws[2] * lMc[i]
  );
  const temp = hypers?.temperature || 1.0;
  const scaled = logits.map((v) => v / temp);
  let probs = softmax(scaled);
  const clampMax = hypers?.clampMax ?? 0.9;
  const clampMin = hypers?.clampMin ?? 0.05;
  probs = probs.map((p) => clamp(p, clampMin, clampMax));
  const sum = probs.reduce((a, b) => a + b, 0) || 1;
  probs = probs.map((p) => p / sum);
  return probs;
}
