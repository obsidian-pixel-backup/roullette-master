// Statistical models (Step 3)
// - Bayesian Dirichlet-Multinomial
// - Markov transition matrix (1st order)
// - Streak / run-length heuristic
// - EWMA smoothed frequencies
// Each returns probability vector [p0,p1,p2,p3].

import { loadFromStorage, saveToStorage } from "../utils/storage";

const BAYES_PRIORS_KEY = "bayes_priors";
const MARKOV_KEY = "markov_matrix";
const EWMA_KEY = "ewma_state";

// Utility: normalize array ensuring sum>0
function normalize(arr) {
  const s = arr.reduce((a, b) => a + b, 0);
  if (s <= 0) return arr.map(() => 0.25);
  return arr.map((v) => v / s);
}

// Bayesian Dirichlet updating
export function bayesianProbs(history) {
  let priors = loadFromStorage(BAYES_PRIORS_KEY, [1, 1, 1, 1]);
  if (!Array.isArray(priors) || priors.length !== 4) priors = [1, 1, 1, 1];
  const counts = [0, 0, 0, 0];
  history.forEach((v) => {
    if (counts[v] !== undefined) counts[v]++;
  });
  const post = priors.map((p, i) => p + counts[i]);
  const probs = normalize(post.slice());
  // Persist updated posteriors as new priors (continual learning)
  saveToStorage(BAYES_PRIORS_KEY, post);
  return probs;
}

// Markov transition matrix 4x4
export function markovProbs(history) {
  let matrix = loadFromStorage(MARKOV_KEY, null);
  if (!matrix || !Array.isArray(matrix) || matrix.length !== 4) {
    matrix = Array.from({ length: 4 }, () => Array(4).fill(1)); // Laplace smoothing start
  }
  // Incrementally update transitions
  for (let i = 1; i < history.length; i++) {
    const prev = history[i - 1];
    const cur = history[i];
    if (matrix[prev] && matrix[prev][cur] !== undefined) matrix[prev][cur] += 1;
  }
  // Probabilities for next state given last observed
  let probs = [0.25, 0.25, 0.25, 0.25];
  if (history.length) {
    const last = history[history.length - 1];
    const row = matrix[last];
    probs = normalize(row.slice());
  }
  saveToStorage(MARKOV_KEY, matrix);
  return probs;
}

// Streak analysis: If current streak of class k length L, modest bias to continuation
// Use geometric-like weighting: p_continue = 1 - 1/(L+2); Spread remainder equally among others.
export function streakProbs(history) {
  if (!history.length) return [0.25, 0.25, 0.25, 0.25];
  const last = history[history.length - 1];
  let L = 1;
  for (let i = history.length - 2; i >= 0; i--) {
    if (history[i] === last) L++;
    else break;
  }
  const pContinue = 1 - 1 / (L + 2); // increases with streak length
  const remainder = 1 - pContinue;
  const others = remainder / 3;
  const arr = [others, others, others, others];
  arr[last] = pContinue;
  return normalize(arr);
}

// EWMA frequencies: maintain smoothed counts and produce probabilities.
export function ewmaProbs(history, lambdaOverride) {
  let state = loadFromStorage(EWMA_KEY, null);
  if (!state || typeof state !== "object") {
    state = { lambda: 0.15, values: [0.25, 0.25, 0.25, 0.25] };
  }
  if (lambdaOverride && typeof lambdaOverride === "number")
    state.lambda = lambdaOverride;
  const { lambda } = state;
  let vals = state.values.slice();
  history.forEach((v) => {
    // one-step update per observation
    for (let k = 0; k < 4; k++) {
      const target = v === k ? 1 : 0;
      vals[k] = (1 - lambda) * vals[k] + lambda * target;
    }
  });
  state.values = vals;
  saveToStorage(EWMA_KEY, state);
  return normalize(vals.slice());
}

// Combine statistical components (simple average for now)
export function combinedStatisticalProbs(history, opts = {}) {
  const b = bayesianProbs(history);
  const m = markovProbs(history);
  const s = streakProbs(history);
  const e = ewmaProbs(history, opts.ewmaLambda);
  const combined = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) combined[i] = (b[i] + m[i] + s[i] + e[i]) / 4;
  return normalize(combined);
}
