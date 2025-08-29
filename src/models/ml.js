// CNN-LSTM Hybrid Model (Step 4)
// Builds a sequence model for predicting next roulette dozen class (0-3).
// Architecture: Input(seqLen,4) -> Conv1D -> Conv1D -> LSTM -> Dense(64) -> Dropout -> Dense(4, softmax)
// Supports incremental training and Monte Carlo Dropout inference for uncertainty.

import * as tf from "@tensorflow/tfjs";
import { loadTFModel, saveTFModel } from "../utils/storage";

const MODEL_NAME = "cnn_lstm_hybrid_v1";

export async function loadOrCreateModel(seqLen = 50, dropoutRate = 0.3) {
  let model = await loadTFModel(MODEL_NAME);
  if (model) return model;
  model = tf.sequential();
  model.add(tf.layers.inputLayer({ inputShape: [seqLen, 4] }));
  model.add(
    tf.layers.conv1d({
      filters: 16,
      kernelSize: 3,
      strides: 1,
      padding: "same", // 'causal' not supported in current backend; approximate with 'same'
      activation: "relu",
    })
  );
  model.add(
    tf.layers.conv1d({
      filters: 32,
      kernelSize: 3,
      strides: 1,
      padding: "same",
      activation: "relu",
    })
  );
  model.add(tf.layers.lstm({ units: 48, returnSequences: false }));
  model.add(tf.layers.dense({ units: 64, activation: "relu" }));
  model.add(tf.layers.dropout({ rate: dropoutRate }));
  model.add(tf.layers.dense({ units: 4, activation: "softmax" }));
  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });
  return model;
}

// Prepare dataset: sliding windows of length seqLen, target is next class.
export function buildDataset(history, seqLen = 50) {
  if (history.length <= 1) return null;
  const xs = [];
  const ys = [];
  for (let end = seqLen; end < history.length; end++) {
    const start = end - seqLen;
    if (start < 0) continue;
    const window = history.slice(start, end);
    if (window.length !== seqLen) continue;
    const next = history[end];
    // one-hot encode sequence
    const tensorSeq = window.map((v) => oneHot(v));
    xs.push(tensorSeq);
    ys.push(oneHot(next));
  }
  if (!xs.length) return null;
  const xTensor = tf.tensor(xs); // [N, seqLen,4]
  const yTensor = tf.tensor(ys); // [N,4]
  return { xTensor, yTensor };
}

function oneHot(v) {
  const arr = [0, 0, 0, 0];
  arr[v] = 1;
  return arr;
}

// Incremental training: uses full history each time (can be optimized later).
export async function trainIncremental(
  model,
  history,
  { seqLen = 50, epochs = 5, batchSize = 32, dropoutRate }
) {
  if (dropoutRate !== undefined) {
    // attempt to update dropout layer rate (rebuild if needed). Simplicity: skip dynamic structural change.
  }
  const ds = buildDataset(history, seqLen);
  if (!ds) return { trained: false };
  const { xTensor, yTensor } = ds;
  const h = await model.fit(xTensor, yTensor, {
    epochs:
      Math.min(epochs, Math.max(1, Math.floor(ds.xTensor?.shape?.[0] / 10))) ||
      epochs,
    batchSize: Math.min(batchSize, xTensor.shape[0]),
    shuffle: true,
    verbose: 0,
  });
  xTensor.dispose();
  yTensor.dispose();
  await saveTFModel(model, MODEL_NAME);
  return { trained: true, history: h.history };
}

// Monte Carlo Dropout prediction
export async function predictWithMC(
  model,
  history,
  { seqLen = 50, mcSamples = 32 }
) {
  if (!model) return { probs: [0.25, 0.25, 0.25, 0.25], uncertainty: 0 };
  if (!history.length)
    return { probs: [0.25, 0.25, 0.25, 0.25], uncertainty: 0 };
  const window = history.slice(-seqLen);
  const effectiveLen = window.length;
  // pad if shorter than seqLen
  if (effectiveLen < seqLen) {
    const pad = Array(seqLen - effectiveLen).fill(history[0] ?? 0);
    window.unshift(...pad); // pad at front
  }
  const input = tf.tensor([window.map((v) => oneHot(v))]); // [1,seqLen,4]
  const samples = [];
  for (let i = 0; i < mcSamples; i++) {
    const pred = await tf.tidy(() => model.predict(input, { training: true }));
    const arr = Array.from(pred.dataSync());
    samples.push(arr);
    pred.dispose();
    if (i % 8 === 7) {
      // Yield to event loop & allow renderer to stay responsive
      await tf.nextFrame();
    }
  }
  input.dispose();
  const mean = [0, 0, 0, 0];
  samples.forEach((s) => {
    for (let i = 0; i < 4; i++) mean[i] += s[i];
  });
  for (let i = 0; i < 4; i++) mean[i] /= samples.length;
  // simple uncertainty: average std dev across classes
  const stds = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    const mu = mean[i];
    let v = 0;
    samples.forEach((s) => {
      const d = s[i] - mu;
      v += d * d;
    });
    v /= samples.length;
    stds[i] = Math.sqrt(v);
  }
  const uncertainty = stds.reduce((a, b) => a + b, 0) / 4;
  return { probs: mean, uncertainty };
}
