// Generic JSON storage helpers

export function loadFromStorage(key, defaultValue) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return defaultValue;
    return JSON.parse(raw);
  } catch (e) {
    console.warn("loadFromStorage error", key, e);
    return defaultValue;
  }
}

// TF.js model helpers (placeholders to be used later)
import * as tf from "@tensorflow/tfjs";

// Buffered write mechanism to reduce synchronous localStorage churn
const __storageBuffer = {};
let __storageTimer = null;
const SAVE_DEBOUNCE_MS = 300;

function flushStorageInternal() {
  __storageTimer = null;
  const entries = Object.entries(__storageBuffer);
  if (!entries.length) return;
  for (const [key, data] of entries) {
    try {
      localStorage.setItem(key, JSON.stringify(data));
    } catch (e) {
      console.warn("saveToStorage error", key, e);
      if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("storage-error", { detail: `${key}: ${e.message}` })
        );
      }
    }
    delete __storageBuffer[key];
  }
}

export function flushStorageWrites() {
  if (__storageTimer) {
    clearTimeout(__storageTimer);
    __storageTimer = null;
  }
  flushStorageInternal();
}

// Re-define saveToStorage to buffer writes
export function saveToStorage(key, data) {
  __storageBuffer[key] = data;
  if (!__storageTimer) {
    if (typeof requestIdleCallback === "function") {
      requestIdleCallback(() => flushStorageInternal(), {
        timeout: SAVE_DEBOUNCE_MS + 50,
      });
      __storageTimer = setTimeout(
        () => flushStorageInternal(),
        SAVE_DEBOUNCE_MS
      );
    } else {
      __storageTimer = setTimeout(
        () => flushStorageInternal(),
        SAVE_DEBOUNCE_MS
      );
    }
  }
}

export async function saveTFModel(model, name = "ensemble-cnn-lstm") {
  try {
    await model.save(`localstorage://${name}`);
  } catch (e) {
    console.warn("saveTFModel error", e);
  }
}

export async function loadTFModel(name = "ensemble-cnn-lstm") {
  try {
    const model = await tf.loadLayersModel(`localstorage://${name}`);
    return model;
  } catch (e) {
    console.warn("loadTFModel missing", name);
    return null;
  }
}
