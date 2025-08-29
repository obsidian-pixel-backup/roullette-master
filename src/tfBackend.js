import * as tf from "@tensorflow/tfjs";

// Attempt to initialize a GPU-capable backend first for acceleration.
export async function initTFBackend() {
  const order = ["webgl", "wasm", "cpu"];
  for (const backend of order) {
    try {
      const ok = await tf.setBackend(backend);
      if (ok) {
        await tf.ready();
        console.log("TensorFlow.js backend:", backend);
        break;
      }
    } catch (e) {
      console.warn("Backend failed", backend, e);
    }
  }
  return tf.getBackend();
}

export { tf };
