// Simulation utilities (Step 2)
// Generates a sequence of spins (0..3 classes) assuming initial fair wheel.
// Later steps can incorporate bias detection & adaptive distributions.

export function simulateSpins(count = 10) {
  const out = [];
  for (let i = 0; i < count; i++) {
    // uniform over 37 slots => P(0)=1/37, each dozen = 12/37
    const r = Math.random() * 37;
    if (r < 1) out.push(0); // zero
    else if (r < 13) out.push(1);
    else if (r < 25) out.push(2);
    else out.push(3);
  }
  return out;
}

// Sequential simulation that also records predictions (prediction before outcome)
// predictorFn(history)-> { probs:[...], choice }
export function simulateWithPredictor(count, history, predictorFn) {
  const spins = [];
  const preds = [];
  const histClone = history.slice();
  for (let i = 0; i < count; i++) {
    const pred = predictorFn(histClone);
    preds.push({ probs: pred.probs, predicted: pred.choice });
    // produce actual spin
    const [spin] = simulateSpins(1);
    spins.push(spin);
    histClone.push(spin);
  }
  return { spins, preds };
}
