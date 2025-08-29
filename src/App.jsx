import React, { useEffect, useRef, useState } from "react";
import { debounce } from "lodash";
import {
  loadFromStorage,
  saveToStorage,
  flushStorageWrites,
} from "./utils/storage";
import SpinInput from "./components/SpinInput";
import PredictionCard from "./components/PredictionCard";
import HistoryTable from "./components/HistoryTable";
import DiagnosticsChart from "./components/DiagnosticsChart";
import ControlsBar from "./components/ControlsBar";
import {
  simulateWithPredictor,
  simulateSpins as genRouletteSpins,
} from "./utils/simulate";
import { combinedStatisticalProbs, markovProbs } from "./models/stats";
import {
  loadOrCreateModel,
  trainIncremental,
  predictWithMC,
} from "./models/ml";
import {
  monteCarloMarkov,
  loadDQN,
  blendProbs,
  autoTune,
} from "./models/ensemble";
import {
  loadCalibrationState,
  saveCalibrationState,
  calibrateProbs,
  recordCalibration,
  adjustCalibration,
} from "./models/calibration";

const SPINS_KEY = "spins";
const PREDICTIONS_KEY = "predictions";
const HYPERPARAMS_KEY = "hyperparameters";
const DIAGNOSTICS_KEY = "diagnostics"; // placeholder future use
const VIEWWINDOW_KEY = "viewWindow";

const DEFAULT_HYPERPARAMS = {
  ewmaLambda: 0.3,
  temperature: 1.0,
  clampMax: 0.9,
  clampMin: 0.05,
  brierShrinkage: 0.15,
  mcSamples: 32,
  dqnLearningRate: 0.001,
  dqnEpsilon: 0.2,
  dropoutRate: 0.3,
};

const DEFAULT_VIEW_WINDOW = 50;

export default function App() {
  // Core data states
  const [spins, setSpins] = useState(() => loadFromStorage(SPINS_KEY, []));
  // predictions array: each element corresponds to prediction made BEFORE that spin index outcome
  const [predictions, setPredictions] = useState(() =>
    loadFromStorage(PREDICTIONS_KEY, [])
  );
  const [currentPrediction, setCurrentPrediction] = useState(null); // last computed prediction for NEXT spin
  const [appError, setAppError] = useState(null);
  const [hyperparams, setHyperparams] = useState(() => ({
    ...DEFAULT_HYPERPARAMS,
    ...loadFromStorage(HYPERPARAMS_KEY, {}),
  }));
  const [diagnostics, setDiagnostics] = useState(() =>
    loadFromStorage(DIAGNOSTICS_KEY, [])
  );
  const [viewWindow, setViewWindow] = useState(() =>
    loadFromStorage(VIEWWINDOW_KEY, DEFAULT_VIEW_WINDOW)
  );
  const modelRef = useRef(null);
  const lastTrainedCountRef = useRef(0);
  const [mlInfo, setMlInfo] = useState({ uncertainty: null });
  const dqnRef = useRef(null);
  const pendingRewardRef = useRef(null);
  const lastTuneRef = useRef(0);
  const calibrationRef = useRef(loadCalibrationState());

  // Statistical ensemble baseline (Step 3)
  function normalize(arr) {
    const s = arr.reduce((a, b) => a + b, 0) || 1;
    return arr.map((v) => v / s);
  }

  const computeStatisticalPrediction = (history) => {
    const probs = combinedStatisticalProbs(history, {
      ewmaLambda: hyperparams.ewmaLambda,
    });
    const choice = probs.indexOf(Math.max(...probs));
    return { probs, choice };
  };

  function clampSimCount(n) {
    return Math.min(1000, Math.max(100, Math.round(n)));
  }

  const computeEnsemblePrediction = async (history) => {
    const t0 = performance.now();
    const stat = computeStatisticalPrediction(history);
    markovProbs(history);
    const mcMarkov = monteCarloMarkov(history, {
      numSims: clampSimCount(hyperparams.mcSamples),
    });
    let mlProbs = null;
    if (modelRef.current && history.length) {
      try {
        const mc = await predictWithMC(modelRef.current, history, {
          seqLen: 50,
          mcSamples: hyperparams.mcSamples,
        });
        setMlInfo({ uncertainty: mc.uncertainty });
        mlProbs = mc.probs;
      } catch (e) {
        /* ignore */
      }
    }
    if (!dqnRef.current) dqnRef.current = loadDQN();
    const dqn = dqnRef.current;
    const stateVec = [
      ...stat.probs,
      ...(mlProbs || [0.25, 0.25, 0.25, 0.25]),
      ...mcMarkov,
    ];
    dqn.pickAction(stateVec); // action selection internal
    let blended = blendProbs(
      { stats: stat.probs, ml: mlProbs, mcMarkov },
      dqn.weights,
      hyperparams
    );
    blended = calibrateProbs(blended, calibrationRef.current, hyperparams);
    const choice = blended.indexOf(Math.max(...blended));
    pendingRewardRef.current = { dqn, beforeState: stateVec, probs: blended };
    const dt = performance.now() - t0;
    if (dt > 140 && hyperparams.mcSamples > 16) {
      // adaptively reduce MC samples to recover performance
      setHyperparams((h) => ({
        ...h,
        mcSamples: Math.max(8, Math.floor(h.mcSamples / 2)),
      }));
    }
    return {
      probs: blended,
      choice,
      meta: { baseline: history.length < 10, dt },
    };
  };

  const debouncedRecomputeRef = useRef(
    debounce(async (hist) => {
      try {
        const p = await computeEnsemblePrediction(hist);
        setCurrentPrediction(p);
      } catch (e) {
        setAppError(`Prediction error: ${e.message}`);
      }
    }, 180)
  );

  // On mount, reconcile predictions length with spins (if mismatch due to prior version changes)
  useEffect(() => {
    if (predictions.length > spins.length) {
      // Trim predictions
      setPredictions((p) => p.slice(0, spins.length));
    } else if (predictions.length < spins.length) {
      // Fill missing with uniform placeholders (legacy spins before predictions existed)
      const diff = spins.length - predictions.length;
      const fillers = Array.from({ length: diff }, () => ({
        probs: [0.25, 0.25, 0.25, 0.25],
        predicted: Math.floor(Math.random() * 4),
      }));
      setPredictions((p) => [...p, ...fillers]);
    }
    // Compute current prediction for next spin
    (async () => {
      setCurrentPrediction(await computeEnsemblePrediction(spins));
    })();
  }, []); // run once

  // Persist states when they change
  useEffect(() => {
    saveToStorage(SPINS_KEY, spins);
  }, [spins]);
  useEffect(() => {
    saveToStorage(PREDICTIONS_KEY, predictions);
  }, [predictions]);
  useEffect(() => {
    saveToStorage(HYPERPARAMS_KEY, hyperparams);
  }, [hyperparams]);
  useEffect(() => {
    saveToStorage(DIAGNOSTICS_KEY, diagnostics);
  }, [diagnostics]);
  useEffect(() => {
    saveToStorage(VIEWWINDOW_KEY, viewWindow);
  }, [viewWindow]);

  // Flush buffered storage on unload / visibility hidden
  useEffect(() => {
    const flush = () => flushStorageWrites();
    window.addEventListener("beforeunload", flush);
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") flush();
    });
    return () => {
      window.removeEventListener("beforeunload", flush);
      flush();
    };
  }, []);

  // Update current prediction whenever spins change
  useEffect(() => {
    debouncedRecomputeRef.current(spins);
  }, [spins, hyperparams.ewmaLambda, hyperparams.mcSamples]);

  // Load/create model on mount and perform initial training (with optional bootstrap simulation if empty)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const model = await loadOrCreateModel(50, hyperparams.dropoutRate);
      if (cancelled) return;
      modelRef.current = model;
      // Bootstrap training if little data (<60) by simulating extra spins for warm start (no persistence of sims)
      let trainHistory = spins.slice();
      if (trainHistory.length < 60) {
        // simulate ephemeral spins (not added to real history)
        const extra = [];
        for (let i = 0; i < 80; i++) extra.push(Math.floor(Math.random() * 4));
        trainHistory = trainHistory.concat(extra);
      }
      await trainIncremental(model, trainHistory, {
        seqLen: 50,
        epochs: 5,
        batchSize: 32,
        dropoutRate: hyperparams.dropoutRate,
      });
      lastTrainedCountRef.current = spins.length;
      if (!cancelled) {
        setCurrentPrediction(await computeEnsemblePrediction(spins));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Incremental retraining when new spins added (every 5 new spins to throttle)
  useEffect(() => {
    (async () => {
      if (!modelRef.current) return;
      if (spins.length - lastTrainedCountRef.current < 5) return;
      await trainIncremental(modelRef.current, spins, {
        seqLen: 50,
        epochs: 3,
        batchSize: 32,
      });
      lastTrainedCountRef.current = spins.length;
      setCurrentPrediction(await computeEnsemblePrediction(spins));
    })();
  }, [spins]);

  // DQN reward update after outcome
  useEffect(() => {
    if (!pendingRewardRef.current) return;
    const pr = pendingRewardRef.current;
    const idx = spins.length - 1;
    if (idx < 0) return;
    const actual = spins[idx];
    const reward = pr.probs[actual];
    pr.dqn.update(reward, pr.beforeState);
    calibrationRef.current = recordCalibration(calibrationRef.current, {
      probs: pr.probs,
      actual,
      predicted: pr.probs.indexOf(Math.max(...pr.probs)),
    });
    calibrationRef.current = adjustCalibration(calibrationRef.current);
    saveCalibrationState(calibrationRef.current);
    pendingRewardRef.current = null;
  }, [spins]);

  // Hyperparameter auto-tuning every 50 spins
  useEffect(() => {
    if (spins.length < 50) return;
    if (spins.length - lastTuneRef.current < 50) return;
    const tuned = autoTune(hyperparams, spins, predictions);
    lastTuneRef.current = spins.length;
    setHyperparams((h) => ({ ...h, ...tuned }));
  }, [spins]);

  const addSpin = async (value) => {
    try {
      const ensemblePred = await computeEnsemblePrediction(spins);
      setPredictions((prev) => [
        ...prev,
        { probs: ensemblePred.probs, predicted: ensemblePred.choice },
      ]);
      setSpins((prev) => [...prev, value]);
      const newLen = spins.length + 1;
      if (newLen >= 50 && newLen % 50 === 0) {
        const tuned = autoTune(
          hyperparams,
          [...spins, value],
          [
            ...predictions,
            { probs: ensemblePred.probs, predicted: ensemblePred.choice },
          ]
        );
        setHyperparams((h) => ({ ...h, ...tuned }));
      }
    } catch (e) {
      setAppError(`Add spin error: ${e.message}`);
    }
  };

  // Simulation now uses authentic roulette distribution (Zero ≈ 2.7%) from utils/simulate
  const simulateSpins = async (n = 10) => {
    const batch = genRouletteSpins(n);
    for (const v of batch) {
      await addSpin(v);
    }
  };

  const runTest = async (n = 500) => {
    await simulateSpins(n);
    const windows = [25, 50, 100, 250];
    const metrics = windows.map((w) => {
      const start = Math.max(0, spins.length - w);
      let correct = 0;
      let denom = 0;
      for (let i = start; i < spins.length; i++) {
        const pred = predictions[i];
        if (pred) {
          denom++;
          if (pred.predicted === spins[i]) correct++;
        }
      }
      return { window: w, accuracy: denom ? correct / denom : 0 };
    });
    console.table(metrics);
  };

  const reset = () => {
    setSpins([]);
    setPredictions([]);
    setDiagnostics([]);
    setCurrentPrediction({
      probs: [0.25, 0.25, 0.25, 0.25],
      choice: Math.floor(Math.random() * 4),
    });
  };

  const clearStorage = () => {
    try {
      localStorage.clear();
      reset();
    } catch (e) {
      setAppError(`Clear storage error: ${e.message}`);
    }
  };

  useEffect(() => {
    const handler = (e) => setAppError(`Storage error: ${e.detail}`);
    window.addEventListener("storage-error", handler);
    return () => window.removeEventListener("storage-error", handler);
  }, []);

  const exportCSV = () => {
    try {
      const header = [
        "index",
        "spin",
        "predicted",
        "p_zero",
        "p_d1",
        "p_d2",
        "p_d3",
      ].join(",");
      const rows = spins.map((s, i) => {
        const p = predictions[i];
        const probs = p ? p.probs : [0.25, 0.25, 0.25, 0.25];
        return [
          i + 1,
          s,
          p ? p.predicted : "",
          ...probs.map((x) => x.toFixed(6)),
        ].join(",");
      });
      const blob = new Blob([header + "\n" + rows.join("\n")], {
        type: "text/csv",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "roulette_history.csv";
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setAppError(`Export error: ${e.message}`);
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Roulette Dozen Predictor</h1>
        <p className="subtitle">
          Autonomous Ensemble ML Predictor (Prototype Stage)
        </p>
        {appError && (
          <div className="app-error-banner" onClick={() => setAppError(null)}>
            {appError} (click to dismiss)
          </div>
        )}
      </header>
      <main className="grid-layout">
        <section className="panel">
          <SpinInput onAdd={addSpin} />
          <ControlsBar
            onSimulate={simulateSpins}
            onReset={reset}
            onClear={clearStorage}
            onExport={exportCSV}
            onTest={runTest}
          />
          <PredictionCard
            prediction={currentPrediction}
            uncertainty={mlInfo.uncertainty}
          />
        </section>
        <section className="panel">
          <HistoryTable spins={spins} predictions={predictions} />
        </section>
        <section className="panel wide">
          <DiagnosticsChart
            spins={spins}
            predictions={predictions}
            windowSize={viewWindow}
            onWindowChange={setViewWindow}
          />
        </section>
      </main>
      <footer className="footer">
        &copy; {new Date().getFullYear()} Roulette Dozen Predictor
      </footer>
    </div>
  );
}
