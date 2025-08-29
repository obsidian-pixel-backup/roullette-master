import React, { useMemo } from "react";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
} from "chart.js";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend
);

const presetWindows = [10, 25, 50, 100, 250, 500];

// Compute rolling Brier inside the displayed subset (subset already sliced)
function computeBrierSeries(subSpins, subPreds, windowSize) {
  if (!subSpins.length) return [];
  const series = [];
  for (let i = 0; i < subSpins.length; i++) {
    const start = Math.max(0, i - windowSize + 1);
    let denom = 0;
    let brierSum = 0;
    for (let j = start; j <= i; j++) {
      const pred = subPreds[j];
      if (pred) {
        denom++;
        const probs = pred.probs;
        const actual = subSpins[j];
        let s = 0;
        for (let k = 0; k < probs.length; k++) {
          const ok = actual === k ? 1 : 0;
          const diff = probs[k] - ok;
          s += diff * diff;
        }
        brierSum += s / probs.length;
      }
    }
    series.push(denom ? brierSum / denom : 0);
  }
  return series;
}

export default function DiagnosticsChart({
  spins,
  predictions,
  windowSize,
  onWindowChange,
}) {
  const total = spins.length || 1;
  // Slice to last N spins for display only
  const displayCount = Math.min(windowSize, spins.length);
  const startIndex = Math.max(0, spins.length - displayCount);
  const subSpins = spins.slice(startIndex);
  const subPreds = predictions.slice(startIndex);

  const accuracySeries = useMemo(() => {
    if (!subSpins.length) return [];
    const arr = [];
    for (let i = 0; i < subSpins.length; i++) {
      const start = Math.max(0, i - windowSize + 1);
      let correct = 0;
      let denom = 0;
      for (let j = start; j <= i; j++) {
        const pred = subPreds[j];
        if (pred) {
          denom++;
          if (pred.predicted === subSpins[j]) correct++;
        }
      }
      arr.push(denom ? correct / denom : 0);
    }
    return arr;
  }, [subSpins, subPreds, windowSize]);

  const brierSeries = useMemo(
    () => computeBrierSeries(subSpins, subPreds, windowSize),
    [subSpins, subPreds, windowSize]
  );

  const latestAcc = accuracySeries[accuracySeries.length - 1] ?? 0;
  const latestBrier = brierSeries[brierSeries.length - 1] ?? 0;
  let alertMsg = null;
  if (accuracySeries.length > 30) {
    if (latestAcc < 0.3) alertMsg = "Low accuracy";
    else if (latestBrier > 0.3) alertMsg = "High Brier (overconfidence)";
  }

  const data = {
    labels: accuracySeries.map((_, i) => startIndex + i + 1),
    datasets: [
      {
        label: `Accuracy (win ${windowSize})`,
        data: accuracySeries,
        borderColor: "#00FF00",
        backgroundColor: "rgba(0,255,0,0.08)",
        tension: 0.2,
        pointRadius: 0,
        yAxisID: "y1",
      },
      {
        label: `Brier (win ${windowSize})`,
        data: brierSeries,
        borderColor: "#ff9900",
        backgroundColor: "rgba(255,153,0,0.15)",
        tension: 0.2,
        pointRadius: 0,
        yAxisID: "y2",
      },
    ],
  };

  return (
    <div className="card diagnostics-card">
      <h3>Diagnostics</h3>
      <div className="window-controls">
        <div className="preset-buttons">
          {presetWindows.map((w) => (
            <button
              key={w}
              className={w === windowSize ? "active" : ""}
              onClick={() => onWindowChange(w)}
            >
              {w}
            </button>
          ))}
          <button
            className={windowSize === total ? "active" : ""}
            onClick={() => onWindowChange(total)}
          >
            All
          </button>
        </div>
        <div className="slider-row">
          <input
            type="range"
            min={1}
            max={total}
            value={Math.min(windowSize, total)}
            onChange={(e) => onWindowChange(parseInt(e.target.value, 10))}
          />
          <span>{windowSize}</span>
        </div>
      </div>
      <div className="chart-wrapper scrollable-chart">
        {alertMsg && <div className="diag-alert">{alertMsg}</div>}
        <div
          className="chart-scroll-inner"
          style={{ width: Math.max(400, accuracySeries.length * 14) }}
        >
          <Line
            data={data}
            options={{
              responsive: false,
              maintainAspectRatio: false,
              animation: false,
              plugins: {
                legend: { labels: { color: "#eee", boxWidth: 12 } },
                tooltip: { mode: "index" },
              },
              scales: {
                x: { ticks: { color: "#999" }, grid: { color: "#222" } },
                y1: {
                  type: "linear",
                  position: "left",
                  ticks: { color: "#999" },
                  grid: { color: "#222" },
                  min: 0,
                  max: 1,
                },
                y2: {
                  type: "linear",
                  position: "right",
                  ticks: { color: "#999" },
                  grid: { drawOnChartArea: false },
                  min: 0,
                  max: 0.6,
                },
              },
            }}
          />
        </div>
      </div>
    </div>
  );
}
