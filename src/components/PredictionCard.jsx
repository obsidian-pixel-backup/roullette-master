import React from "react";

const labelMap = ["Zero", "1st Dozen", "2nd Dozen", "3rd Dozen"];

export default function PredictionCard({ prediction, uncertainty }) {
  if (!prediction)
    return (
      <div className="card">
        <h3>Prediction</h3>
        <p>No data yet.</p>
      </div>
    );
  const { probs, choice, meta } = prediction;
  const maxP = Math.max(...probs);
  const label = labelMap[choice];
  const suggestion =
    choice === 0
      ? "Avoid - Zero risk" // zero bucket suggested as caution
      : `Bet on ${label}`;
  return (
    <div className="card prediction-card">
      <h3>Prediction</h3>
      <div className="probs-row">
        {probs.map((p, i) => {
          const pct = (p * 100).toFixed(1);
          return (
            <div
              key={i}
              className={`prob-box ${i === choice ? "active" : ""}`}
              style={{ "--p": p }}
            >
              <span className="label">{labelMap[i]}</span>
              <span className="value">{pct}%</span>
              <div className="bar">
                <span />
              </div>
            </div>
          );
        })}
      </div>
      <div className="suggestion">
        <strong>{suggestion}</strong>{" "}
        {uncertainty != null && (
          <span style={{ color: "#888", fontSize: "0.7rem" }}>
            (uncertainty σ≈{uncertainty.toFixed(3)})
          </span>
        )}
        {meta?.baseline && (
          <span
            style={{ color: "#aa8800", fontSize: "0.65rem", marginLeft: 6 }}
          >
            (baseline)
          </span>
        )}
      </div>
    </div>
  );
}
