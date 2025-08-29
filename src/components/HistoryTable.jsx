import React from "react";

const labelMap = ["0", "1st", "2nd", "3rd"];

export default function HistoryTable({ spins, predictions }) {
  // Render newest first without mutating original arrays
  const rows = [];
  for (let i = spins.length - 1; i >= 0; i--) {
    const s = spins[i];
    const pred = predictions[i];
    const match = pred && pred.predicted === s;
    rows.push(
      <tr key={i}>
        <td>{i + 1}</td>
        <td className={s === 0 ? "zero-cell" : "dozen-cell"}>{labelMap[s]}</td>
        <td
          className={
            pred ? (pred.predicted === 0 ? "zero-cell" : "pred-cell") : ""
          }
        >
          {pred ? labelMap[pred.predicted] : "-"}
        </td>
        <td className={match ? "match-yes" : "match-no"}>
          {pred ? (match ? "Yes" : "No") : "-"}
        </td>
      </tr>
    );
  }
  return (
    <div className="card history-card">
      <h3>History ({spins.length})</h3>
      <div className="history-table-wrapper">
        <table className="history-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Actual</th>
              <th>Pred</th>
              <th>Match</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </div>
  );
}
