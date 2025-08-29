import React from "react";

export default function SpinInput({ onAdd }) {
  return (
    <div className="card">
      <h3>Quick Add Spin</h3>
      <div className="quick-input-grid">
        <button
          type="button"
          onClick={() => onAdd(0)}
          className="quick-btn zero"
        >
          Zero
        </button>
        <button type="button" onClick={() => onAdd(1)} className="quick-btn d1">
          1st Dozen
        </button>
        <button type="button" onClick={() => onAdd(2)} className="quick-btn d2">
          2nd Dozen
        </button>
        <button type="button" onClick={() => onAdd(3)} className="quick-btn d3">
          3rd Dozen
        </button>
      </div>
    </div>
  );
}
