import React, { useState } from "react";

export default function ControlsBar({
  onSimulate,
  onReset,
  onClear,
  onExport,
  onTest,
}) {
  const [count, setCount] = useState(10);
  return (
    <div className="card controls-card">
      <h3>Controls</h3>
      <div className="controls-row">
        <input
          type="number"
          value={count}
          min={1}
          max={1000}
          onChange={(e) => setCount(parseInt(e.target.value, 10) || 0)}
        />
        <button onClick={() => onSimulate(count)}>Simulate</button>
        <button onClick={onReset}>Reset</button>
        <button onClick={onExport}>Export CSV</button>
        <button onClick={() => onTest && onTest(500)}>Run 500 Test</button>
        <button
          className="danger"
          onClick={() => {
            if (window.confirm("Really clear ALL stored data?")) onClear();
          }}
        >
          Clear Storage
        </button>
      </div>
    </div>
  );
}
