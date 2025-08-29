import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./index.css";
import { initTFBackend } from "./tfBackend";

(async () => {
  try {
    await initTFBackend();
  } catch (e) {
    console.warn("TF backend init error", e);
  }
  createRoot(document.getElementById("root")).render(<App />);
})();
