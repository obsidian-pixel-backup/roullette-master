# Roulette Dozen Predictor

Autonomous browser-based roulette dozen predictor. Blends statistical models (Bayesian Dirichlet, Markov transitions, streak heuristic, EWMA), a CNN+LSTM TensorFlow.js model with MC Dropout uncertainty, Monte Carlo Markov simulation, DQN adaptive weighting, and calibration (Brier-based temperature + shrinkage+clamp) into a self-tuning ensemble.

## Features

- Four-way outcome modeling: Zero + 3 dozens
- Ensemble: Stats + Deep CNN+LSTM + Monte Carlo transition sims
- Adaptive tabular DQN weights the sources (logit space) + auto-tune every 50 spins
- Probability calibration layer (temperature, shrink-to-uniform, clamp) guided by rolling Brier
- MC Dropout predictive uncertainty (σ) displayed
- Rolling Accuracy & Brier diagnostics with alerts (low accuracy / high Brier)
- Debounced prediction recompute for UI responsiveness
- Persistent state: spins, predictions, hyperparams, calibration, DQN, model in localStorage
- CSV export & 500-spin stress test harness (console metrics)
- Dark fintech UI: gradients, glow effects, responsive layout, custom slider styling

## Quick Start

```bash
npm install
npm run dev
```

Open the local dev URL (Vite default http://localhost:5173).

Production build:

```bash
npm run build
npm run preview
```

## Using the App

1. Add real spins using the selector (0 = Zero; 1/2/3 = dozens).
2. Or simulate spins (Simulate / 500 Test) to generate data & trigger auto-tuning.
3. View current calibrated probabilities & suggestion (Zero flagged as caution bet avoidance).
4. Monitor Accuracy & Brier with window slider or preset buttons—updates are instantaneous (no retraining).
5. Export CSV for offline analysis (contains per-spin probabilities & predictions).

## Ensemble Pipeline

```
History -> Statistical Probs (Dirichlet + Markov + Streak + EWMA)
	-> ML CNN+LSTM (MC Dropout) + Uncertainty
	-> Monte Carlo Markov Sims
	-> DQN Weight Selection (action)
	-> Logit Blend -> Calibration (Temp + Shrink + Clamp)
	-> Final Probabilities & Choice
Outcome -> DQN Reward & Calibration Record -> Periodic Auto-Tune (every 50 spins)
```

## Auto-Tuning & Calibration

- Auto-tune adapts hyperparams (EWMA lambda, temperature, clamp bounds) per 50-spin interval.
- Calibration monitors rolling Brier (100-sample window) to adjust temperature & shrinkage.
- DQN reward equals probability assigned to the realized outcome (proper scoring incentive).

## Tech Stack

- React 18 + Vite
- TensorFlow.js (Conv1D + LSTM + Dropout) persisted via localStorage
- Chart.js + react-chartjs-2
- Lodash (debounce)
- LocalStorage (JSON) for all states + tfjs `localstorage://` model

## Performance Notes

- Debounced recompute (≈180–200ms) prevents UI thrash on rapid batch inserts.
- Incremental retrain every 5 spins (throttled) keeps model adaptive without blocking.
- Bundle is large due to TF.js; potential improvements: code-split model logic via dynamic import.

## Deployment

Static hosting: deploy `dist/` after `npm run build` to Netlify, Vercel, GitHub Pages, S3, etc.
If size warning matters, explore Rollup manualChunks or dynamic imports for TF.

## Future Enhancements

- Reliability diagram & ECE metrics
- Advanced RL (e.g., PPO / SAC) for weighting decisions
- Statistical bias detection & significance alerts
- PWA (offline caching, installable)
- Multi-session analytics dashboard (persisted model improvement curves)

## Disclaimer

Educational / experimental prototype. Roulette outcomes are random; no guarantee of profit.

## License

MIT
