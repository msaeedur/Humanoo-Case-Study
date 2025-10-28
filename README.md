# toy-hybrid-drift-detector

Hybrid recommender that flags when real-world watch-time behaviour drifts away from model expectations.

## What it does
1. Creates 50 users + 100 short-form videos (CSV).
2. Trains a matrix-factorisation model on “historical” interactions.
3. Simulates a Gen-Z attention drop (30 % shorter watch fractions).
4. Compares predicted vs. observed watch fractions per cohort.
5. Uses a Kolmogorov–Smirnov test to quantify the shift.

## Quick start (uv)
For uv installation refer to this https://docs.astral.sh/uv/getting-started/installation/
```bash
uv venv
source .venv/bin/activate
uv sync                 # installs cornac, faker, pandas, numpy, scikit-learn
uv run python data.py   # generate toy data
uv run python train.py  # train MF model
uv run python detect_shift.py  # detect drift