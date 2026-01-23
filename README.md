# NCAA-MODEL

A professional, sharp NCAA men’s basketball (NCAAB) modeling starter kit. This repository is a **clean, production-oriented scaffold** for building a predictive model with reproducible data ingestion, feature engineering, and evaluation.

## Goals

- **Reliable data ingestion** with validation and schema checks.
- **Repeatable feature engineering** (pace, efficiency, rest, form, strength of schedule).
- **Transparent models** (baseline Elo + margin models) with clear evaluation metrics.
- **Reproducible workflows** via configuration and deterministic outputs.

## Project Layout

```
.
├── configs/                # YAML config files
├── data/                   # Raw/processed data (kept out of git)
├── models/                 # Trained models (kept out of git)
├── reports/                # Evaluation outputs and diagnostics
└── src/
    └── ncaab_model/        # Source package
```

## Quick Start

1. **Install dependencies**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

2. **Prepare data**

Place a CSV file at `data/raw/games.csv` with, at minimum, these columns:

- `date` (YYYY-MM-DD)
- `home_team`
- `away_team`
- `home_score`
- `away_score`

3. **Run a baseline pipeline**

```bash
python -m ncaab_model.train --config configs/default.yaml
```

## What’s Included

- **Schema validation** for raw game data.
- **Feature engineering**: rolling averages, rest days, margin, win/loss.
- **Baseline Elo ratings** for team strength.
- **Margin model** for predicting point spread.

## Next Steps to Make It “Sharp”

- Add **player-level inputs** (injuries, minutes, usage).
- Incorporate **market data** (closing lines, totals).
- Build **schedule-adjusted efficiency** (possession-based).
- Calibrate with **time-decay weighting** and **game importance**.
- Add **backtest framework** with betting ROI, CLV, and bankroll sim.

## API Keys & Secrets (CBBD, OpenAI, SportsData, SportsRadar)

**Do not share your API keys here or commit them to git.** Use environment variables or a local `.env` file that stays on your machine.

Recommended environment variables:

- `CBBD_API_KEY`
- `OPENAI_API_KEY`
- `SPORTSDATA_API_KEY`
- `SPORTSRADAR_API_KEY`

Example (shell):

```bash
export CBBD_API_KEY="your_key_here"
export OPENAI_API_KEY="your_key_here"
export SPORTSDATA_API_KEY="your_key_here"
export SPORTSRADAR_API_KEY="your_key_here"
```

If you prefer a `.env` file, copy `.env.example` to `.env` and fill in the values. The `.env` file is ignored by git.

## Notes

This repo intentionally avoids bundling data. You can plug in sources like:
- NCAA box score feeds
- Sports-Reference
- KenPom (manual or licensed)
- Market data providers
