from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
}


def load_games(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Game data not found at {path}")

    games = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(games.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns: {missing_str}")

    games = games.sort_values("date").reset_index(drop=True)
    return games


def add_outcomes(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()
    games["home_margin"] = games["home_score"] - games["away_score"]
    games["home_win"] = (games["home_margin"] > 0).astype(int)
    return games
