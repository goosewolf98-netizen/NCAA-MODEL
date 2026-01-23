from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RollingFeatureConfig:
    window: int


def add_rolling_team_features(games: pd.DataFrame, config: RollingFeatureConfig) -> pd.DataFrame:
    games = games.copy()
    games["home_team_game_index"] = games.groupby("home_team").cumcount()
    games["away_team_game_index"] = games.groupby("away_team").cumcount()

    def add_roll(team_col: str, score_col: str, prefix: str) -> None:
        rolling = (
            games.groupby(team_col)[score_col]
            .shift(1)
            .rolling(window=config.window, min_periods=1)
            .mean()
        )
        games[f"{prefix}_rolling_pts"] = rolling

    add_roll("home_team", "home_score", "home")
    add_roll("away_team", "away_score", "away")

    return games


def add_rest_days(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()

    def rest(team_col: str, prefix: str) -> None:
        last_date = games.groupby(team_col)["date"].shift(1)
        games[f"{prefix}_rest_days"] = (games["date"] - last_date).dt.days.fillna(7)

    rest("home_team", "home")
    rest("away_team", "away")
    return games
