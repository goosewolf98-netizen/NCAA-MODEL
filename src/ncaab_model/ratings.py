from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EloConfig:
    k: float
    home_advantage: float


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def add_elo_ratings(games: pd.DataFrame, config: EloConfig) -> pd.DataFrame:
    games = games.copy()
    teams = pd.unique(games[["home_team", "away_team"]].values.ravel())
    ratings = {team: 1500.0 for team in teams}

    home_elos = []
    away_elos = []

    for _, row in games.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_rating = ratings[home] + config.home_advantage
        away_rating = ratings[away]

        expected_home = _expected_score(home_rating, away_rating)
        actual_home = 1.0 if row["home_score"] > row["away_score"] else 0.0

        ratings[home] += config.k * (actual_home - expected_home)
        ratings[away] += config.k * ((1 - actual_home) - (1 - expected_home))

        home_elos.append(home_rating)
        away_elos.append(away_rating)

    games["home_elo"] = home_elos
    games["away_elo"] = away_elos
    games["elo_diff"] = games["home_elo"] - games["away_elo"]
    return games
