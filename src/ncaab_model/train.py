from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from ncaab_model.config import ModelConfig, Paths, TrainConfig, default_paths
from ncaab_model.data import add_outcomes, load_games
from ncaab_model.features import RollingFeatureConfig, add_rest_days, add_rolling_team_features
from ncaab_model.ratings import EloConfig, add_elo_ratings


def load_config(path: Path) -> TrainConfig:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    project_root = Path(config.get("project_root", ".")).resolve()
    paths = default_paths(project_root)

    model_cfg = config.get("model", {})
    model = ModelConfig(
        min_games=int(model_cfg.get("min_games", 10)),
        rolling_window=int(model_cfg.get("rolling_window", 5)),
        elo_k=float(model_cfg.get("elo_k", 20.0)),
        elo_home_advantage=float(model_cfg.get("elo_home_advantage", 65.0)),
    )

    return TrainConfig(paths=paths, model=model)


def build_features(games: pd.DataFrame, config: TrainConfig) -> pd.DataFrame:
    games = add_outcomes(games)
    games = add_rolling_team_features(games, RollingFeatureConfig(window=config.model.rolling_window))
    games = add_rest_days(games)
    games = add_elo_ratings(games, EloConfig(k=config.model.elo_k, home_advantage=config.model.elo_home_advantage))
    return games


def train_margin_model(features: pd.DataFrame) -> dict[str, float]:
    feature_cols = [
        "home_elo",
        "away_elo",
        "elo_diff",
        "home_rolling_pts",
        "away_rolling_pts",
        "home_rest_days",
        "away_rest_days",
    ]
    train_data = features.dropna(subset=feature_cols + ["home_margin"])

    X = train_data[feature_cols]
    y = train_data["home_margin"]

    model = LinearRegression()
    model.fit(X, y)

    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)

    return {
        "mae": float(mae),
        "n_samples": int(len(train_data)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a baseline NCAAB model")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.paths.processed_data.mkdir(parents=True, exist_ok=True)
    cfg.paths.models.mkdir(parents=True, exist_ok=True)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)

    raw_games_path = cfg.paths.raw_data / "games.csv"
    games = load_games(raw_games_path)
    features = build_features(games, cfg)

    report = train_margin_model(features)
    report_path = cfg.paths.reports / "baseline_report.json"
    report_path.write_text(pd.Series(report).to_json(indent=2), encoding="utf-8")

    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
