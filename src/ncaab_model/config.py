from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    raw_data: Path
    processed_data: Path
    models: Path
    reports: Path


@dataclass(frozen=True)
class ModelConfig:
    min_games: int
    rolling_window: int
    elo_k: float
    elo_home_advantage: float


@dataclass(frozen=True)
class TrainConfig:
    paths: Paths
    model: ModelConfig


def default_paths(project_root: Path) -> Paths:
    return Paths(
        project_root=project_root,
        raw_data=project_root / "data" / "raw",
        processed_data=project_root / "data" / "processed",
        models=project_root / "models",
        reports=project_root / "reports",
    )
