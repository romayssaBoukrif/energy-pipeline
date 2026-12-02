import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Config:
    data_dir: Path
    region_code: str
    latitude: float
    longitude: float


def load_config(path: Path | None = None) -> Config:
    """Load the settings.DATA_DIR, whenset, winsoverthevalueinthefile."""
    path = path or DEFAULT_CONFIG_PATH

    with open(path, "rb") as file:
        raw = tomllib.load(file)

    data_dir = Path(os.environ.get("DATA_DIR") or raw["paths"]["data_dir"])

    if not data_dir.is_absolute():
        data_dir = path.parent / data_dir

    return Config(
        data_dir=data_dir,
        region_code=str(raw["consumption"]["region_code"]),
        latitude=float(raw["weather"]["latitude"]),
        longitude=float(raw["weather"]["longitude"]),
    )
