"""Copy the registered models out of MLflow into the folder models/, for the deployed app.

python -m energy_pipeline.export_models

The app online has no access to the MLflow database on your laptop. It reads two small files
that are committed to Git: the model, and a card saying where it comes from.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow

from energy_pipeline.config import PROJECT_ROOT
from energy_pipeline.train import CLASSIFIER_NAME, CLUSTERING_NAME, TRACKING_URI

logger = logging.getLogger("energy_pipeline")
MODELS_DIR = PROJECT_ROOT / "models"


def export(name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Save the latest registered version of `name` as models/<name>.joblib with a JSON card."""
    client = mlflow.MlflowClient()
    version = max(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    run = client.get_run(version.run_id)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(model, model_path)
    card = {
        "name": name,
        "version": int(version.version),
        "run_id": version.run_id,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "params": dict(run.data.params),
        "metrics": {key: round(value, 4) for key, value in run.data.metrics.items()},
    }
    (models_dir / f"{name}.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    logger.info("exported %s version %s to %s", name, version.version, model_path)
    return model_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    for name in (CLASSIFIER_NAME, CLUSTERING_NAME):
        export(name)


if __name__ == "__main__":
    main()
