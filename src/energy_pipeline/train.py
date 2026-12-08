"""Train and track the models of TP4 with MLflow.

python -m energy_pipeline.train classify     high-demand day: yes or no
python -m energy_pipeline.train cluster      groups of days with a similar daily rhythm

Look at the runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import logging
from itertools import combinations

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from energy_pipeline import features, kpis
from energy_pipeline.config import PROJECT_ROOT, load_config
from energy_pipeline.pipeline import OUTPUT_NAME

logger = logging.getLogger("energy_pipeline")

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
CLASSIFIER_NAME = "high-demand-classifier"
CLUSTERING_NAME = "daily-profile-clusters"
RANDOM_STATE = 42
# MLflow saves scikit-learn models in a format that refuses to load unknown object types.
# Tree-based models contain this one; we list it because we created these files ourselves.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

# name -> (estimator class, list of parameter sets to try)
CLASSIFIER_GRID = {
    "baseline": (DummyClassifier, [{"strategy": "prior"}]),
    "logistic_regression": (LogisticRegression, [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]),
    "random_forest": (
        RandomForestClassifier,
        [
            {"n_estimators": 200, "max_depth": 4, "random_state": RANDOM_STATE},
            {"n_estimators": 200, "max_depth": None, "random_state": RANDOM_STATE},
        ],
    ),
    "gradient_boosting": (
        GradientBoostingClassifier,
        [
            {"n_estimators": 100, "learning_rate": 0.1, "random_state": RANDOM_STATE},
            {"n_estimators": 300, "learning_rate": 0.05, "random_state": RANDOM_STATE},
        ],
    ),
    "knn": (
        KNeighborsClassifier,
        [
            {"n_neighbors": 5, "algorithm": "brute"},
            {"n_neighbors": 15, "algorithm": "brute"},
        ],
    ),
}
CLUSTER_COUNTS = [2, 3, 4, 5, 6]
STABILITY_SEEDS = [0, 1, 2, 3, 4]


def load_hourly() -> pd.DataFrame:
    path = load_config().data_dir / "processed" / OUTPUT_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the pipeline first (TP2).")
    return pd.read_parquet(path)


def classification_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def run_classification(hourly: pd.DataFrame, experiment: str = "high-demand-day") -> pd.DataFrame:
    """Train every model of the grid, one MLflow run each. Returns one row per run."""
    daily = kpis.daily_summary(hourly)
    table = features.build_daily_features(daily)
    train, test = features.time_split(table)
    y_train, y_test, threshold = features.make_target(train, test)
    x_train, x_test = train[features.CLASSIFIER_FEATURES], test[features.CLASSIFIER_FEATURES]

    mlflow.set_experiment(experiment)
    results = []
    for name, (estimator_class, parameter_sets) in CLASSIFIER_GRID.items():
        for params in parameter_sets:
            with mlflow.start_run(run_name=name) as run:
                model = Pipeline(
                    [("scale", StandardScaler()), ("model", estimator_class(**params))]
                )
                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)
                metrics = classification_metrics(y_test, y_pred, model.predict_proba(x_test)[:, 1])
                mlflow.log_params({"model": name, **params})
                mlflow.log_params(
                    {
                        "threshold_mw": round(threshold, 1),
                        "train_from": str(train["date"].min()),
                        "train_to": str(train["date"].max()),
                        "test_from": str(test["date"].min()),
                        "test_to": str(test["date"].max()),
                    }
                )
                mlflow.log_metrics(metrics)
                display = ConfusionMatrixDisplay.from_predictions(
                    y_test,
                    y_pred,
                    labels=[0, 1],
                    display_labels=["Ordinary", "High demand"],
                    values_format="d",
                )
                try:
                    mlflow.log_figure(display.figure_, "confusion_matrix.png")
                finally:
                    plt.close(display.figure_)
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(x_train, model.predict(x_train)),
                    input_example=x_train.head(3),
                    skops_trusted_types=TRUSTED_TYPES,
                )
                results.append({"run_id": run.info.run_id, "model": name, **params, **metrics})
                logger.info(
                    "%s %s f1=%.3f auc=%.3f", name, params, metrics["f1"], metrics["roc_auc"]
                )
    return pd.DataFrame(results)


def stability(profiles: pd.DataFrame, n_clusters: int, model=None) -> float:
    """Mean agreement (adjusted Rand index) between clusterings started from different seeds.

    1.0 means the same groups every time; values well below 1 mean the groups are fragile.
    """
    if model is None:
        model = KMeans(n_clusters=n_clusters, n_init=10)
    labelings = [
        clone(model).set_params(random_state=seed).fit_predict(profiles) for seed in STABILITY_SEEDS
    ]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labelings, 2)]))


def run_clustering(hourly: pd.DataFrame, experiment: str = "daily-profiles") -> pd.DataFrame:
    """Cluster the daily profiles for several numbers of clusters, one MLflow run each."""
    profiles = features.daily_profiles(hourly)

    mlflow.set_experiment(experiment)
    results = []
    for n_clusters in CLUSTER_COUNTS:
        models = {
            "kmeans": KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE),
            "gaussian_mixture": GaussianMixture(
                n_components=n_clusters, n_init=10, random_state=RANDOM_STATE
            ),
        }
        for name, model in models.items():
            with mlflow.start_run(run_name=f"{name}_k{n_clusters}") as run:
                labels = model.fit_predict(profiles)
                sizes = np.bincount(labels, minlength=n_clusters)
                metrics = {
                    "silhouette": silhouette_score(profiles, labels),
                    "davies_bouldin": davies_bouldin_score(profiles, labels),
                    "stability_ari": stability(profiles, n_clusters, model),
                    "smallest_cluster_days": int(sizes.min()),
                }
                mlflow.log_params(
                    {
                        "model": name,
                        "n_clusters": n_clusters,
                        "days": len(profiles),
                        **model.get_params(),
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(profiles, labels),
                    input_example=profiles.head(3),
                )
                results.append(
                    {"run_id": run.info.run_id, "model": name, "n_clusters": n_clusters, **metrics}
                )
                logger.info(
                    "%s k=%d silhouette=%.3f davies_bouldin=%.3f stability=%.3f smallest=%d",
                    name,
                    n_clusters,
                    metrics["silhouette"],
                    metrics["davies_bouldin"],
                    metrics["stability_ari"],
                    sizes.min(),
                )
    return pd.DataFrame(results)


def choose_clustering(results: pd.DataFrame, min_stability: float = 0.9, min_days: int = 20):
    """Best silhouette among the runs that are stable and have no tiny cluster."""
    admissible = results[
        (results["stability_ari"] >= min_stability) & (results["smallest_cluster_days"] >= min_days)
    ]
    pool = admissible if not admissible.empty else results
    return pool.sort_values("silhouette", ascending=False).iloc[0]


def register(run_id: str, name: str) -> int:
    """Put the model of this run in the registry. Returns its version number."""
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    return int(version.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and track the TP4 models.")
    parser.add_argument("task", choices=["classify", "cluster"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    hourly = load_hourly()

    if args.task == "classify":
        results = run_classification(hourly)
        best = results.sort_values("f1", ascending=False).iloc[0]
        version = register(best["run_id"], CLASSIFIER_NAME)
        logger.info("registered %s version %d: %s (f1=%.3f)",
                    CLASSIFIER_NAME, version, best["model"], best["f1"])  # fmt: skip
    else:
        results = run_clustering(hourly)
        best = choose_clustering(results)
        version = register(best["run_id"], CLUSTERING_NAME)
        logger.info(
            "registered %s version %d: %s k=%d (silhouette=%.3f)",
            CLUSTERING_NAME,
            version,
            best["model"],
            best["n_clusters"],
            best["silhouette"],
        )  # fmt: skip


if __name__ == "__main__":
    main()
