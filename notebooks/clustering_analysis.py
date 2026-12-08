"""Interpret the saved KMeans models for TP4, Exercise F.

Copy the kmeans_k4 Run ID from the MLflow interface, then run from the project:
    uv run python notebooks/clustering_analysis.py --k4-run-id RUN_ID

"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from energy_pipeline import features
from energy_pipeline.config import PROJECT_ROOT
from energy_pipeline.train import CLUSTERING_NAME, TRACKING_URI, load_hourly

METRICS = ["silhouette", "davies_bouldin", "stability_ari", "smallest_cluster_days"]


def load_saved_models(client: MlflowClient, k4_run_id: str):
    """Load the registered k=2 model and the k=4 run chosen in the interface."""
    versions = client.search_model_versions(
        f"name = '{CLUSTERING_NAME}'",
        order_by=["version_number DESC"],
        max_results=1,
    )
    if not versions:
        raise RuntimeError("No registered clustering model. Complete Part C first.")

    version = versions[0]
    run2 = client.get_run(version.run_id)
    if version.status != "READY" or run2.data.params.get("n_clusters") != "2":
        raise RuntimeError("This exercise expects the registered model to be a ready k=2 model.")

    run4 = client.get_run(k4_run_id)
    if (
        run4.info.status != "FINISHED"
        or run4.info.experiment_id != run2.info.experiment_id
        or run4.data.params.get("model") != "kmeans"
        or run4.data.params.get("n_clusters") != "4"
    ):
        raise ValueError("The selected run must be a completed k=4 KMeans run in daily-profiles.")

    uri2 = f"models:/{CLUSTERING_NAME}/latest"
    print(f"Registered model: {uri2}; run {run2.info.run_id}")
    print(f"k=4 model: runs:/{k4_run_id}/model; run {run4.info.run_id}")
    return [
        (2, mlflow.sklearn.load_model(uri2), run2),
        (4, mlflow.sklearn.load_model(f"runs:/{k4_run_id}/model"), run4),
    ]


def save_profile_plot(means: pd.DataFrame, summary: pd.DataFrame, path: Path, k: int):
    """Plot all 24 hourly means, keeping the relative-consumption scale explicit."""
    figure, axis = plt.subplots(figsize=(11, 6))
    try:
        for cluster, profile in means.iterrows():
            row = summary.loc[cluster]
            label = f"Groupe {cluster}: {row['name']} ({int(row['days'])} jours)"
            axis.plot(range(24), profile.to_numpy(), marker="o", markersize=3, label=label)
        axis.axhline(1, color="grey", linestyle="--", linewidth=1)
        axis.set(
            title=f"Profils journaliers moyens - k={k}",
            xlabel="Heure locale (Europe/Paris)",
            ylabel="Consommation / moyenne du jour",
            xticks=range(0, 24, 2),
        )
        axis.grid(alpha=0.25)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18))
        figure.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def analyse_groups(profiles: pd.DataFrame, model, k: int, output_dir: Path):
    """Cross predicted groups with month/day type and describe their mean shapes."""
    labels = pd.Series(model.predict(profiles), index=profiles.index, name="cluster")
    means = profiles.groupby(labels).mean()
    months = pd.Series(profiles.index.month, index=profiles.index, name="month")
    day_types = pd.Series(
        ["Weekend" if day >= 5 else "Weekday" for day in profiles.index.dayofweek],
        index=profiles.index,
        name="day_type",
    )

    month_counts = pd.crosstab(labels, months).reindex(columns=range(1, 13), fill_value=0)
    day_counts = pd.crosstab(labels, day_types).reindex(
        columns=["Weekday", "Weekend"], fill_value=0
    )
    # Each column sums to 100: compare groups within a month or a day type.
    month_percentages = (
        month_counts.div(month_counts.sum(axis=0).replace(0, float("nan")), axis="columns") * 100
    )
    day_percentages = (
        day_counts.div(day_counts.sum(axis=0).replace(0, float("nan")), axis="columns") * 100
    )

    summary = pd.DataFrame(
        {
            "days": labels.value_counts(),
            "peak_hour": means.idxmax(axis=1).str[1:].astype(int),
            "peak_ratio": means.max(axis=1),
            "weekend_pct": day_counts["Weekend"] / day_counts.sum(axis=1) * 100,
        }
    ).sort_index()
    summary.index.name = "cluster"
    # Factual descriptions of the curves, to refine after inspecting the crosstabs.
    summary["name"] = [
        f"Pointe a {int(row.peak_hour):02d} h ({row.peak_ratio:.2f} fois la moyenne)"
        for row in summary.itertuples()
    ]

    destination = output_dir / f"k{k}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "month_counts": month_counts,
        "month_percentages": month_percentages,
        "day_type_counts": day_counts,
        "day_type_percentages": day_percentages,
        "cluster_summary": summary,
        "mean_profiles": means,
    }.items():
        table.to_csv(destination / f"{name}.csv", encoding="utf-8-sig")
    save_profile_plot(means, summary, destination / "mean_profiles.png", k)

    print(f"\n--- k={k}: resume des groupes ---")
    print(summary.round(3).to_string())
    print("\nNombre de jours par mois :")
    print(month_counts.to_string())
    print("\nRepartition des groupes dans chaque mois (%) :")
    print(month_percentages.round(1).to_string())
    print("\nNombre de jours de semaine et de week-end :")
    print(day_counts.to_string())
    print("\nRepartition des groupes dans chaque type de jour (%) :")
    print(day_percentages.round(1).to_string())


def main():
    parser = argparse.ArgumentParser(description="Interpret the saved k=2 and k=4 clusterings.")
    parser.add_argument(
        "--k4-run-id", required=True, help="kmeans_k4 Run ID copied from the MLflow interface."
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "clustering")
    args = parser.parse_args()

    plt.switch_backend("Agg")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    saved_models = load_saved_models(client, args.k4_run_id)
    profiles = features.daily_profiles(load_hourly())
    if profiles.empty:
        raise RuntimeError("No complete 24-hour day is available.")
    profiles.index = pd.to_datetime(profiles.index)
    profiles.index.name = "date"
    output_dir = args.output_dir.expanduser().resolve()

    print(
        f"\n{len(profiles)} profils, du {profiles.index.min().date()} "
        f"au {profiles.index.max().date()}"
    )
    print("Les courbes representent des formes normalisees, pas des niveaux en MW.")
    comparisons = []
    for k, model, run in saved_models:
        recorded_days = int(run.data.params.get("days", 0))
        if recorded_days != len(profiles):
            print(
                f"Note k={k}: {recorded_days} jours lors de l'entrainement, "
                f"{len(profiles)} jours analyses. Les metriques MLflow concernent l'ancien jeu."
            )
        analyse_groups(profiles, model, k, output_dir)
        comparisons.append(
            {
                "k": k,
                "run_id": run.info.run_id,
                "recorded_days": recorded_days,
                "analysed_days": len(profiles),
                **{metric: run.data.metrics.get(metric, float("nan")) for metric in METRICS},
            }
        )

    comparison = pd.DataFrame(comparisons).set_index("k")
    comparison.to_csv(output_dir / "model_comparison.csv", encoding="utf-8-sig")
    print("\nMetriques enregistrees lors des entrainements :")
    print(comparison[METRICS].round(3).to_string())
    print("\nPour le choix metier, comparer la lisibilite et l'utilite des profils de k=2 et k=4.")
    print("Les numeros des groupes ne se correspondent pas automatiquement entre les modeles.")
    print("Les noms proposes decrivent les courbes et peuvent etre affines avec les tableaux.")
    print(f"Resultats : {output_dir}")


if __name__ == "__main__":
    main()
