import pandas as pd

from energy_pipeline import train


def test_choose_clustering_prefers_stable_runs():
    results = pd.DataFrame(
        {
            "run_id": ["a", "b", "c"],
            "n_clusters": [2, 3, 6],
            "silhouette": [0.30, 0.35, 0.60],
            "stability_ari": [1.00, 0.95, 0.40],  # the best silhouette is unstable
            "smallest_cluster_days": [300, 200, 90],
        }
    )
    assert train.choose_clustering(results)["run_id"] == "b"
