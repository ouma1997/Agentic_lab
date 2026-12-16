"""Map the morphological landscape: embed objects by shape features, cluster, and summarize.

Usage: python embed_umap.py morphometrics.csv [--features a b c] [--clusters auto|K] [--out DIR]

Uses UMAP when umap-learn is installed, otherwise PCA. Clusters with k-means; with "auto",
k (2-6) maximizes the silhouette score. Writes embedding.csv (the table plus x, y, cluster),
embedding.png and cluster_summary.md next to the table, and prints the cluster summary.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DEFAULT_FEATURES = ["eq_diameter", "circularity", "solidity", "aspect_ratio", "sv_ratio", "mean_intensity"]


def embed(x: np.ndarray) -> tuple[np.ndarray, str]:
    if len(x) >= 15:
        try:
            import umap

            return umap.UMAP(n_neighbors=min(15, len(x) - 1), random_state=0).fit_transform(x), "UMAP"
        except ImportError:
            pass
    return PCA(n_components=2, random_state=0).fit_transform(x), "PCA"


def cluster(x: np.ndarray, k: str) -> np.ndarray:
    if k != "auto":
        return KMeans(int(k), n_init=10, random_state=0).fit_predict(x)
    if len(x) < 10:
        return np.zeros(len(x), dtype=int)
    best = max(range(2, min(6, len(x) - 1) + 1),
               key=lambda n: silhouette_score(x, KMeans(n, n_init=10, random_state=0).fit_predict(x)))
    return KMeans(best, n_init=10, random_state=0).fit_predict(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("table")
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--clusters", default="auto")
    parser.add_argument("--out")
    args = parser.parse_args()
    path = Path(args.table)
    table = pd.read_csv(path)
    table = table[table["whole"].astype(bool)].reset_index(drop=True)
    features = [f for f in (args.features or DEFAULT_FEATURES) if f in table]
    if len(table) < 3 or not features:
        raise SystemExit(f"Need at least 3 whole objects and some of {DEFAULT_FEATURES}.")
    x = StandardScaler().fit_transform(table[features].fillna(table[features].median()))
    coords, method = embed(x)
    table["x"], table["y"], table["cluster"] = coords[:, 0], coords[:, 1], cluster(x, args.clusters)

    out = Path(args.out or path.parent)
    table.to_csv(out / "embedding.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, group in table.groupby("cluster"):
        ax.scatter(group["x"], group["y"], s=14, label=f"cluster {c} (n={len(group)})")
    ax.set_title(f"{method} of {len(table)} objects on {', '.join(features)}", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "embedding.png", dpi=150)

    summary = table.groupby("cluster")[features].median().round(4)
    summary.insert(0, "n", table.groupby("cluster").size())
    (out / "cluster_summary.md").write_text(f"# Clusters ({method}, k-means)\n\n```\n{summary.to_string()}\n```\n")
    print(f"{method} + k-means: {table['cluster'].nunique()} clusters over {len(table)} objects.")
    print("Median features per cluster:\n" + summary.to_string())
    print(f"Saved {out / 'embedding.csv'}, {out / 'embedding.png'}, {out / 'cluster_summary.md'}")


if __name__ == "__main__":
    main()
