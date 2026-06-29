import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_customers(rows=180, seed=21):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "recency_days": rng.integers(1, 180, rows),
            "purchase_frequency": rng.poisson(8, rows).clip(1, 35),
            "monetary_value": rng.gamma(4, 120, rows).round(2),
        }
    )


def main():
    data = build_customers()
    scaled = StandardScaler().fit_transform(data)
    model = KMeans(n_clusters=4, random_state=42, n_init=20)
    data["segment"] = model.fit_predict(scaled)
    print(f"Silhouette score: {silhouette_score(scaled, data['segment']):.3f}")
    print(data.groupby("segment").mean().round(2))


if __name__ == "__main__":
    main()

