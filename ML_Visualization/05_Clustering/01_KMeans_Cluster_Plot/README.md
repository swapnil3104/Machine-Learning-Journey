# 🎯 K-Means Cluster Plot

![K-Means Cluster Plot](../../assets/34_kmeans_cluster_plot.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How K-Means Fits into Clustering Workflows](#-how-k-means-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: Customer Segmentation](#-practical-ml-example-customer-segmentation)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

A **K-Means Cluster Plot** is a 2D scatter visualization of observations grouped by the K-Means partitioning algorithm, overlaid with each cluster's **centroid** ($\mu_k$) and optionally its **Voronoi decision boundary**. Points belonging to the same cluster share a color/marker encoding, making it immediately obvious whether clusters are tight, well-separated, overlapping, or distorted by outliers.

Read [theory.md](theory.md) for mathematical assumptions and [interpretation.md](interpretation.md) for diagnostic patterns.

---

## 🔄 How K-Means Fits into Clustering Workflows

```mermaid
flowchart LR
    A["Scaled 2D Features<br/>(StandardScaler)"] --> B["Initialize k Centroids<br/>(k-means++)"]
    B --> C["Assign Step<br/>Nearest Centroid"]
    C --> D["Update Step<br/>Mean of Assigned Points"]
    D --> E{"Centroids<br/>Converged?"}
    E -->|No| C
    E -->|Yes| F["Plot Clusters + Centroids<br/>+ Voronoi Regions"]
    F --> G["Validate with Elbow &<br/>Silhouette Plots"]
```

---

## 🧮 Key Concepts & Mathematical Formulation

K-Means minimizes the **Within-Cluster Sum of Squares (WCSS)**, also called **inertia**:

$$
J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \left\| x_i - \mu_k \right\|_2^2
$$

where the centroid $\mu_k$ of cluster $C_k$ is the arithmetic mean of its assigned points:

$$
\mu_k = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i
$$

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | Color-coded 2D scatter plot with centroid markers and optional contour/Voronoi regions |
| **X / Y Axes** | Feature 1 (scaled) vs. Feature 2 (scaled) |
| **Core Algorithm** | `sklearn.cluster.KMeans(init="k-means++", n_init="auto")` |
| **Key Assumption** | Spherical, roughly equal-variance, convex clusters |
| **Scaling Required?** | **Yes** — Euclidean distance is sensitive to feature magnitude |
| **Complexity** | $O(n \cdot K \cdot d \cdot t)$ per run |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Generate synthetic 2D data with 4 clusters
X_raw, _ = make_blobs(
    n_samples=400, centers=4, cluster_std=0.85, random_state=42
)
X = StandardScaler().fit_transform(X_raw)

# 2. Fit K-Means with k-means++ initialization
kmeans = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_

# 3. Build a dense mesh for Voronoi decision boundaries
h = 0.02
x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# 4. Plot Voronoi regions, data points, and centroids
fig, ax = plt.subplots(figsize=(9, 6))
ax.contourf(xx, yy, Z, alpha=0.18, cmap="tab10")
scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=38, edgecolor="white", linewidth=0.5)
ax.scatter(
    centroids[:, 0], centroids[:, 1],
    c="black", marker="X", s=240, edgecolor="white", linewidth=1.2, label="Centroids"
)
ax.set_title(f"K-Means Cluster Plot (k=4, Inertia={kmeans.inertia_:.2f})", fontsize=14, fontweight="bold")
ax.set_xlabel("Feature 1 (Standardized)")
ax.set_ylabel("Feature 2 (Standardized)")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: Customer Segmentation

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

rng = np.random.default_rng(7)
customers = pd.DataFrame({
    "Annual_Income_k$": np.concatenate([
        rng.normal(25, 6, 60), rng.normal(60, 8, 80),
        rng.normal(95, 7, 60), rng.normal(92, 6, 50)
    ]),
    "Spending_Score": np.concatenate([
        rng.normal(75, 8, 60), rng.normal(50, 9, 80),
        rng.normal(82, 7, 60), rng.normal(18, 6, 50)
    ]),
})

scaler = StandardScaler()
X_scaled = scaler.fit_transform(customers)

km = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
customers["Cluster"] = km.fit_predict(X_scaled)
centers_orig = scaler.inverse_transform(km.cluster_centers_)

print("Cluster Profiles (Original Units):")
print(customers.groupby("Cluster").agg(["count", "mean", "std"]).round(2))

plt.figure(figsize=(8, 5.5))
for cid, grp in customers.groupby("Cluster"):
    plt.scatter(grp["Annual_Income_k$"], grp["Spending_Score"], label=f"Segment {cid}", s=40, alpha=0.8)
plt.scatter(centers_orig[:, 0], centers_orig[:, 1], c="black", marker="*", s=280, label="Centroid")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segments via K-Means (k=4)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **Marketing & CRM**: Grouping shoppers by RFM (Recency, Frequency, Monetary) metrics or income vs. spending score.
- **Image Compression / Color Quantization**: Replacing millions of RGB values with $k$ centroid colors.
- **Geospatial Operations**: Choosing $k$ warehouse, clinic, or delivery hub locations near demand points.
- **Document & Embedding Triage**: Fast coarse clustering of sentence embeddings into topic buckets.
- **Anomaly Pre-screening**: Flagging observations unusually far from their assigned centroid.

---

## 🎤 Interview Q&A

**Q1: Why is `k-means++` preferred over random centroid initialization?**  
A: Random initialization can place centroids too close together and trap K-Means in poor local minima. `k-means++` picks each subsequent centroid with probability proportional to its squared distance $D(x)^2$ from the nearest already-chosen centroid, dramatically speeding up convergence and improving final inertia.

**Q2: What does it mean geometrically when K-Means draws decision boundaries?**  
A: The boundaries form a **Voronoi diagram** consisting of linear bisectors equidistant between neighboring centroids. Consequently, K-Means can only represent convex, piecewise-linear partitions.

**Q3: Why must you scale features before plotting or fitting K-Means?**  
A: Because Euclidean distance weights squared differences equally across dimensions. If income ranges from $20{,}000$ to $120{,}000$ while age ranges from $20$ to $70$, income completely dominates centroid placement and cluster shape.

---

## ⚡ Quick Revision

- Objective: Minimize WCSS $J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$.
- Always scale features (`StandardScaler` / `RobustScaler`) before fitting.
- Always set `n_init` $\ge 10$ (or `"auto"` with `k-means++`) and inspect multiple random seeds.
- **Warning**: K-Means fails on concentric circles, crescents, varying densities, and extreme outliers.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [Elbow Method](../02_Elbow_Method/README.md) · [Silhouette Plot](../03_Silhouette_Plot/README.md) · [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
- **Official Docs**: [scikit-learn `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) · [scikit-learn Clustering User Guide](https://scikit-learn.org/stable/modules/clustering.html#k-means)
