# 📉 Elbow Method

![Elbow Method](../../assets/35_elbow_method.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How the Elbow Method Fits into Clustering Workflows](#-how-the-elbow-method-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: Selecting $k$ for Wholesale Customers](#-practical-ml-example-selecting-k-for-wholesale-customers)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

The **Elbow Method** is a heuristic line plot that tracks **Within-Cluster Sum of Squares (WCSS / inertia)** across a range of candidate cluster counts $k = 1, 2, \dots, K_{\max}$. As $k$ grows, inertia always decreases monotonically; the optimal $k$ sits at the **"elbow" (knee)**—the bend where adding more clusters stops producing substantial reductions in inertia.

Read [theory.md](theory.md) for the mathematical basis and [interpretation.md](interpretation.md) for reading ambiguous curves.

---

## 🔄 How the Elbow Method Fits into Clustering Workflows

```mermaid
flowchart LR
    A["Scaled Feature Matrix X"] --> B["Loop k = 1 .. K_max"]
    B --> C["Fit KMeans(n_clusters=k, n_init=10)"]
    C --> D["Record kmeans.inertia_ (WCSS)"]
    D --> E["Plot WCSS vs. k"]
    E --> F["Identify Inflection / Elbow Point"]
    F --> G["Cross-Check with Silhouette<br/>Score Comparison"]
```

---

## 🧮 Key Concepts & Mathematical Formulation

For each candidate $k$, compute the minimized inertia:

$$
\text{WCSS}(k) = \sum_{j=1}^{k} \sum_{x_i \in C_j} \left\| x_i - \mu_j \right\|_2^2
$$

To automate elbow detection, one common geometric criterion measures the **perpendicular distance** from each point $(k, \text{WCSS}(k))$ to the straight secant line connecting $(1, \text{WCSS}(1))$ and $(K_{\max}, \text{WCSS}(K_{\max}))$:

$$
d_{\perp}(k) = \frac{\left| (y_K - y_1)k - (K - 1)\text{WCSS}(k) + K y_1 - y_K \right|}{\sqrt{(y_K - y_1)^2 + (K - 1)^2}}
$$

where $y_1 = \text{WCSS}(1)$ and $y_K = \text{WCSS}(K_{\max})$.

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | Line plot with point markers and annotated elbow vertical line |
| **X-axis** | Number of clusters $k$ ($1, 2, \dots, K_{\max}$) |
| **Y-axis** | WCSS / Inertia (or % variance explained) |
| **Core API** | `KMeans(...).inertia_` |
| **Optimal Indicator** | Sharp bend transitioning from steep drop to flat plateau |
| **Caveat** | Subjective on smooth curves; always pair with Silhouette Score |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Generate synthetic data with 4 true clusters
X_raw, _ = make_blobs(n_samples=500, centers=4, cluster_std=0.9, random_state=42)
X = StandardScaler().fit_transform(X_raw)

# 2. Compute inertia for k = 1..10
k_values = np.arange(1, 11)
inertias = []
for k in k_values:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X)
    inertias.append(km.inertia_)
inertias = np.array(inertias)

# 3. Automatic knee detection via maximum distance to secant line
p1 = np.array([k_values[0], inertias[0]])
p2 = np.array([k_values[-1], inertias[-1]])
line_vec = p2 - p1
line_norm = line_vec / np.linalg.norm(line_vec)
distances = [np.abs(np.cross(line_norm, np.array([k, y]) - p1)) for k, y in zip(k_values, inertias)]
best_k = int(k_values[np.argmax(distances)])

# 4. Plot Elbow Curve
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(k_values, inertias, marker="o", linewidth=2.4, markersize=8, color="#1f77b4", label="WCSS (Inertia)")
ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linestyle=":", color="gray", alpha=0.8, label="Secant Baseline")
ax.axvline(best_k, color="#d62728", linestyle="--", linewidth=1.8, label=f"Detected Elbow (k={best_k})")
ax.scatter([best_k], [inertias[best_k - 1]], color="#d62728", s=140, zorder=5)
ax.set_xticks(k_values)
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
ax.set_title("Elbow Method for Optimal k Selection", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: Selecting $k$ for Wholesale Customers

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

rng = np.random.default_rng(12)
df = pd.DataFrame({
    "Fresh_Spend": np.concatenate([rng.normal(2000, 400, 80), rng.normal(8500, 900, 70), rng.normal(4500, 600, 90)]),
    "Milk_Spend": np.concatenate([rng.normal(6000, 700, 80), rng.normal(1800, 400, 70), rng.normal(3200, 500, 90)]),
    "Grocery_Spend": np.concatenate([rng.normal(9000, 900, 80), rng.normal(2200, 450, 70), rng.normal(4000, 600, 90)]),
})

X = StandardScaler().fit_transform(df)
ks = range(1, 9)
wcss = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
pct_drop = [np.nan] + [100 * (wcss[i - 1] - wcss[i]) / wcss[i - 1] for i in range(1, len(wcss))]

summary = pd.DataFrame({"k": list(ks), "WCSS": np.round(wcss, 2), "Pct_Drop_%": np.round(pct_drop, 1)})
print(summary.to_string(index=False))

plt.figure(figsize=(7.5, 4.5))
plt.plot(list(ks), wcss, "o-", color="#2ca02c", linewidth=2.2)
plt.axvline(3, color="crimson", linestyle="--", label="Elbow at k=3")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.title("Wholesale Customer Segmentation — Elbow Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **Retail & SaaS Segmentation**: Quickly narrowing candidate customer tiers from $k \in [2, 12]$ down to 2–3 finalists.
- **Image Palette Reduction**: Choosing the smallest color codebook size $k$ with acceptable reconstruction error.
- **Sensor / IoT Regime Discovery**: Determining how many operating states a machine typically visits.
- **Embedding Quantization**: Selecting cluster counts for coarse IVF (Inverted File) vector search indices.

---

## 🎤 Interview Q&A

**Q1: Why does WCSS always decrease as $k$ increases?**  
A: Every additional centroid gives points an extra (or closer) prototype to join. In the extreme case $k = n$, every point is its own centroid and $\text{WCSS} = 0$. Therefore, minimizing raw inertia alone is meaningless—you look for diminishing returns.

**Q2: What should you do when the Elbow curve is smooth with no obvious bend?**  
A: Pair it with quantitative criteria that penalize excess clusters or measure separation directly: **Silhouette Score**, **Calinski-Harabasz Index**, **Davies-Bouldin Index**, or the **Gap Statistic**.

**Q3: Is the Elbow Method sensitive to feature scaling?**  
A: Yes. Inertia is a sum of squared Euclidean distances, so unscaled high-variance features dominate the curve shape and can hide meaningful elbows in smaller-scale features.

---

## ⚡ Quick Revision

- Elbow plot = $\text{WCSS}(k)$ vs. $k$.
- Always monotone decreasing; $\text{WCSS}(n) = 0$.
- Look for the inflection where marginal reduction flattens sharply.
- Combine with **Silhouette Score Comparison** and domain interpretability before finalizing $k$.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [K-Means Cluster Plot](../01_KMeans_Cluster_Plot/README.md) · [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [Silhouette Plot](../03_Silhouette_Plot/README.md) · [Dendrogram](../05_Dendrogram/README.md)
- **Official Docs**: [scikit-learn `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) · [scikit-learn Clustering Evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)
