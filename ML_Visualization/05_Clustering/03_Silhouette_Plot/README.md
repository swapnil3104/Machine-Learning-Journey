# 🪄 Silhouette Plot

![Silhouette Plot](../../assets/36_silhouette_plot.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How the Silhouette Plot Fits into Clustering Workflows](#-how-the-silhouette-plot-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: Diagnosing Cluster Quality on Iris](#-practical-ml-example-diagnosing-cluster-quality-on-iris)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

A **Silhouette Plot** displays the sorted **silhouette coefficient** $s(i) \in [-1, 1]$ for every individual observation, stacked vertically as horizontal "knife-blade" bands grouped by cluster. A vertical dashed line marks the global mean silhouette score $\bar{s}$. Unlike a single summary number, a Silhouette Plot reveals **cluster balance (thickness)**, **internal cohesion**, **overlap**, and **misassigned points** ($s(i) < 0$).

Read [theory.md](theory.md) for the exact formulation and [interpretation.md](interpretation.md) for visual fault diagnosis.

---

## 🔄 How the Silhouette Plot Fits into Clustering Workflows

```mermaid
flowchart LR
    A["Cluster Assignments<br/>(Any Algorithm)"] --> B["Compute Pairwise Distances"]
    B --> C["Calculate a(i) Cohesion<br/>& b(i) Nearest Separation"]
    C --> D["Compute s(i) for<br/>Every Sample i"]
    D --> E["Sort s(i) Inside Each Cluster"]
    E --> F["Plot Stacked Horizontal Bands<br/>+ Mean s̄ Line"]
    F --> G{"All Bands ≥ s̄ &<br/>Few Negatives?"}
    G -->|Yes| H["Keep k / Model"]
    G -->|No| I["Adjust k, Features, or Algorithm"]
```

---

## 🧮 Key Concepts & Mathematical Formulation

For each sample $i$ in cluster $C_I$:

- **Cohesion $a(i)$** — mean distance from sample $i$ to all other points in the *same* cluster:
$$
a(i) = \frac{1}{|C_I| - 1} \sum_{\substack{j \in C_I \\ j \neq i}} d(i, j)
$$

- **Separation $b(i)$** — smallest mean distance from sample $i$ to all points in any *other* cluster:
$$
b(i) = \min_{J \neq I} \frac{1}{|C_J|} \sum_{j \in C_J} d(i, j)
$$

- **Silhouette Coefficient $s(i)$**:
$$
s(i) = \frac{b(i) - a(i)}{\max\big(a(i),\, b(i)\big)} \in [-1, 1]
$$

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | Stacked horizontal area/bar plot ("knife silhouettes") grouped by cluster |
| **X-axis** | Silhouette coefficient $s(i)$ from $-1$ (or min) to $+1$ |
| **Y-axis** | Sample index grouped by cluster ID (band thickness = cluster size) |
| **Core API** | `sklearn.metrics.silhouette_samples`, `sklearn.metrics.silhouette_score` |
| **Global Reference** | Vertical dashed line at mean silhouette score $\bar{s}$ |
| **Complexity** | $O(n^2)$ pairwise distances (use `sample_size` for large $n$) |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

# 1. Generate and scale data
X_raw, _ = make_blobs(n_samples=450, centers=4, cluster_std=0.95, random_state=42)
X = StandardScaler().fit_transform(X_raw)

# 2. Fit K-Means and compute silhouette coefficients
k = 4
labels = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit_predict(X)
avg_score = silhouette_score(X, labels)
sample_scores = silhouette_samples(X, labels)

# 3. Render Silhouette Plot
fig, ax = plt.subplots(figsize=(9, 6))
y_lower = 10
for cid in range(k):
    vals = np.sort(sample_scores[labels == cid])
    size_c = vals.shape[0]
    y_upper = y_lower + size_c
    color = cm.tab10(cid / 10)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=color, edgecolor=color, alpha=0.8)
    ax.text(-0.07, y_lower + 0.5 * size_c, f"C{cid}\n(n={size_c})", va="center", ha="right", fontsize=9, fontweight="bold")
    y_lower = y_upper + 12

ax.axvline(avg_score, color="#d62728", linestyle="--", linewidth=2, label=f"Mean Silhouette = {avg_score:.3f}")
ax.axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
ax.set_xlim([-0.2, 1.0])
ax.set_ylim([0, y_lower])
ax.set_yticks([])
ax.set_xlabel("Silhouette Coefficient s(i)")
ax.set_ylabel("Cluster Label (Band Thickness = Cluster Size)")
ax.set_title(f"Silhouette Plot for K-Means (k={k})", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(axis="x", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: Diagnosing Cluster Quality on Iris

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)

for k in [2, 3, 4]:
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    sil = silhouette_samples(X, labels)
    avg = silhouette_score(X, labels)
    neg_pct = 100 * np.mean(sil < 0)
    print(f"k={k} | Mean s={avg:.3f} | Min s={sil.min():.3f} | Negative samples: {neg_pct:.1f}%")
```

---

## 🌍 Real-World Use Cases

- **Customer Segment Auditing**: Ensuring every marketing segment is genuinely distinct before launching separate campaigns.
- **High-Dimensional Validation**: Assessing cluster quality directly in $p$-dimensional space where 2D scatter plots cannot show all axes.
- **Outlier & Misassignment Detection**: Flagging records with $s(i) < 0$ for manual review or reassignment.
- **Comparing Cluster Balance**: Spotting degenerate "tiny" or "swollen" clusters missed by mean score alone.

---

## 🎤 Interview Q&A

**Q1: What does a negative silhouette score $s(i) < 0$ mean?**  
A: It means $a(i) > b(i)$—sample $i$ is closer on average to a *neighboring* cluster than to the cluster it was assigned to. It indicates boundary overlap or a misassigned observation.

**Q2: What is the silhouette score of a singleton cluster ($|C_I| = 1$)?**  
A: By convention (and in `scikit-learn`), a singleton cluster has $s(i) = 0$ because intra-cluster cohesion $a(i)$ is undefined with zero other members.

**Q3: Why look at the full Silhouette Plot instead of only the mean silhouette score?**  
A: Two models can share the same mean $\bar{s} = 0.52$ while one has three balanced, clean clusters and the other has one huge strong cluster masking two thin, heavily negative clusters.

---

## ⚡ Quick Revision

- $s(i) = (b(i) - a(i)) / \max(a(i), b(i)) \in [-1, 1]$.
- $+1$: well-matched & far from neighbors; $0$: on the border; $-1$: likely misassigned.
- Healthy plot = all bands cross **above** the mean dashed line, uniform thickness, minimal negative tails.
- Pair with [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) across $k$.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [Elbow Method](../02_Elbow_Method/README.md) · [K-Means Cluster Plot](../01_KMeans_Cluster_Plot/README.md) · [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
- **Official Docs**: [`sklearn.metrics.silhouette_samples`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_samples.html) · [scikit-learn Silhouette Analysis Example](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html)
