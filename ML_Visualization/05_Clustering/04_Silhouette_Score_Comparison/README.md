# 📊 Silhouette Score Comparison

![Silhouette Score Comparison](../../assets/37_silhouette_score_comparison.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How Silhouette Score Comparison Fits into Clustering Workflows](#-how-silhouette-score-comparison-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: Comparing Clustering Algorithms](#-practical-ml-example-comparing-clustering-algorithms)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

A **Silhouette Score Comparison** chart plots the **mean silhouette score** $\bar{s} \in [-1, 1]$ across multiple candidate cluster counts $k$ (line plot) or across competing clustering algorithms (bar chart / grouped plot). Unlike the Elbow Method—which relies on finding a subjective bend—the Silhouette Score Comparison produces a **clear global peak** to maximize.

Read [theory.md](theory.md) for mathematical context and comparison against Calinski-Harabasz and Davies-Bouldin, and [interpretation.md](interpretation.md) for model-selection pitfalls.

---

## 🔄 How Silhouette Score Comparison Fits into Clustering Workflows

```mermaid
flowchart LR
    A["Scaled Feature Matrix X"] --> B["Candidate Sweep<br/>(k = 2..10 or Multiple Algorithms)"]
    B --> C["Fit Each Model"]
    C --> D["Compute Mean Silhouette s̄<br/>(Exclude Noise Label -1)"]
    D --> E["Plot Line / Bar Comparison<br/>& Highlight Peak"]
    E --> F["Deep-Dive Top 2 Candidates<br/>with Full Silhouette Plot"]
```

---

## 🧮 Key Concepts & Mathematical Formulation

The global mean silhouette score for a partition $\{C_1, \dots, C_k\}$ is:

$$
\bar{s}(k) = \frac{1}{n} \sum_{i=1}^{n} \frac{b(i) - a(i)}{\max\big(a(i),\, b(i)\big)}
$$

Optimal model selection picks the configuration maximizing $\bar{s}$:

$$
k^* = \underset{k \in \{2, \dots, K_{\max}\}}{\arg\max}\; \bar{s}(k)
$$

For stronger validation, pair $\bar{s}$ with **Calinski-Harabasz** (higher is better) and **Davies-Bouldin** (lower is better):

$$
\text{CH}(k) = \frac{\text{BCSS} / (k - 1)}{\text{WCSS} / (n - k)}, \qquad \text{DB}(k) = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(\mu_i, \mu_j)} \right)
$$

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | Line plot ($\bar{s}$ vs. $k$) or horizontal/vertical bar chart (algorithms) |
| **X-axis** | Cluster count $k \ge 2$ or algorithm name |
| **Y-axis** | Mean silhouette score $\bar{s} \in [-1, 1]$ |
| **Core API** | `sklearn.metrics.silhouette_score` |
| **Selection Rule** | **Maximize** $\bar{s}$ (check top-2 peaks for interpretability) |
| **Interpretation Band** | $>0.70$ strong · $0.51\text{–}0.70$ reasonable · $0.26\text{–}0.50$ weak |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Synthetic dataset with 4 true clusters
X_raw, _ = make_blobs(n_samples=500, centers=4, cluster_std=0.95, random_state=42)
X = StandardScaler().fit_transform(X_raw)

# 2. Evaluate mean silhouette score for k = 2..10
k_values = np.arange(2, 11)
scores = []
for k in k_values:
    labels = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit_predict(X)
    scores.append(silhouette_score(X, labels))
scores = np.array(scores)
best_idx = int(np.argmax(scores))
best_k, best_score = int(k_values[best_idx]), scores[best_idx]

# 3. Plot comparison curve
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(k_values, scores, marker="s", linewidth=2.4, markersize=8, color="#2ca02c", label="Mean Silhouette Score")
ax.axvline(best_k, color="#d62728", linestyle="--", linewidth=1.8, label=f"Best k={best_k} (s̄={best_score:.3f})")
ax.scatter([best_k], [best_score], color="#d62728", s=150, zorder=5)
ax.axhspan(0.5, 1.0, color="#2ca02c", alpha=0.06, label="Reasonable / Strong (>0.5)")
ax.set_xticks(k_values)
ax.set_ylim([0, 1.0])
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Mean Silhouette Score (s̄)")
ax.set_title("Silhouette Score Comparison Across k", fontsize=14, fontweight="bold")
ax.legend(loc="lower left")
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: Comparing Clustering Algorithms

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

X = StandardScaler().fit_transform(load_wine().data)

models = {
    "K-Means (k=3)": KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X),
    "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X),
    "Agglomerative (Avg)": AgglomerativeClustering(n_clusters=3, linkage="average").fit_predict(X),
    "GMM (k=3)": GaussianMixture(n_components=3, random_state=42).fit_predict(X),
    "Spectral (k=3)": SpectralClustering(n_clusters=3, random_state=42, assign_labels="kmeans").fit_predict(X),
}

results = pd.DataFrame({
    "Algorithm": list(models.keys()),
    "Silhouette": [silhouette_score(X, lbls) for lbls in models.values()],
}).sort_values("Silhouette", ascending=True)

print(results.to_string(index=False))

plt.figure(figsize=(8, 4.5))
plt.barh(results["Algorithm"], results["Silhouette"], color="#1f77b4", edgecolor="white")
plt.xlabel("Mean Silhouette Score (s̄)")
plt.title("Algorithm Comparison on Wine Dataset (k=3)")
plt.xlim(0, 0.5)
plt.grid(axis="x", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **Hyperparameter Sweeps**: Selecting $k$ objectively when the Elbow curve is smooth or noisy.
- **Model Benchmarking**: Comparing K-Means, Ward Hierarchical, GMM, and Spectral clustering side by side.
- **Feature Set Selection**: Measuring whether adding or removing a feature improves cluster separability.
- **Distance Metric Selection**: Comparing `euclidean` vs. `cosine` vs. `manhattan` geometry for text or embedding clustering.

---

## 🎤 Interview Q&A

**Q1: Why does Silhouette Score Comparison start at $k = 2$ instead of $k = 1$?**  
A: Computing $b(i)$ requires at least one *other* cluster to measure nearest-neighbor separation. For $k = 1$, separation is undefined.

**Q2: When can maximizing $\bar{s}$ lead to a misleading choice of $k$?**  
A: When a dataset has two very distant macro-clusters, each containing meaningful sub-clusters. Mean silhouette often peaks at $k = 2$ even when $k = 4$ or $k = 6$ is far more useful operationally.

**Q3: How do you benchmark DBSCAN against K-Means using silhouette?**  
A: Filter out DBSCAN noise points (`mask = labels != -1`), verify at least 2 clusters remain, and *report the % of noise points discarded* alongside $\bar{s}$—otherwise a method that drops half the data can artificially inflate its score.

---

## ⚡ Quick Revision

- Score range: $[-1, 1]$; **higher is better**.
- Starts at $k = 2$; never defined for $k = 1$.
- Great for comparing both **$k$ values** and **competing algorithms**.
- Always inspect the top-2 peaks with a full [Silhouette Plot](../03_Silhouette_Plot/README.md) before locking a model.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [Silhouette Plot](../03_Silhouette_Plot/README.md) · [Elbow Method](../02_Elbow_Method/README.md) · [K-Means Cluster Plot](../01_KMeans_Cluster_Plot/README.md) · [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
- **Official Docs**: [`sklearn.metrics.silhouette_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) · [`sklearn.metrics.calinski_harabasz_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html) · [`sklearn.metrics.davies_bouldin_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html)
