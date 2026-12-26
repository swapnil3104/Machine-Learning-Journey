# 🧭 PCA Cluster Visualization

![PCA Cluster Visualization](../../assets/39_pca_cluster_visualization.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How PCA Cluster Visualization Fits into Clustering Workflows](#-how-pca-cluster-visualization-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: PCA Projection + Feature Loading Biplot](#-practical-ml-example-pca-projection--feature-loading-biplot)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

Most real-world clustering models operate on $p > 2$ features (often 10, 50, or 100+ dimensions) that cannot be plotted directly. **PCA Cluster Visualization** projects those high-dimensional observations and their cluster assignments onto the first two orthogonal **Principal Components (PC1 and PC2)**—the two linear directions capturing the greatest total variance. Always report the **explained variance ratio** on each axis so readers know how faithfully the 2D view represents the original space.

Read [theory.md](theory.md) for the eigen-decomposition math and [interpretation.md](interpretation.md) for reading overlap vs. projection artifacts.

---

## 🔄 How PCA Cluster Visualization Fits into Clustering Workflows

```mermaid
flowchart LR
    A["High-Dimensional Data X<br/>(n × p, p > 2)"] --> B["Standardize Features<br/>(StandardScaler)"]
    B --> C["Cluster in FULL Space<br/>(K-Means / Ward / GMM)"]
    B --> D["Fit PCA(n_components=2)<br/>for Projection Only"]
    C --> E["Cluster Labels + Centroids"]
    D --> F["2D Scores (PC1, PC2)<br/>+ Explained Variance %"]
    E --> G["Plot PC1 vs. PC2 Colored by Cluster<br/>+ Project Centroids via pca.transform()"]
    F --> G
```

---

## 🧮 Key Concepts & Mathematical Formulation

Given standardized data matrix $X \in \mathbb{R}^{n \times p}$, compute the sample covariance matrix:

$$
\Sigma = \frac{1}{n - 1} X^\top X
$$

Solve the eigenvalue problem $\Sigma v_j = \lambda_j v_j$, sort eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p$, and form the 2D projection matrix $W_2 = [v_1, v_2] \in \mathbb{R}^{p \times 2}$:

$$
Z = X W_2 = \big[\text{PC1},\; \text{PC2}\big]
$$

The **explained variance ratio** of component $j$ is:

$$
\text{EVR}_j = \frac{\lambda_j}{\sum_{m=1}^{p} \lambda_m}
$$

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | 2D scatter plot (optionally with projected centroids & loading arrows) |
| **X-axis** | PC1 (`% explained variance` in label) |
| **Y-axis** | PC2 (`% explained variance` in label) |
| **Core API** | `sklearn.decomposition.PCA(n_components=2)` |
| **Critical Rule** | Cluster in **full scaled space** first, then project for visualization |
| **Variance Check** | Cumulative EVR ($\text{PC1} + \text{PC2}$) should be annotated on the chart |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 1. Load & standardize 13-feature Wine dataset
wine = load_wine()
X = StandardScaler().fit_transform(wine.data)

# 2. Cluster in FULL 13D space (not 2D PCA space!)
km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
labels = km.fit_predict(X)

# 3. Project both data points and centroids onto PC1 & PC2
pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X)
centroids_2d = pca.transform(km.cluster_centers_)
evr = pca.explained_variance_ratio_ * 100

# 4. Plot PCA Cluster Visualization
fig, ax = plt.subplots(figsize=(9, 6))
scatter = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=48, alpha=0.85, edgecolor="white", linewidth=0.6)
ax.scatter(
    centroids_2d[:, 0], centroids_2d[:, 1],
    c="black", marker="X", s=260, edgecolor="white", linewidth=1.2, label="Projected Centroids"
)
ax.set_xlabel(f"PC1 ({evr[0]:.1f}% Explained Variance)")
ax.set_ylabel(f"PC2 ({evr[1]:.1f}% Explained Variance)")
ax.set_title(f"PCA Cluster Visualization — Wine Dataset (Total EVR: {evr.sum():.1f}%)", fontsize=13, fontweight="bold")
ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: PCA Projection + Feature Loading Biplot

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

pca = PCA(n_components=2)
Z = pca.fit_transform(X)
evr = pca.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="viridis", s=45, alpha=0.75, edgecolor="white", linewidth=0.4)

# Draw top feature loading vectors (biplot arrows)
loadings = pca.components_.T * 2.5
for i, fname in enumerate(iris.feature_names):
    ax.arrow(0, 0, loadings[i, 0], loadings[i, 1], color="crimson", alpha=0.85, head_width=0.08, length_includes_head=True)
    ax.text(loadings[i, 0] * 1.12, loadings[i, 1] * 1.12, fname.replace(" (cm)", ""), color="crimson", fontsize=9, fontweight="bold")

ax.set_xlabel(f"PC1 ({evr[0]:.1f}% Variance)")
ax.set_ylabel(f"PC2 ({evr[1]:.1f}% Variance)")
ax.set_title(f"Iris K-Means Clusters with PCA Loading Biplot ({evr.sum():.1f}% Variance)")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **High-Dimensional Customer Profiling**: Visualizing 15–30 behavioral metrics in an executive slide deck.
- **Genomics & Proteomics**: Inspecting sample groups across thousands of gene expression measurements.
- **NLP / Embeddings**: Quick linear sanity check on clustered TF-IDF or dense vector embeddings.
- **Anomaly Verification**: Seeing whether isolated records sit far off the main cloud along dominant variance axes.

---

## 🎤 Interview Q&A

**Q1: Should you run K-Means before or after PCA(2)?**  
A: For visualization, **cluster in the full scaled feature space first**, then project to PC1/PC2 solely to plot. Fitting K-Means on only 2 PCA components throws away all variance in PC3–PC$p$. (An exception is deliberate high-D denoising, e.g., keeping 90–95% cumulative variance before clustering.)

**Q2: If two clusters overlap in a PCA 2D plot, does that mean the clustering failed?**  
A: Not necessarily! If PC1 + PC2 explain only 40% of total variance, the remaining 60% may separate those clusters cleanly along PC3–PC$p$. Always verify in full space using [Silhouette Score](../03_Silhouette_Plot/README.md).

**Q3: How does PCA cluster visualization differ from t-SNE or UMAP?**  
A: PCA is a **linear, deterministic, global** projection whose axes are interpretable linear combinations of original features (and preserve large distances). t-SNE/UMAP are **non-linear, stochastic** manifold projections that excel at local neighborhoods but distort global cluster sizes and inter-cluster distances.

---

## ⚡ Quick Revision

- Cluster in **full scaled space** → project with `PCA(n_components=2)` to visualize.
- Project centroids with `pca.transform(kmeans.cluster_centers_)`.
- **Always** print PC1%, PC2%, and cumulative explained variance on axis labels.
- Remember: PCA preserves global variance linearly, so low EVR ($<50\%$) can make genuinely separate clusters look overlapped.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [K-Means Cluster Plot](../01_KMeans_Cluster_Plot/README.md) · [Silhouette Plot](../03_Silhouette_Plot/README.md) · [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [Dendrogram](../05_Dendrogram/README.md)
- **Official Docs**: [scikit-learn `PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [scikit-learn Decomposition Guide](https://scikit-learn.org/stable/modules/decomposition.html#pca)
