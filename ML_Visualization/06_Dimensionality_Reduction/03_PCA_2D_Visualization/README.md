# 🔵 PCA 2D Visualization

![PCA 2D Visualization](../../assets/42_pca_2d_visualization.png)

## 📑 Table of Contents
- [🎯 Overview](#-overview)
- [🗺️ Workflow Diagram](#-workflow-diagram)
- [📐 Mathematical Formulas](#-mathematical-formulas)
- [💻 Complete Python Implementation](#-complete-python-implementation)
- [🧪 Practical ML Example](#-practical-ml-example)
- [🌍 Real-World Use Cases](#-real-world-use-cases)
- [🎤 Interview Q&A](#-interview-qa)
- [⚡ Quick Revision](#-quick-revision)
- [🔗 Cross-References & Official Docs](#-cross-references--official-docs)

---

## 🎯 Overview
**PCA 2D Visualization** projects high-dimensional observations onto the two orthogonal directions of greatest variance (`PC1` and `PC2`). It is the fastest, most interpretable linear projection for inspecting clusters, class separability, outliers, and feature contributions (via **biplot loading vectors**).

| Property | Detail |
|---|---|
| **Chart Type** | 2D Scatter Plot (optionally with loading arrows / biplot) |
| **X-Axis** | First Principal Component (`PC1`, highest variance) |
| **Y-Axis** | Second Principal Component (`PC2`, second highest orthogonal variance) |
| **Color Encoding** | Optional class label, cluster ID, or continuous target |
| **Always Report** | `%` variance explained on **both** axes and their sum |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["High-Dim Data X\n(n x d)"] --> B["StandardScaler"]
    B --> C["PCA(n_components=2)"]
    C --> D["PC Scores\n(n x 2)"]
    C --> E["Loadings\n(pca.components_.T)"]
    D --> F["2D Scatter Plot\n(Colored by Class)"]
    E --> G["Optional Biplot\nFeature Arrows"]
    F --> H["Final Interpretable\nPCA 2D Plot"]
    G --> H
```

---

## 📐 Mathematical Formulas

Let $Z \in \mathbb{R}^{n \times d}$ be standardized data, and $W_2 = [v_1, v_2] \in \mathbb{R}^{d \times 2}$ contain the top two unit eigenvectors of the covariance matrix $\Sigma$:

$$T_2 = Z W_2 \in \mathbb{R}^{n \times 2}$$

Each point $i$ is plotted at coordinates $(t_{i,1}, t_{i,2}) = (z_i^\top v_1, z_i^\top v_2)$.

The **total variance preserved** in the 2D plane is:

$$\text{CEVR}(2) = \frac{\lambda_1 + \lambda_2}{\sum_{j=1}^d \lambda_j}$$

Standardized **variable loadings** (correlations between original features and PCs) are:

$$L_{kj} = v_{kj} \sqrt{\lambda_j}$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load & scale data
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target
target_names = wine.target_names

X_scaled = StandardScaler().fit_transform(X)

# 2. Fit 2D PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
evr = pca.explained_variance_ratio_

df_plot = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Class": [target_names[i] for i in y],
})

# 3. Scatter plot with explained variance labels
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9, 6))

sns.scatterplot(
    data=df_plot, x="PC1", y="PC2", hue="Class",
    palette="Set1", s=65, alpha=0.85, edgecolor="white", linewidth=0.5, ax=ax
)

ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)", fontsize=11)
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)", fontsize=11)
ax.set_title(
    f"PCA 2D Projection — Wine Dataset ({sum(evr)*100:.1f}% Total Variance)",
    fontsize=13, fontweight="bold"
)
ax.legend(title="Wine Cultivar")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Inspecting **top feature loadings** (biplot intuition) to explain *why* classes separate along `PC1` and `PC2`:

```python
loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2"],
    index=wine.feature_names,
)
print("Top 5 features driving PC1:")
print(loadings["PC1"].abs().sort_values(ascending=False).head(5))
print("\nTop 5 features driving PC2:")
print(loadings["PC2"].abs().sort_values(ascending=False).head(5))
```

In the Wine dataset, `flavanoids`, `total_phenols`, and `od280/od315_of_diluted_wines` strongly drive `PC1`, while `color_intensity` and `alcohol` dominate `PC2`.

---

## 🌍 Real-World Use Cases
1. **Quality Control & Batch Effect Detection**: Spotting drifted lab batches or corrupted sensors as isolated clusters in `PC1–PC2` space.
2. **Customer Segmentation Review**: Quickly verifying whether K-Means clusters occupy distinct regions in reduced space.
3. **Bioinformatics Sample QC**: Visualizing RNA-seq samples to confirm biological replicates cluster together.
4. **Feature Engineering Sanity Check**: Comparing PCA 2D separability before and after adding new engineered features.

---

## 🎤 Interview Q&A

**Q1. Why are `PC1` and `PC2` perpendicular in a PCA plot?**
Because PCA computes eigenvectors of a symmetric covariance matrix, which are mutually orthogonal ($\text{Corr}(\text{PC1}, \text{PC2}) = 0$).

**Q2. What does it mean if two classes completely overlap in a PCA 2D plot?**
Either they are genuinely hard to separate, the separating variance sits in higher components (`PC3+`), or the boundary is strongly nonlinear (try [t-SNE](../05_tSNE_Visualization/README.md) or [UMAP](../06_UMAP_Visualization/README.md)).

**Q3. Can the sign of `PC1` flip between software versions or runs?**
Yes! Eigenvectors are unique only up to a sign multiplier ($\pm v_j$). Flipping the sign mirrors the plot but leaves variance and distances identical.

---

## ⚡ Quick Revision
- Always label axes with `% variance explained`.
- Always check `PC1 + PC2` total variance—if it is `<40%`, interpret cautiously!
- Global Euclidean distances in PCA 2D are **meaningful** approximations of original distances.
- Pair with loading arrows (**biplot**) to explain *which* original features drive each axis.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [PCA Explained Variance](../01_PCA_Explained_Variance/README.md) · [PCA 3D Visualization](../04_PCA_3D_Visualization/README.md) · [t-SNE Visualization](../05_tSNE_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
