# 🧊 PCA 3D Visualization

![PCA 3D Visualization](../../assets/43_pca_3d_visualization.png)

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
**PCA 3D Visualization** projects high-dimensional data onto the top three orthogonal principal components (`PC1`, `PC2`, `PC3`). When two classes overlap in a 2D PCA plot, adding the third axis frequently unlocks hidden linear separation — while retaining exact global distance geometry.

| Property | Detail |
|---|---|
| **Chart Type** | 3D Scatter Plot (`Axes3D` in Matplotlib or interactive Plotly) |
| **Axes** | `PC1`, `PC2`, and `PC3` (labeled with `%` variance explained) |
| **Static Limitation** | Depth ambiguity in flat images — pair with pairwise 2D projections or interactive rotation |
| **Best Use** | When `PC3` adds meaningful variance (typically $\ge 8\%–10\%$) |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["High-Dim Data X\n(n x d)"] --> B["StandardScaler"]
    B --> C["PCA(n_components=3)"]
    C --> D["3D Scores\n(PC1, PC2, PC3)"]
    D --> E{"Rendering Mode"}
    E -->|Static Report| F["Matplotlib 3D\n+ Pairwise 2D Views"]
    E -->|Interactive EDA| G["Plotly / Widget\nRotatable 3D"]
```

---

## 📐 Mathematical Formulas

Let $W_3 = [v_1, v_2, v_3] \in \mathbb{R}^{d \times 3}$ hold the first three unit eigenvectors of $\Sigma$:

$$T_3 = Z W_3 \in \mathbb{R}^{n \times 3}$$

Total variance retained in 3D:

$$\text{CEVR}(3) = \frac{\lambda_1 + \lambda_2 + \lambda_3}{\sum_{j=1}^{d} \lambda_j}$$

Marginal gain from moving from 2D to 3D:

$$\Delta\text{EVR}_{2\to 3} = \text{EVR}_3 = \frac{\lambda_3}{\sum_{j=1}^{d} \lambda_j}$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load & standardize Wine dataset
wine = load_wine()
X_scaled = StandardScaler().fit_transform(wine.data)
y = wine.target

# 2. Fit 3D PCA
pca = PCA(n_components=3)
X_pca3 = pca.fit_transform(X_scaled)
evr = pca.explained_variance_ratio_
print(f"PC1: {evr[0]:.2%}, PC2: {evr[1]:.2%}, PC3: {evr[2]:.2%} -> Total: {evr.sum():.2%}")

# 3. 3D Scatter Plot
fig = plt.figure(figsize=(9.5, 7))
ax = fig.add_subplot(111, projection="3d")

colors = ["#E41A1C", "#377EB8", "#4DAF4A"]
for cls_idx, (name, color) in enumerate(zip(wine.target_names, colors)):
    mask = y == cls_idx
    ax.scatter(
        X_pca3[mask, 0], X_pca3[mask, 1], X_pca3[mask, 2],
        c=color, label=name, s=45, alpha=0.82, edgecolor="white", linewidth=0.4
    )

ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", labelpad=8)
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", labelpad=8)
ax.set_zlabel(f"PC3 ({evr[2]*100:.1f}%)", labelpad=8)
ax.set_title(
    f"PCA 3D Projection — Wine Dataset ({evr.sum()*100:.1f}% Total Variance)",
    fontsize=13, fontweight="bold", pad=15
)
ax.view_init(elev=22, azim=42)
ax.legend(title="Wine Cultivar", loc="upper left")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Quantifying whether adding `PC3` actually separates classes better using a simple 3D vs. 2D linear classifier:

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

X, y = load_wine(return_X_y=True)
for k in [2, 3, 4]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=k)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    acc = cross_val_score(pipe, X, y, cv=5).mean()
    print(f"PCA {k}D -> 5-fold CV Accuracy: {acc:.4f}")
```

If `PC3` captures a meaningful fraction of variance (e.g., `11.1%` on Wine), comparing 2D vs. 3D CV accuracy confirms whether the third axis carries discriminative signal or just extra within-class spread.

---

## 🌍 Real-World Use Cases
1. **3D Molecular & Chemical Space**: Visualizing drug candidates and descriptors across three orthogonal latent axes.
2. **Computer Vision & Point Clouds**: Inspecting RGB color clustering or 3D object pose variations.
3. **Interactive Dashboards**: Exploring customer or patient cohorts with rotatable 3D plots (e.g., Plotly).
4. **Resolving 2D Collisions**: Unstacking classes that sit directly behind one another along the `PC3` viewing axis.

---

## 🎤 Interview Q&A

**Q1. When is a static 3D PCA plot worse than three pairwise 2D plots (`PC1-PC2`, `PC1-PC3`, `PC2-PC3`)?**
In static PDFs or slides, 3D perspective distortion makes overlapping points hard to judge accurately. Pairwise 2D plots eliminate depth ambiguity completely.

**Q2. How do you decide whether `PC3` is worth plotting?**
Check `explained_variance_ratio_[2]` and the [Scree Plot](../02_Scree_Plot/README.md). If `PC3` explains only 1–2% of variance, a 3D plot adds visual clutter without real signal.

---

## ⚡ Quick Revision
- Always verify `PC3` variance share before opting for 3D.
- Interactive rotation solves perspective distortion; static images require careful camera angles (`elev`, `azim`).
- Pair with pairwise 2D plots for publication-ready accuracy.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [PCA 2D Visualization](../03_PCA_2D_Visualization/README.md) · [Scree Plot](../02_Scree_Plot/README.md) · [t-SNE Visualization](../05_tSNE_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [Matplotlib mplot3d](https://matplotlib.org/stable/tutorials/toolkits/mplot3d.html) · [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
