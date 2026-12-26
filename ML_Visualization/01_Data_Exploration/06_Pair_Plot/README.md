# 🔷 Pair Plot — Multivariate Scatter Matrix

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-06_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-3–7_Numeric_(%2B_Hue)-F7931E?style=for-the-badge)

**Inspect every pairwise scatter plot and every univariate distribution in one compact $p \times p$ grid—ideal for rapid class-separability and multicollinearity screening.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ How to Scale Pair Plots Safely](#2-️-how-to-scale-pair-plots-safely)
- [3. 📐 Matrix Structure & Complexity](#3--matrix-structure--complexity)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Pair Plot** (Scatterplot Matrix, or SPLOM) arranges $p$ numeric variables into a $p \times p$ grid:
- **Diagonal cells ($i = j$):** Univariate distribution of feature $X_i$ (Histogram or KDE).
- **Off-diagonal cells ($i \ne j$):** Pairwise [Scatter Plot](../05_Scatter_Plot/README.md) of $(X_j, X_i)$, colored by target class (`hue`).

Because the upper and lower triangles mirror each other, setting `corner=True` removes redundant panels and doubles readability.

![Pair Plot](../../assets/06_pair_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Matrix layout, quadratic $O(p^2)$ visual complexity, diagonal options.
> - [`interpretation.md`](./interpretation.md) — Scanning for linear separability, collinearity, and feature selection.
> - [`pair_plot.ipynb`](./pair_plot.ipynb) — Runnable notebook with Iris & Wine top-feature pair plots.

---

## 2. 🗺️ How to Scale Pair Plots Safely

```mermaid
flowchart LR
    A["Dataset with p Numeric Features"] --> B{"How Many Features (p)?"}
    B -->|"p <= 6"| C["Full Pair Plot\n(corner=True, hue=target)"]
    B -->|"p = 7 – 50"| D["Screen First with Corr Heatmap\nSelect Top 4–6 Features"]
    D --> C
    B -->|"p > 50"| E["Use PCA / UMAP / Feature Importance\n+ Pair Plot Top Drivers Only"]
```

---

## 3. 📐 Matrix Structure & Complexity

For $p$ numeric features, a full pair plot creates:

$$\text{Total Panels} = p^2, \qquad \text{Unique Off-Diagonal Pairs} = \binom{p}{2} = \frac{p(p-1)}{2}$$

| Features ($p$) | Full Panels ($p^2$) | Unique Pairs $\binom{p}{2}$ | Readability |
| :-: | :-: | :-: | :--- |
| 4 | 16 | 6 | Excellent |
| 6 | 36 | 15 | Good (use `corner=True`) |
| 10 | 100 | 45 | Crowded — filter first |
| 20 | 400 | 190 | Unreadable — use [Correlation Heatmap](../07_Correlation_Heatmap/README.md) |

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 3–7 numeric features + optional categorical `hue` |
| **Diagonal** | Univariate `diag_kind="kde"` or `"hist"` |
| **Off-Diagonal** | Pairwise scatter (or `"reg"`, `"hist"`, `"kde"`) |
| **Best Companions** | [Scatter Plot](../05_Scatter_Plot/README.md), [Correlation Heatmap](../07_Correlation_Heatmap/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set_theme(style="ticks")
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

# Clean lower-triangle pair plot colored by class
g = sns.pairplot(
    df.drop(columns=["target"]),
    hue="species",
    diag_kind="kde",
    corner=True,
    palette="Set2",
    plot_kws={"alpha": 0.75, "s": 38, "edgecolor": "white", "linewidth": 0.4},
)
g.fig.suptitle("Iris Pair Plot (Lower Triangle, Colored by Species)", y=1.02)
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Rapid Classification Feasibility Check:** Instantly see whether classes are linearly separable in 2D projections (e.g., *Iris-setosa* separates perfectly on petal features).
- **Early Multicollinearity Detection:** Tight diagonal stripes in off-diagonal scatter panels flag near-duplicate features before training linear models.
- **Data Quality & Outlier Triage:** Spot multivariate outliers that look normal on each 1D histogram but sit far off the joint cloud.

---

## 7. 💡 Interview Questions & Answers

**Q1. Why should you avoid running `sns.pairplot(df)` blindly on a 50-feature dataset?**
> It renders $50 \times 50 = 2{,}500$ tiny unreadable subplots and can freeze/crash Jupyter memory. First rank features with a [Correlation Heatmap](../07_Correlation_Heatmap/README.md) or tree importance, then pair-plot only the top 4–6 features (and subsample rows if $n > 2{,}000$).

**Q2. What is the advantage of `corner=True`?**
> It hides the redundant upper triangle above the diagonal, cutting rendering time nearly in half and giving the remaining unique panels more breathing room.

---

## 8. ⚡ Quick Revision

- **Unique Pairs:** $\frac{p(p-1)}{2}$ — grows quadratically!
- **Sweet Spot:** $p \in [3, 6]$ features, $n \le 2{,}000$ sampled rows.
- **Diagonal = Univariate shape; Off-diagonal = Pairwise correlation & separability.**
- **Multivariate Outlier:** Normal in 1D marginals, isolated in 2D joint cells.

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Scatter Plot](../05_Scatter_Plot/README.md) • [Correlation Heatmap](../07_Correlation_Heatmap/README.md) • [KDE Plot](../02_KDE_Plot/README.md)
- **Official Docs:** [Seaborn `pairplot`](https://seaborn.pydata.org/generated/seaborn.pairplot.html) • [Seaborn `PairGrid`](https://seaborn.pydata.org/generated/seaborn.PairGrid.html)
