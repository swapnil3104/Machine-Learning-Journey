# 🌡️ Correlation Heatmap — Feature Relationships & Multicollinearity

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-07_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Many_Numeric-F7931E?style=for-the-badge)

**Color-encode pairwise correlation coefficients across dozens of numeric features to spot multicollinearity, target signal, and redundant feature clusters in one glance.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Multicollinearity Screening Flow](#2-️-multicollinearity-screening-flow)
- [3. 📐 Pearson vs. Spearman vs. Kendall](#3--pearson-vs-spearman-vs-kendall)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Correlation Heatmap** visualizes the symmetric $p \times p$ correlation matrix as a colored grid where every cell $(i, j)$ encodes the direction and strength of association between feature $X_i$ and feature $X_j$ on a **diverging color scale** centered strictly at **0** (`vmin=-1, vmax=1, center=0`). Masking the upper triangle eliminates duplicate cells and improves readability.

![Correlation Heatmap](../../assets/07_correlation_heatmap.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Pearson, Spearman, Kendall formulas, VIF multicollinearity link, why correlation $\ne$ causation.
> - [`interpretation.md`](./interpretation.md) — Reading blocks, spotting target leakage, diverging palette rules.
> - [`correlation_heatmap.ipynb`](./correlation_heatmap.ipynb) — Runnable notebook comparing Pearson vs. Spearman on California Housing.

---

## 2. 🗺️ Multicollinearity Screening Flow

```mermaid
flowchart LR
    A["Correlation Matrix (p x p)"] --> B{"Inspect Off-Diagonal |r|"}
    B -->|"|r| >= 0.85 between features"| C["Multicollinearity Risk!\nDrop redundant / Merge / PCA / Ridge"]
    B -->|"High |r| with Target (> 0.95)"| D["Audit for Target Leakage!"]
    B -->|"Low |r| with Target (< 0.05)"| E["Verify Nonlinearity with\nScatter / Mutual Info before dropping"]
```

---

## 3. 📐 Pearson vs. Spearman vs. Kendall

| Metric | Formula | Captures | Outlier Sensitivity |
| :--- | :--- | :--- | :--- |
| **Pearson ($r$)** | $\dfrac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ | **Linear** association | High (sensitive to outliers) |
| **Spearman ($\rho$)** | $1 - \dfrac{6\sum d_i^2}{n(n^2-1)}$ (no ties) | **Monotonic** (linear or curved) | Low (rank-based) |
| **Kendall ($\tau$)** | $\dfrac{C - D}{\binom{n}{2}}$ | **Ordinal concordance** | Very low; best for small $n$ with ties |

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 3–30+ numeric features |
| **Diagonal** | Always `1.0` (self-correlation) |
| **Color Scale** | Diverging (`coolwarm`, `RdBu_r`, `vlag`) centered at `0` with `vmin=-1, vmax=1` |
| **Best Companions** | [Pair Plot](../06_Pair_Plot/README.md), [Scatter Plot](../05_Scatter_Plot/README.md), [Classification Report Heatmap](../../02_Classification/06_Classification_Report_Heatmap/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

sns.set_theme(style="white")
df = fetch_california_housing(as_frame=True).frame
corr = df.corr(method="pearson")

# Mask redundant upper triangle
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(9.5, 7.5))
sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.6,
    cbar_kws={"shrink": 0.8},
)
plt.title("California Housing — Pearson Correlation Heatmap", fontsize=13, pad=12)
plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Multicollinearity Pruning:** Dropping one of `AveRooms` and `AveBedrms` (highly correlated) stabilizes Linear Regression coefficients and reduces Variance Inflation Factor (VIF).
- **Target Leakage Auditing:** Any feature showing $r = 0.99$ with the target during EDA warrants immediate inspection for future information leakage.
- **Sensor / Financial Feature Clustering:** Reordering rows/columns with hierarchical clustering (`sns.clustermap`) exposes tightly co-moving blocks of stocks or IoT sensors.

---

## 7. 💡 Interview Questions & Answers

**Q1. If a feature has Pearson $r = 0.01$ with the target, should you immediately drop it?**
> **No.** Pearson only measures *linear* correlation. The feature could have a strong quadratic, periodic, or interaction relationship with the target. Always check a [Scatter Plot](../05_Scatter_Plot/README.md), Spearman $\rho$, or mutual information first.

**Q2. Why does multicollinearity hurt Linear Regression more than Random Forests?**
> In OLS, collinear columns make $\mathbf{X}^T\mathbf{X}$ nearly singular, inflating coefficient variance ($\mathrm{Var}(\hat{\beta}_j)$ explodes) and making weights unstable and uninterpretable. Trees still predict well, though feature importance gets split across redundant features.

---

## 8. ⚡ Quick Revision

- **Always set `vmin=-1, vmax=1, center=0`** with a diverging colormap so `0` is neutral.
- **Linear vs. Monotonic:** Pearson = linear; Spearman = monotonic & outlier-robust.
- **Upper triangle is redundant** → mask with `np.triu(...)`.
- **High $|r|$ between predictors** → multicollinearity; **$|r| \approx 0.99$ with target** → check leakage!

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Pair Plot](../06_Pair_Plot/README.md) • [Scatter Plot](../05_Scatter_Plot/README.md)
- **Other Heatmaps:** [Confusion Matrix](../../02_Classification/01_Confusion_Matrix/README.md) • [Classification Report Heatmap](../../02_Classification/06_Classification_Report_Heatmap/README.md)
- **Official Docs:** [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html) • [Pandas `DataFrame.corr`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html)
