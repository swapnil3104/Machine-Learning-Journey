# 📘 Pair Plot — Theory & Mathematical Foundations

![Pair Plot](../../assets/06_pair_plot.png)

## 1. Definition & Introduction

A **Pair Plot** (Scatterplot Matrix, introduced by Hartigan 1975 and popularized in statistics by Tukey & Tukey) embeds all 1D marginal distributions and all 2D bivariate projections of a $p$-dimensional dataset into a single symmetric $p \times p$ grid.

---

## 2. Why Pair Plots Are Important

Real-world ML features rarely act in isolation. Two features can look completely overlapping in 1D histograms yet separate classes perfectly when viewed together (the classic XOR / diagonal boundary problem). A pair plot reveals **both marginal distributions and 2D interactions** simultaneously.

---

## 3. What Information It Represents

- **Diagonal panels:** Marginal densities $p(x_i \mid y)$ for every feature.
- **Off-diagonal panels:** Joint projections $p(x_i, x_j \mid y)$ exposing linear correlation, curvature, clusters, and multivariate outliers.

---

## 4. X-Axis, Y-Axis & Terminology

- Each **column $j$** shares the same X-axis variable $X_j$.
- Each **row $i$** shares the same Y-axis variable $X_i$.
- `hue`: Color-encoding variable (typically the classification target).
- `corner=True`: Displays only the lower triangle + diagonal.

---

## 5. Mathematical Explanation & Formulas

Given design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$:
- Cell $(i, i)$ estimates marginal density $f_{X_i}(x)$.
- Cell $(i, j)$ ($i \ne j$) plots the 2D projection $\{(x_{kj}, x_{ki})\}_{k=1}^{n}$.
- Total panels grow quadratically: $p^2$ (or $\frac{p(p+1)}{2}$ with `corner=True`).

---

## 6. Assumptions & Limitations

1. **Quadratic visual complexity $O(p^2)$:** Becomes illegible past ~7 features.
2. **Row rendering cost:** Plotting $n \times p^2$ markers slows down quickly for $n > 5{,}000$; subsample first.
3. **2D projection limit:** Cannot reveal 3-way or higher-order interactions directly.

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Decision |
| :--- | :--- | :--- |
| **Statistics** | Multivariate normality, pairwise linearity, identifying joint outliers | Check Mahalanobis distance / transformation needs |
| **Machine Learning** | Feature selection, class separability, collinearity check | Pick linear vs. nonlinear classifiers; prune redundant features |

---

## 8. Advantages & Limitations

**Advantages:** Holistic overview of low-dimensional datasets; reveals 2D separability & multivariate outliers instantly.

**Limitations:** Fails for high $p$ or un-sampled huge $n$; misses 3+ way interactions.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-06_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-3–7_Numeric_(%2B_Hue)
- [Seaborn `pairplot`](https://seaborn.pydata.org/generated/seaborn.pairplot.html)
- [Seaborn `PairGrid`](https://seaborn.pydata.org/generated/seaborn.PairGrid.html)
