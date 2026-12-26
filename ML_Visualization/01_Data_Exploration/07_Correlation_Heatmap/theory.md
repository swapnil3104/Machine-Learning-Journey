# 📘 Correlation Heatmap — Theory & Mathematical Foundations

![Correlation Heatmap](../../assets/07_correlation_heatmap.png)

## 1. Definition & Introduction

A **Correlation Heatmap** displays the pairwise correlation matrix $\mathbf{R} \in [-1, 1]^{p \times p}$ as a 2D matrix of color-encoded tiles, summarizing linear or monotonic dependencies across all numeric features simultaneously.

---

## 2. Why Correlation Heatmaps Are Important

Unlike [Pair Plots](../06_Pair_Plot/README.md) which become unreadable past ~6 features, a correlation heatmap remains compact and legible for 15–35 features, immediately highlighting collinear feature blocks and strong target correlates.

---

## 3. Mathematical Explanation & Formulas

Pearson correlation matrix entry $(i, j)$:

$$R_{ij} = \frac{\mathrm{Cov}(X_i, X_j)}{\sqrt{\mathrm{Var}(X_i)\,\mathrm{Var}(X_j)}}$$

**Properties of $\mathbf{R}$:**
1. Symmetric: $R_{ij} = R_{ji}$.
2. Unit diagonal: $R_{ii} = 1$.
3. Bounded: $-1 \le R_{ij} \le 1$.
4. Positive semi-definite ($\mathbf{v}^T \mathbf{R} \mathbf{v} \ge 0$).

**Multicollinearity link (VIF):** Variance Inflation Factor measures how well feature $X_j$ is predicted by all other features:

$$\mathrm{VIF}_j = \frac{1}{1 - R_j^2}$$

A high pairwise $|r| > 0.85$ guarantees a large $\mathrm{VIF}_j$, though **3+ way multicollinearity** can produce high VIF even without any single large pairwise correlation!

---

## 4. Assumptions & Limitations

1. **Pearson misses nonlinear curves** ($y = x^2$ gives $r = 0$).
2. **Categorical features cannot be naively included** (arbitrary label-encoding integers distort correlation; use Cramér's $V$ or point-biserial for binary).
3. **Only detects pairwise dependencies**, missing 3-way collinearity.
4. **Correlation $\ne$ causation.**

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Significance of pairwise associations, collinearity inflating standard errors | Compute $p$-values & VIF; simplify regression |
| **Machine Learning** | Redundant feature pruning, target leakage checks, regularization choice | Drop duplicates, apply Ridge/ElasticNet, PCA, or verify tree splits |

---

## 6. Advantages & Limitations

**Advantages:** Scales to dozens of features; instant pattern recognition via color; works with Pearson/Spearman/Kendall.

**Limitations:** Hides nonlinear patterns, clusters, and outliers (Anscombe trap); misses categorical-categorical association unless using Cramér's $V$.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-07_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Many_Numeric-F7931E?style=for-the-badge)
- [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
- [Pandas `DataFrame.corr`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html)
