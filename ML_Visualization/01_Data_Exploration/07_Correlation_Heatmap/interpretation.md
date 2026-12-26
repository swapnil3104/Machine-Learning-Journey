# 🔍 Correlation Heatmap — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Check the color bar scale:** Confirm `vmin=-1, vmax=1, center=0` so colors aren't artificially exaggerated.
2. **Scan the target row/column first:** Identify the strongest positive and negative correlates with $y$.
3. **Scan off-diagonal predictor pairs:** Look for bright dark-red or dark-blue blocks ($|r| > 0.8$).
4. **Compare Pearson vs. Spearman:** Large differences indicate nonlinear monotonic curves or strong outliers pulling Pearson.

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Bright block of red/blue among features** | Collinear feature group | Keep representative feature, engineer ratio, or use Ridge/PCA |
| **Feature shows $|r| > 0.95$ with target** | Possible target leakage | Trace feature generation pipeline immediately |
| **Pearson $\ll$ Spearman** | Nonlinear monotonic relationship or outlier | Apply `log1p` or check scatter plot |
| **Entire row/column near white (0)** | No linear link (could still be nonlinear) | Check scatter / mutual information before dropping |

---

## 3. Good vs. Bad Visual Patterns

| Good Correlation Heatmap | Bad Correlation Heatmap |
| :--- | :--- |
| Diverging palette (`coolwarm`, `RdBu_r`) centered at `0` | Sequential palette (`viridis`) making `0` look extreme |
| Upper triangle masked (`np.triu`) | Duplicate mirrored numbers cluttering the plot |
| `vmin=-1, vmax=1` fixed scale | Auto-scaled range making `r = 0.25` look fiery red |

---

## 4. When to Use / When NOT to Use

**Use when:** Screening 5–30 numeric features for collinearity or target signal; comparing Pearson vs. Spearman matrices.

**Do NOT use when:** Features are nominal categories; you only have 2 variables (use [Scatter Plot](../05_Scatter_Plot/README.md)); verifying linearity/outliers alone.

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Forgetting to call `df.select_dtypes(include="number")` before `.corr()` in Pandas 2.0+.
- **Mistake 2:** Not checking `vmin=-1, vmax=1` — auto-scaling misleads readers.
- **Debug Tip:** Use `sns.clustermap(corr, cmap="coolwarm", center=0)` on 20+ features to automatically group correlated blocks together.

---

## 6. Interview Q&A

**Q1. Can a dataset have severe multicollinearity even if every off-diagonal cell in the correlation heatmap is moderate?**
> **Yes.** If $X_3 = X_1 + X_2$, exact multicollinearity exists even if pairwise correlations $r(X_1, X_3)$ and $r(X_2, X_3)$ are only around $0.7$. Use **VIF** to catch multi-feature linear dependencies.

---

## 7. Cross-References

- [Pair Plot](../06_Pair_Plot/README.md) • [Scatter Plot](../05_Scatter_Plot/README.md) • [Dendrogram](../../05_Clustering/05_Dendrogram/README.md)
