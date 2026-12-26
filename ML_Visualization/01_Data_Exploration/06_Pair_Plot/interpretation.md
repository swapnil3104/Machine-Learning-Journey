# 🔍 Pair Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Scan the diagonal first:** Which features are skewed, bimodal, or cleanly separated by color?
2. **Scan off-diagonal cells for tight bands:** Tight diagonal lines indicate strong multicollinearity.
3. **Scan off-diagonal cells for color islands:** Even if 1D diagonals overlap, separated 2D islands signal strong feature interactions.
4. **Look for lone dots far from clusters:** Multivariate outliers that may break linear models or k-NN.

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Tight diagonal stripe (off-diag)** | Near-collinear feature pair ($|r| > 0.9$) | Drop one feature or use Ridge/PCA |
| **Cleanly separated colored clouds** | Linearly separable classes | Logistic Regression / linear SVM excels |
| **Curved banana/crescent clouds** | Nonlinear boundary | Use RBF SVM, Random Forest, or GBDT |
| **Random circular clouds across all cells** | Features independent of each other & class | Check for higher-order features / domain signals |

---

## 3. Good vs. Bad Visual Patterns

| Good Pair Plot | Bad Pair Plot |
| :--- | :--- |
| 4–6 selected features, `corner=True` | 15+ unreadable postage-stamp panels |
| `alpha=0.5–0.7` and small `s` for clarity | Solid overlapping circles |
| Subsampled to $\le 2{,}000$ rows | Slow/frozen notebook plotting 50,000 rows |

---

## 4. When to Use / When NOT to Use

**Use when:** $p \le 6$ features (or top 5 selected features) and you want deep pairwise + marginal insight with class coloring.

**Do NOT use when:** $p > 10$ features (use [Correlation Heatmap](../07_Correlation_Heatmap/README.md) first); high-dimensional manifold viewing (use PCA/t-SNE/UMAP).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Leaving the integer ID column or target column in `df`, producing meaningless stripe panels. Drop IDs first!
- **Mistake 2:** Not using `hue` for classification tasks—you lose the single most informative dimension.
- **Debug Tip:** Use `g = sns.pairplot(...)` and save via `g.savefig(...)` after confirming `df.select_dtypes('number').columns` has $\le 6$ columns.

---

## 6. Interview Q&A

**Q1. Why can a pair plot find an outlier that individual histograms miss?**
> A **multivariate outlier** can have completely typical marginal values (e.g., `age=22`, `income=\$250k`—both plausible alone) yet be extraordinarily rare jointly. The off-diagonal scatter cell exposes the gap immediately.

---

## 7. Cross-References

- [Scatter Plot](../05_Scatter_Plot/README.md) • [Correlation Heatmap](../07_Correlation_Heatmap/README.md) • [PCA 2D Visualization](../../06_Dimensionality_Reduction/03_PCA_2D_Visualization/README.md)
