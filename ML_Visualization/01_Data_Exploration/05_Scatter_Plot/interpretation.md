# 🔍 Scatter Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Check overall shape:** Straight band, curve, circle, vertical stripes, or shapeless cloud?
2. **Check direction & strength:** As $x$ increases, does $y$ rise, fall, or stay flat?
3. **Check vertical spread across $x$:** Constant width (homoscedastic) or fanning out (heteroscedastic)?
4. **Look for horizontal/vertical walls:** Capped targets or clipped features appear as razor-straight lines.
5. **Inspect isolated points:** Extreme $x$ points have high leverage on linear regression slopes.

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Tight upward/downward line** | Strong linear correlation | Linear/Ridge/Lasso works well |
| **Curved arc / U-shape** | Nonlinear relationship | Add polynomial/spline features or use GBDT/RF |
| **Cone / fan widening right** | Heteroscedasticity | Transform target with `np.log1p(y)` |
| **Sharp horizontal ceiling** | Right-censored target | Flag cap or use non-linear/censored models |
| **Vertical stripes at integers** | Discrete X feature | Add slight `x_jitter` or switch to boxplot |
| **Separate color islands** | Strong class separability | Linear/nonlinear classifier will excel |

---

## 3. Good vs. Bad Visual Patterns

| Good Scatter Plot | Bad Scatter Plot |
| :--- | :--- |
| Uses `alpha=0.3–0.6` for thousands of points | Solid opaque blob hiding internal density |
| Clear axis labels with units | Unlabeled axes or truncated misleading scale |
| Distinct colorblind-safe palette for `hue` | 15 near-identical rainbow colors |

---

## 4. When to Use / When NOT to Use

**Use when:** Inspecting two continuous variables; verifying correlation numbers; plotting spatial coordinates or 2D embeddings (PCA/UMAP).

**Do NOT use when:** Plotting 100k+ points raw without `alpha`/`hexbin`; one axis is pure categorical text (use [Box Plot](../03_Box_Plot/README.md) or [Violin Plot](../04_Violin_Plot/README.md)); comparing 10 features at once (use [Correlation Heatmap](../07_Correlation_Heatmap/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1: Ignoring extreme X-axis outliers.** One point at $x=100$ can flip the sign of Pearson $r$.
- **Mistake 2: Connecting unsorted scatter points with a line.** Lines imply ordering—only connect after sorting or for time series ([Line Plot](../10_Line_Plot/README.md)).
- **Debug Tip:** Pair `sns.scatterplot` with `plt.hexbin(x, y, gridsize=35, cmap='Blues')` whenever $n > 10{,}000$.

---

## 6. Interview Q&A

**Q1. What is the difference between an outlier and a high-leverage point?**
> An **outlier** has an unusual $y$ value given its $x$ (large vertical residual). A **high-leverage point** has an extreme $x$ value far from $\bar{x}$, giving it disproportionate pull over the regression slope—even if its residual looks small.

**Q2. How do you distinguish heteroscedasticity in a scatter plot?**
> Look at the vertical thickness of the point cloud as you sweep left to right: if the spread widens into a funnel/cone rather than staying roughly parallel, variance is non-constant.

---

## 7. Cross-References

- [Pair Plot](../06_Pair_Plot/README.md) • [Correlation Heatmap](../07_Correlation_Heatmap/README.md) • [Regression Line Plot](../../03_Regression/06_Regression_Line_Plot/README.md)
