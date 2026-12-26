# 🔍 Interpretation: Regression Line Plot

## 1. Step-by-Step Reading Guide

1. **Look at the raw points first** (mentally ignore the line). Is the cloud linear, curved, clustered, or flat?
2. **Check direction and slope.** Positive tilt = upward trend; negative tilt = downward trend; flat = weak/no linear link.
3. **Inspect the 95% confidence band.** Narrow band = precise slope estimate; wide flared edges = few samples or high noise at extremes.
4. **Scan for outliers and leverage points.** Does a single point at the far left or far right drag the entire line toward itself?
5. **Check subgroup colors (`hue`).** If you have a categorical variable, plot separate regression lines per group to test for interactions or Simpson's paradox.

## 2. Pattern Catalog

| Pattern | Meaning | Action |
| :--- | :--- | :--- |
| Tight linear band with narrow CI | Strong linear relationship | Keep feature; proceed to modeling |
| Flat line with wide CI crossing horizontal | No clear linear association | Check for U-shape (non-linear!) before dropping feature |
| Curved point cloud cut straight across | Missed non-linearity | Fit `order=2/3`, `lowess=True`, or transform $x$ |
| One distant point dragging the line | High-leverage outlier | Compare OLS vs **Huber / Theil–Sen** robust fit |
| Diverging lines across subgroups | Interaction effect (`x * group`) | Add interaction term to model |
| Opposite slopes globally vs per group | Simpson's paradox | Always include the confounding grouping variable |

## 3. Good vs Bad Patterns

- **Good:** Points evenly distributed above and below the curve across the entire X range, no dramatic bends, narrow confidence band relative to slope.
- **Bad:** Confident-looking straight line summarizing two completely separate clusters, or a curve extrapolated wildly beyond `x_max`.

## 4. When to Use / When NOT to Use

- **Use when:** Exploring individual continuous predictors, presenting bivariate trends, checking polynomial/log transforms, or comparing group slopes.
- **Do NOT use alone when:**
  - Evaluating a multivariate model with 20 features (use [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) & [Partial Dependence](../../07_Feature_Importance_and_Explainability/05_Partial_Dependence_Plot/README.md)).
  - Making causal claims from purely observational correlations.

## 5. Common Mistakes & Debugging Tips

- **Extrapolating beyond the observed X-range:** Linear trends often saturate or reverse outside $[\min(x), \max(x)]$.
- **Confusing CI with PI:** Remember that `sns.regplot()` draws the **confidence interval for the mean line**, NOT the prediction interval containing 95% of data points!
- **Ignoring overplotting:** Use `scatter_kws={'alpha': 0.25, 's': 18}` or `x_bins` on large datasets.

## 6. Interview Q&A

**Q1. What is Anscombe's Quartet and why does it prove regression line plots are essential?**  
Anscombe constructed four small datasets with virtually identical summary statistics ($n$, mean, variance, correlation, OLS slope/intercept, $R^2$) yet completely different scatter shapes (linear, quadratic, outlier, leverage). Only plotting them reveals which one is genuinely linear.

**Q2. When should you use `robust=True` (Huber/RLM) instead of OLS on a regression line plot?**  
When a few extreme Y-outliers are corrupting the fitted line and you want to capture the trend of the **bulk** of the data rather than chasing outliers.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./regression_line_plot.ipynb)
- [Scatter Plot](../../01_Data_Exploration/05_Scatter_Plot/README.md) · [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Residual Plot](../02_Residual_Plot/README.md)
