# 🔍 Interpretation: Prediction Error Plot

## 1. Step-by-Step Reading Guide

1. **Check which variable is on each axis** — remember the slope insight: regressing $y$ on $\hat{y}$ should have slope `1.0` for a calibrated model.
2. **Compare the best-fit line against the $45^\circ$ identity line.** Look at both the **gap** (intercept bias) and the **angle** (slope bias).
3. **Inspect the spread of vertical error segments.** Short uniform segments = consistent, accurate predictions; long segments = high error variance.
4. **Read $R^2$ and RMSE together.** $R^2$ is scale-free (0 to 1); RMSE tells you error in real units.
5. **Look for regions where the two lines cross and diverge.** Extremes reveal where the model under- or over-predicts most severely.

## 2. Pattern Catalog

| Pattern | Meaning | Action |
| :--- | :--- | :--- |
| Best-fit & identity nearly coincide | Strong calibration & low bias | Keep model; check residuals for non-linearity |
| Parallel shift above/below identity | Constant additive bias | Check target shift, intercept, or post-processing |
| Angle tilt (lines cross near center) | Shrinkage / variance mismatch | Check regularization strength; inspect $y$ on $\hat{y}$ slope |
| Tight segments in center, huge segments at ends | Tail failure / heteroscedasticity | Transform target or engineer tail features |
| Curved scatter crossing straight best-fit line | Non-linear bias | Switch to polynomial, spline, or tree ensemble |

## 3. Good vs Bad Patterns

- **Good:** Best-fit line closely tracks the identity line, high $R^2$, evenly sized vertical error bars, comparable train vs test plots.
- **Bad:** Big angle between best-fit and identity lines, massive vertical spikes on high targets, or negative $R^2$ (worse than predicting the mean $\bar{y}$!).

## 4. When to Use / When NOT to Use

- **Use when:** Presenting regression quality in reports/model cards, tuning regularization, or checking calibration slope.
- **Do NOT use alone when:**
  - Plotting >500 points with vertical error lines (omit segments or sample a subset for visual clarity).
  - Diagnosing subtle heteroscedasticity or autocorrelation (use [Residual Plot](../02_Residual_Plot/README.md)).

## 5. Common Mistakes & Debugging Tips

- **Forgetting that $\hat{y}$ on $y$ naturally has slope $= R^2$:** Don't panic if $\text{slope}(\hat{y} \sim y) = 0.80$ when $R^2 = 0.80$ — also check $\text{slope}(y \sim \hat{y})$, which should be $\approx 1.00$!
- **Not setting `ax.set_aspect('equal')`:** Unequal scaling visually distorts the angle between the two lines.
- **Evaluating on training data:** Inflates $R^2$ and hides calibration collapse on unseen data.

## 6. Interview Q&A

**Q1. Can the best-fit line match the $45^\circ$ identity line perfectly while $R^2$ is low (e.g., 0.30)?**  
Yes! If predictions are unbiased on average ($E[y \mid \hat{y}] = \hat{y}$) but surrounded by massive random scatter, the calibration line lies right on the diagonal while $R^2$ remains low.

**Q2. When is $R^2$ negative on a test set?**  
When the model's sum of squared errors exceeds the variance around the test mean ($\sum (y_i - \hat{y}_i)^2 > \sum (y_i - \bar{y})^2$) — meaning simply predicting the constant mean would have been more accurate.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./prediction_error_plot.ipynb)
- [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Residual Plot](../02_Residual_Plot/README.md) · [Error Distribution](../05_Error_Distribution/README.md)
