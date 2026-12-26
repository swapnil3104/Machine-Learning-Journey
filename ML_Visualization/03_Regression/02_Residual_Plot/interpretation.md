# 🔍 Interpretation: Residual Plot

## 1. Step-by-Step Reading Guide

1. **Check the center line (`e = 0`).** On average, residuals should hover around zero everywhere from left to right.
2. **Trace the vertical envelope.** Does the vertical distance between the top and bottom edges stay roughly constant across the X-axis?
3. **Follow the LOWESS trend line.** A flat line near `0` means no systematic bias; any clear bend signals missed structure.
4. **Scan for extreme vertical spikes.** Standardized residuals with $|r_i| > 3$ warrant row-level inspection.
5. **Check sequential order (if time-indexed).** Alternating runs of positive then negative residuals indicate autocorrelation.

## 2. Pattern Catalog

| Visual Pattern | Assumption Violated | Root Cause | Fix |
| :--- | :--- | :--- | :--- |
| Random cloud of constant height | None (ideal) | Model captured signal well | Validate on test set & check distribution |
| U-shape or inverted U-shape | Linearity | Missing quadratic/non-linear term | Add polynomial features, splines, or tree model |
| Funnel / megaphone expanding right | Homoscedasticity | Variance scales with mean (multiplicative noise) | `log(y)`, `sqrt(y)`, Box-Cox, or WLS |
| Reverse funnel narrowing right | Homoscedasticity | Higher variance at small targets | Weighted Least Squares or robust variance |
| Sloped line or tilted bands | Zero mean / bias | Over-regularization or omitted variable | Check intercept, reduce $\alpha$, add features |
| Parallel diagonal stripes | Discrete target | Target is integer/count/rounded | Check Poisson/ordinal regression if appropriate |
| Sinusoidal wave (vs time $t$) | Independence | Unmodeled seasonality or trend | Add Fourier/seasonal features or lag variables |
| Single point far from cloud | Outliers / leverage | Data entry error or rare event | Inspect row; use Huber loss or RANSAC |

## 3. Good vs Bad Patterns

- **Good:** "Starry night sky" — completely featureless random scatter symmetric around `e = 0`.
- **Bad:** Any recognizable geometric shape (curve, triangle, bowtie, wave, cluster) means your model **left predictable signal on the table**.

## 4. When to Use / When NOT to Use

- **Use when:** Diagnosing linear regression, GLMs, GBDTs, or neural regressors during feature engineering and error analysis.
- **Do NOT use alone when:**
  - Checking exact tail normality (pair with [Residual Distribution](../03_Residual_Distribution/README.md) and [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md)).
  - Explaining absolute business-unit risk to non-technical stakeholders (pair with [Error Distribution](../05_Error_Distribution/README.md)).

## 5. Common Mistakes & Debugging Tips

- **Plotting residuals vs $y$ (true target):** This always creates a false positive correlation between $e$ and $y$ even for a textbook-perfect model. Use $\hat{y}$ on the X-axis!
- **Ignoring feature-specific residual plots:** A model can look clean on $e$ vs $\hat{y}$ yet still show a curved residual pattern against an individual feature $x_j$ (use partial residual plots).
- **Skipping standardization with high leverage:** A point at the far edge of $X$ can have a tiny raw residual despite massive influence. Check standardized residuals and Cook's distance.

## 6. Interview Q&A

**Q1. If a residual plot shows a clear quadratic U-shape, what happens to your test RMSE when you add $x^2$?**  
Because the U-shape represents **systematic bias** (underfitting), adding the missing quadratic term removes that bias and typically causes a sharp drop in both training and validation RMSE.

**Q2. What is the difference between heteroscedasticity and non-linearity on a residual plot?**  
**Non-linearity** shifts the *mean* (center) of residuals up and down as a curve. **Heteroscedasticity** keeps the *mean* near zero while changing the *spread* (width/variance) across $\hat{y}$.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./residual_plot.ipynb)
- [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Residual Distribution](../03_Residual_Distribution/README.md) · [Prediction Error Plot](../04_Prediction_Error_Plot/README.md)
