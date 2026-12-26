# 🔍 Interpretation: Residual Distribution Plot

## 1. Step-by-Step Reading Guide

1. **Check the center (`mean` and `median`).** Both should sit close to `0`. If `mean ≠ median`, the distribution is skewed.
2. **Compare the peak and tails against the Normal curve.** Check whether the empirical KDE closely tracks the dashed Gaussian bell.
3. **Count the modes (peaks).** More than one peak almost always means a missing grouping variable.
4. **Inspect the extreme left and right edges.** Isolated bars far past $\pm 3\sigma$ indicate outliers that dominate MSE.
5. **Confirm visually with a Q-Q plot and a normality test** (remember: with huge $n$, Shapiro–Wilk/KS tests reject trivial deviations).

## 2. Pattern Catalog

| Shape | Diagnosis | Typical Cause | Action |
| :--- | :--- | :--- | :--- |
| Symmetric bell centered at `0` | Ideal Gaussian errors | Well-specified model | Safe to use Gaussian prediction intervals |
| Shifted bell (center at `+c` or `-c`) | Global bias | Missing intercept, target drift, post-processing bug | Recalibrate offset or recheck train/test split |
| Right-skewed (long positive tail) | Occasional huge under-predictions | Multiplicative/log-normal target | Apply `log1p(y)` transform |
| Left-skewed (long negative tail) | Occasional huge over-predictions | Upper-bounded target or outlier lows | Inspect extreme lows; consider power transform |
| Leptokurtic (tall center, fat tails) | Heavy-tailed noise / outliers | Data corruption or rare spikes | Switch to Huber / MAE loss or remove bad rows |
| Bimodal (two humps) | Unmodeled mixture | Missing categorical feature | Add regime indicator or segment models |
| Uniform / flat top | Bounded noise or systematic drift | Truncated data or missing linear trend | Check [Residual Plot](../02_Residual_Plot/README.md) |

## 3. Good vs Bad Patterns

- **Good:** Single crisp bell curve centered at `0`, skewness within `[-0.5, +0.5]`, excess kurtosis near `0`.
- **Bad:** Two separate peaks, center shifted noticeably away from `0`, or fat tails extending to `±6σ`.

## 4. When to Use / When NOT to Use

- **Use when:** Checking normality, choosing between MSE vs MAE/Huber loss, or building parametric prediction intervals.
- **Do NOT use alone when:**
  - Checking heteroscedasticity (marginal histogram collapses all $\hat{y}$ values together!).
  - Comparing *error magnitudes* for SLA reporting (use [Error Distribution](../05_Error_Distribution/README.md) of $|e|$ or percentage error).

## 5. Common Mistakes & Debugging Tips

- **Trusting $p$-values blindly on large datasets:** For $n = 100{,}000$, even tiny skewness (`0.03`) yields `p < 0.001`. Always judge *practical* normality visually.
- **Checking training residuals of an overfit model:** Tree models can show artificially tight, spiky training residuals while test residuals are wide and skewed.
- **Poor bin sizing:** Use `bins='auto'` or `'fd'` (Freedman–Diaconis rule) and always overlay a KDE curve.

## 6. Interview Q&A

**Q1. If residuals are severely heavy-tailed (kurtosis = 12), why is RMSE much larger than MAE?**  
Because RMSE squares each residual before averaging, extreme tail observations contribute disproportionately more to RMSE than to MAE.

**Q2. How do you compute valid prediction intervals if your residuals are NOT normal?**  
Use **conformal prediction** (empirical quantiles of calibration residuals), **quantile regression**, or **bootstrapped residuals** instead of assuming $\pm 1.96\hat{\sigma}$.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./residual_distribution.ipynb)
- [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md) · [Error Distribution](../05_Error_Distribution/README.md) · [Residual Plot](../02_Residual_Plot/README.md)
