# 🔍 Interpretation: Error Distribution Plot

## 1. Step-by-Step Reading Guide

1. **Confirm the error definition.** Is it signed ($y - \hat{y}$), absolute ($|y - \hat{y}|$), or percentage ($\text{APE}$)?
2. **Locate the bulk (`P50` / median).** This represents the "typical" user experience.
3. **Compare `MAE` vs `RMSE`.** Check if $\text{RMSE} / \text{MAE}$ is near `1.25` (normal-like) or much larger (heavy tail).
4. **Inspect the far right tail (`P90`, `P95`, `P99`).** Read off the error value at the 95% mark on the ECDF.
5. **Check against the SLA target.** Plot a vertical line at the business tolerance $\tau$ to see the exact fraction of acceptable predictions.

## 2. Pattern Catalog

| Pattern | Diagnosis | Likely Cause | Action |
| :--- | :--- | :--- | :--- |
| Sharp spike near `0`, short smooth tail | Accurate, predictable model | Strong signal, clean data | Monitor in production |
| Low `P50` but extreme `P95`/`P99` tail | Rare catastrophic misses | Outliers, regime changes, missing rare features | Audit worst 5% rows; consider Huber/quantile loss |
| Secondary bump on the right | Two error regimes | Hard subpopulation or bad data source | Segment error distribution by category/region |
| Flat broad plateau from `0` to large value | High uniform uncertainty | Weak predictive features | Feature engineering or more data |
| Huge spike at `100%+` on APE plot | Small-denominator artifact | True targets $y_i \approx 0$ | Switch to absolute error or sMAPE/WMAPE |

## 3. Good vs Bad Patterns

- **Good:** ECDF curve shoots steeply toward `1.0` before crossing the SLA tolerance line; `P95` is a modest multiple of `P50`.
- **Bad:** Long flat tail stretching far past the SLA line; two separate models look equal on MAE while one has double the `P99` tail risk.

## 4. When to Use / When NOT to Use

- **Use when:** Defining SLAs, sizing safety buffers, comparing tail risk across models, or presenting accuracy in plain business terms.
- **Do NOT use alone when:**
  - Checking over- vs under-prediction bias (signed [Residual Distribution](../03_Residual_Distribution/README.md) keeps the sign!).
  - Checking linearity or heteroscedasticity (use [Residual Plot](../02_Residual_Plot/README.md)).

## 5. Common Mistakes & Debugging Tips

- **Hiding extreme outliers with `xlim`:** Clipping the X-axis hides the exact worst-case misses that matter most! Annotate clipped counts if you ever zoom in.
- **Reporting only mean error (MAE):** Skewed error distributions can have a respectable mean while failing badly on 10% of high-value customers.
- **Ignoring subgroup errors:** Always facet or overlay error ECDFs by key business segments (e.g., new vs returning users).

## 6. Interview Q&A

**Q1. If Model A has MAE = 5.0, RMSE = 6.2 and Model B has MAE = 5.1, RMSE = 14.8, which would you deploy for a safety-critical ETA system?**  
Model A! Although their MAEs are nearly identical, Model B's huge RMSE (`14.8` vs `6.2`) reveals a much heavier tail of severe misses (`RMSE/MAE ≈ 2.9` vs `1.24`).

**Q2. Why pair an Error Histogram with an ECDF?**  
Histograms depend on bin widths and make exact percentile lookups hard. An ECDF is **bin-free** and lets you read `P50`, `P90`, `P95`, and SLA hit-rates directly off the Y-axis.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./error_distribution.ipynb)
- [Residual Distribution](../03_Residual_Distribution/README.md) · [ECDF Plot](../../01_Data_Exploration/11_ECDF_Plot/README.md) · [Histogram](../../01_Data_Exploration/01_Histogram/README.md)
