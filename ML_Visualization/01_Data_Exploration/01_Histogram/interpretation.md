# 🔍 Histogram — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Check the Y-Axis unit:** Is it raw `Count`, `Probability`, or `Density`? Never compare raw count histograms of unequal group sizes.
2. **Verify bin width:** Confirm the plot uses a principled rule (`"fd"`, `"scott"`) rather than an arbitrary small bin count.
3. **Identify overall shape:** Symmetric, right-skewed, left-skewed, uniform, or bimodal?
4. **Inspect the tails & edges:** Look for isolated bars (outliers), sharp vertical walls (capping/clipping), or spikes at 0 (zero inflation).
5. **Compare mean vs. median:** Their gap quantitatively confirms the visual skewness.
6. **Cross-check with a companion plot:** Overlay a KDE or inspect a [Q-Q Plot](../12_QQ_Plot/README.md) for tail precision.

---

## 2. Pattern Analysis Table

| Visual Pattern | What It Means | Typical ML Action |
| :--- | :--- | :--- |
| **Bell-shaped & symmetric** | Roughly Gaussian ($|\gamma_1| < 0.5$) | `StandardScaler`; linear/Gaussian models work well |
| **Right-skewed (long right tail)** | Many small values, few very large (income, latency, price) | Apply `np.log1p(x)`, Box-Cox, or Yeo-Johnson |
| **Left-skewed (long left tail)** | Clustered near high values (exam scores, age at retirement) | Reflect & log, or use `PowerTransformer` |
| **Bimodal / Multimodal** | Two or more distinct subpopulations mixed together | Inspect categorical splits; engineer cluster/group indicator |
| **Sharp wall / spike at max or min** | Censored or capped data (e.g., `MedHouseVal = 5.0`) | Add an `is_capped` flag or use censored/tree models |
| **Massive spike at zero** | Zero-inflated feature (purchases, claims, clicks) | Create binary `has_value = (x > 0)` + transform positive values |
| **Comb-like alternating gaps** | Over-binning integer/rounded values | Use discrete bars or reduce bin count |
| **Isolated distant bars** | Extreme outliers or sentinel codes (`-999`, `9999`) | Audit raw records; replace sentinels with `NaN`, winsorize, or use `RobustScaler` |

---

## 3. Good vs. Bad Visual Patterns

| Good Histogram (Diagnostic Quality) | Bad Histogram (Misleading) |
| :--- | :--- |
| Uses Freedman–Diaconis or tests 2 bin widths | Default `bins=10` hiding a clear bimodal split |
| Labels axis with feature name **and units** | Missing units or unlabeled count vs. density |
| Uses `stat="density"` when comparing unequal groups | Raw counts making the minority class look invisible |
| Clearly marks mean, median, or thresholds | Overcrowded with 6 overlapping semi-transparent series |

---

## 4. When to Use / When NOT to Use

**Use a Histogram when:**
- Exploring a single continuous feature with $n \ge 50$.
- Checking for skewness, capping walls, zero-inflation, or sentinel outliers.
- Verifying whether residuals look roughly bell-shaped.

**Do NOT use a Histogram when:**
- Variable is categorical or has $< 10$ discrete levels → use [Count Plot](../08_Count_Plot/README.md).
- Comparing 4+ groups simultaneously → use [Box Plot](../03_Box_Plot/README.md) or [Violin Plot](../04_Violin_Plot/README.md).
- Reading exact quantiles/percentiles → use [ECDF Plot](../11_ECDF_Plot/README.md).
- Strictly testing normality in tails → use [Q-Q Plot](../12_QQ_Plot/README.md).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1: Treating discrete IDs or ZIP codes as continuous.** Always check `df[col].nunique()` before plotting.
- **Mistake 2: Applying `np.log(x)` directly to zeros or negatives.** Use `np.log1p(x)` for $x \ge 0$, or `PowerTransformer(method="yeo-johnson")` when negatives exist.
- **Mistake 3: Forgetting train-only fitting.** Compute clipping thresholds and `PowerTransformer` parameters on `X_train` only—never leak `X_test`.
- **Debug Tip:** If a histogram looks completely empty except for one thin bar on the far left, there is almost certainly a single extreme outlier compressing the axis. Print `df[col].describe(percentiles=[0.01, 0.5, 0.99, 0.999])`.

---

## 6. Interview Q&A

**Q1. A histogram of house prices shows a tall spike at exactly \$500,000. What should you suspect?**
> Right-censoring (data capping): values above \$500,000 were likely truncated to \$500,000 during data collection. Standard linear regression will under-predict high-end houses unless this cap is flagged, modeled (e.g., Tobit regression), or filtered appropriately.

**Q2. Why can a bimodal histogram break a linear regression model?**
> It often signals a missing categorical feature (e.g., weekday vs. weekend, two customer tiers) or an unobserved latent group. Fitting one global mean or slope averages across two distinct regimes.

---

## 7. Cross-References

- [KDE Plot](../02_KDE_Plot/README.md) • [Box Plot](../03_Box_Plot/README.md) • [Violin Plot](../04_Violin_Plot/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md)
