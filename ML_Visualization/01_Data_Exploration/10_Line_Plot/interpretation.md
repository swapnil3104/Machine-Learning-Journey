# 🔍 Line Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Verify X-axis ordering & units:** Is it strictly sorted timestamps/steps? Are intervals evenly spaced?
2. **Identify overall trend:** Rising, falling, flat, or cyclical?
3. **Check seasonality:** Regular repeating peaks/troughs (daily, weekly, yearly)?
4. **Look for structural breaks & spikes:** Sudden jumps, flatlines (sensor outages), or isolated anomalies?
5. **Check variance stability:** Are wave swings constant height (additive) or growing over time (multiplicative)?

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Consistent upward/downward drift** | Non-stationary trend | Use chronological split + differencing/trend feature |
| **Regular repeating waves** | Seasonality | Add lag features ($y_{t-7}$) & cyclical encodings |
| **Flatline segment** | Sensor outage / forward-fill artifact | Audit missing data masks |
| **Sudden vertical cliff / step** | Regime shift or definition change | Flag regime change; consider retraining on recent window |
| **Widening oscillations** | Multiplicative variance | Apply `np.log1p(y)` before forecasting |

---

## 3. Good vs. Bad Visual Patterns

| Good Line Plot | Bad Line Plot |
| :--- | :--- |
| Sorted X-axis with raw + rolling mean overlay | Unsorted spaghetti zig-zag |
| 1–5 distinct lines with direct labels | 15 overlapping rainbow lines |
| Marks missing gaps cleanly (`NaN` break) | Smoothly connects across 6-month outage |

---

## 4. When to Use / When NOT to Use

**Use when:** Data is ordered by time, step, epoch, or continuous parameter (learning/validation curves).

**Do NOT use when:** X-axis is unordered categories ([Bar Chart](../09_Bar_Chart/README.md)); comparing two non-sequential features ([Scatter Plot](../05_Scatter_Plot/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Plotting before calling `df.sort_values("date")`.
- **Mistake 2:** Not using `hue` or `alpha` properly when multiple observations share the same X timestamp (Seaborn automatically plots the mean + 95% CI band—which is great, but always know it's aggregating!).

---

## 6. Interview Q&A

**Q1. What does a sudden step-change in a feature's weekly average line plot tell you in production?**
> Potential **data drift** or an upstream pipeline schema/unit change (e.g., currency switch or sensor recalibration). Model predictions after the step should be audited immediately.

---

## 7. Cross-References

- [Bar Chart](../09_Bar_Chart/README.md) • [Training vs. Validation Loss](../../04_Model_Training_and_Optimization/01_Training_vs_Validation_Loss/README.md) • [Learning Curve](../../04_Model_Training_and_Optimization/03_Learning_Curve/README.md)
