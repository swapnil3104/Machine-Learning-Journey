# 🔍 F1 Score Comparison — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Check the averaging method** in the axis label (`binary`, `macro`, `weighted`, or `micro`).
2. **Look at sorted ranking:** Identify the top 2–3 models rather than just the single tallest bar.
3. **Check overlapping error bars:** If Model A (`0.84 ± 0.03`) and Model B (`0.83 ± 0.04`) overlap heavily, prefer the simpler, faster, or better-calibrated model.
4. **Watch the axis baseline:** Check whether the axis starts at `0.0` or is zoomed (e.g., `0.80–1.00`), so tiny differences are not visually exaggerated.
5. **Follow up with diagnostics:** Inspect the winning model's [Confusion Matrix](../01_Confusion_Matrix/README.md) and [Precision vs Recall](../04_Precision_vs_Recall/README.md) curve.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Wide gap between top model & baseline** | Strong model/feature advantage | Verify no data leakage in the winner's pipeline. |
| **All models clustered closely with large error bars** | High variance / small dataset or weak features | Gather more data or engineer richer features. |
| **High Weighted F1, low Macro F1** | Minority class failure | Inspect [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md). |
| **Simple linear model matches deep ensemble** | Problem is largely linearly separable | Deploy the simpler model for interpretability & latency. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Clear comparison across 4+ diverse model families with CV error bars, sorted ordering, and explicit scoring mode labeled.
- **Bad Pattern:** Truncating the bar axis misleadingly (e.g., `0.89–0.91` without noting), omitting error bars, or comparing models trained on different splits.

---

## 4. When to Use / When NOT to Use

**Use an F1 Score Comparison when:**
- Summarizing an ML benchmark or ablation study for stakeholders.
- Picking top candidate models to tune further.

**Do NOT use it alone when:**
- One error type (`FP` or `FN`) is vastly more expensive than the other.
- You need threshold-independent ranking (use [ROC Curve](../02_ROC_Curve/README.md) or [PR Curve](../03_Precision_Recall_Curve/README.md)).
- Stakeholders care about calibrated probabilities (use [Calibration Curve](../07_Calibration_Curve/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Comparing F1 across different thresholds unfairly:** A poorly calibrated model at `t = 0.5` may lose to an inferior model whose default `0.5` happens to sit near its optimal point. Compare AP/AUC first, or tune thresholds on CV folds.
- **Using `micro` F1 on imbalanced single-label tasks:** It equals standard accuracy and hides rare classes.
- **Forgetting to zero-divide safely:** Pass `zero_division=0` in `f1_score` to avoid noisy warnings when a class receives zero predictions.

---

## 6. Interview Q&A

**Q1: If Model A has higher F1 (0.88) than Model B (0.85), is Model A always better?**
> Not automatically. If the difference falls within CV variance, if Model B is 100× faster to serve, or if Model B achieves much better Recall in a safety-critical task, Model B can be the better production choice.

**Q2: How do you compare Precision, Recall, and F1 simultaneously across models?**
> Use a grouped bar chart or dot plot displaying all three metrics per model, or inspect each model's [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md).

---

## 7. Cross-References

- [F1 Score Comparison Guide](./README.md) • [Theory](./theory.md)
- [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md)
- [Precision vs Recall](../04_Precision_vs_Recall/README.md)
- [Bar Chart](../../01_Data_Exploration/09_Bar_Chart/README.md)
