# 🔍 Classification Report Heatmap — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Scan horizontally per row:** Check if any class has a glaring imbalance between Precision and Recall.
2. **Scan vertically per column:** Low values down the `recall` column indicate under-represented or hard-to-detect classes.
3. **Compare `macro avg` vs. `weighted avg`:** Any gap larger than `0.05` signals class imbalance hurting rare classes.
4. **Check `support` counts:** Very low support (`n < 15`) means that class's metrics have wide sampling uncertainty.
5. **Drill down with a Confusion Matrix** on the weakest row to see *where* its errors land.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Uniformly bright across all rows** | Balanced, high-performing multi-class model | Verify on unseen test folds & check calibration. |
| **One row has high Precision, very low Recall** | Model rarely predicts this class (conservative) | Increase class weight or lower its score threshold. |
| **One row has low Precision, high Recall** | Model over-predicts this class | Inspect features or reduce class weight. |
| **Macro avg << Weighted avg** | Majority classes mask minority collapse | Apply stratified sampling, focal loss, or macro-F1 tuning. |
| **Entire row is `0.00`** | Class was never predicted at all | Check class support, label mapping, and `zero_division=0`. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Consistently strong cells across *every* class row, minimal gap between `macro avg` and `weighted avg`, and fixed `[0, 1]` color bar.
- **Bad Pattern:** Putting raw `support` counts into the same heatmap color bar, making every metric cell appear identically faint.

---

## 4. When to Use / When NOT to Use

**Use a Classification Report Heatmap when:**
- Evaluating multi-class models ($K \ge 3$).
- Comparing precision/recall/F1 across classes in notebooks, dashboards, or presentations.

**Do NOT use it alone when:**
- You need to know *which specific pair* of classes is swapped (pair with [Confusion Matrix](../01_Confusion_Matrix/README.md)).
- You are evaluating continuous probabilities or ranking (use [ROC Curve](../02_ROC_Curve/README.md), [PR Curve](../03_Precision_Recall_Curve/README.md), or [Calibration Curve](../07_Calibration_Curve/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Leaving `accuracy` row in the DataFrame:** Scikit-learn repeats the scalar accuracy across all three columns, which confuses readers. Drop it or display it in the chart title.
- **Mixing scales with `support`:** Exclude `support` from color mapping and append it as text or a side barplot.
- **Using auto-scaled color limits:** Auto-scaling `vmin=0.91, vmax=0.98` makes a great model look full of red warning cells! Always set `vmin=0, vmax=1`.

---

## 6. Interview Q&A

**Q1: A class has `precision = 0.90`, `recall = 0.25`, and `support = 120`. What is happening?**
> The model is very selective: whenever it *does* predict that class, it's usually right (90%), but it misses 75% of actual instances. Adjusting class weights or per-class thresholds will raise Recall.

**Q2: How can you visualize 100 classes cleanly in a Classification Report Heatmap?**
> Sort classes ascending by `f1-score` and plot only the **bottom 15–20 worst-performing classes** plus `macro avg` and `weighted avg`.

---

## 7. Cross-References

- [Classification Report Heatmap Guide](./README.md) • [Theory](./theory.md)
- [Confusion Matrix](../01_Confusion_Matrix/README.md)
- [F1 Score Comparison](../05_F1_Score_Comparison/README.md)
- [Correlation Heatmap](../../01_Data_Exploration/07_Correlation_Heatmap/README.md)
