# 🔍 Confusion Matrix — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Check the axis labels first:** Confirm whether rows represent *Actual* or *Predicted* labels (Scikit-learn uses rows = Actual, columns = Predicted).
2. **Verify total sample count:** Sum all cells to ensure you are evaluating the expected test split (not training data by mistake).
3. **Inspect the diagonal:** High values along the main diagonal indicate strong classification performance.
4. **Compare raw counts and row-normalized rates:** Raw counts tell you *operational volume*; normalized rates tell you *per-class accuracy/recall*.
5. **Diagnose off-diagonal hotspots:** Look for concentrated errors in specific rows (missed class) or columns (over-predicted class).

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Bright diagonal, near-zero off-diagonal** | Strong, well-separated classifier | Validate on unseen folds & check probability calibration. |
| **One entire column is bright** | Model collapses to predicting the majority class | Apply class weights, resampling, or threshold adjustment. |
| **High FP, low FN** | Overly aggressive positive predictions | Increase decision threshold $t$ or add precision-focused features. |
| **Low FP, high FN** | Overly conservative positive predictions | Decrease decision threshold $t$ or increase positive class weight. |
| **Symmetric off-diagonal swap between classes A & B** | Ambiguous feature boundary between A and B | Engineer discriminative features or audit noisy labels between A & B. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Diagonal values dominate both in raw count and normalized percentage (e.g., > 90% in every row), with any remaining errors matching the acceptable domain cost profile.
- **Bad Pattern:** A minority class row has near-zero diagonal recall (`0%–10%`) while the majority class cell looks bright blue and dominates the color scale.

---

## 4. When to Use / When NOT to Use

**Use a Confusion Matrix when:**
- Explaining exact error counts to technical or non-technical stakeholders.
- Comparing discrete decisions at a chosen production threshold.
- Diagnosing which classes are confused in a multi-class model ($K \le 20$).

**Do NOT rely solely on a Confusion Matrix when:**
- Comparing models across *all* thresholds (use [ROC Curve](../02_ROC_Curve/README.md) or [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)).
- Evaluating probability quality (use [Calibration Curve](../07_Calibration_Curve/README.md)).
- Visualizing 100+ classes (use top-$k$ accuracy and a [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md) filtered to worst classes).

---

## 5. Common Mistakes & Debugging Tips

- **Confusing rows and columns:** Swapping `confusion_matrix(y_pred, y_true)` silently transposes FP and FN. Always pass `(y_true, y_pred)`.
- **Missing rare classes:** If a class is absent from `y_test`, pass `labels=all_classes` so matrix dimensions stay consistent across folds.
- **Evaluating on training data:** Near-perfect diagonals on `X_train` hide severe overfitting. Always generate from held-out validation/test predictions.
- **Forgetting threshold dependence:** A poor confusion matrix does not always mean a bad model—it may just mean `0.5` is the wrong cutoff.

---

## 6. Interview Q&A

**Q1: If a model has a high FP count on an imbalanced dataset, how do you verify whether Precision is still acceptable?**
> Compute $TP / (TP + FP)$ directly from the predicted-positive column (or set `normalize="pred"`). Even a small False Positive Rate on a huge negative class can produce many FPs and tank Precision.

**Q2: How do you inspect the worst confusion pair in a 10-class matrix programmatically?**
> Copy the matrix, set the diagonal to `0` (`np.fill_diagonal(cm_copy, 0)`), and find `np.unravel_index(np.argmax(cm_copy), cm_copy.shape)` to locate `(true_class, predicted_class)`.

---

## 7. Cross-References

- [Confusion Matrix Guide](./README.md) • [Theory](./theory.md)
- [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md)
- [Precision vs Recall](../04_Precision_vs_Recall/README.md)
- [ROC Curve](../02_ROC_Curve/README.md)
