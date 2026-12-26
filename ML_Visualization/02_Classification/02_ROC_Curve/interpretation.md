# 🔍 ROC Curve — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Check the curve against the diagonal:** Curves above the dashed line outperform random guessing; steeper initial rises near `FPR = 0` are especially valuable.
2. **Focus on the operating region you care about:** If false alarms are expensive (fraud, spam), zoom into `FPR <= 0.05` instead of relying purely on global AUC.
3. **Compare curves visually for crossings:** Two models with identical AUC can behave differently at low vs. high FPR.
4. **Extract concrete threshold values:** Remember the curve hides thresholds along its arc—annotate or print the threshold at your chosen `(FPR, TPR)` point.
5. **Cross-check class balance:** Always inspect positive prevalence before trusting a high AUC.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Tight hug to top-left corner (`AUC > 0.95`)** | Excellent discrimination—or possible data leakage | Audit pipeline for target leakage before celebrating. |
| **Smooth convex arc above diagonal** | Healthy, well-behaved classifier | Pick threshold via domain cost or Youden's $J$. |
| **Line hugs diagonal (`AUC ≈ 0.50`)** | No predictive signal | Check feature engineering, hyperparameters, or shuffled labels. |
| **Curve lies below diagonal (`AUC < 0.50`)** | Inverted scores or flipped positive class label | Verify `predict_proba[:, 1]` targets the intended positive class. |
| **Single sharp corner with straight lines** | Hard binary labels (`y_pred`) passed instead of probabilities | Re-plot using `predict_proba` or `decision_function`. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** A smooth, monotonically rising curve arching sharply toward `(0, 1)`, beating baseline models consistently across cross-validation folds.
- **Bad Pattern:** A jagged staircase near the diagonal, or an `AUC = 0.99` on a 1:1000 imbalanced task where Precision at top-1% alerts is under 10%.

---

## 4. When to Use / When NOT to Use

**Use an ROC Curve when:**
- Classes are reasonably balanced (e.g., 30%–70% positive).
- False positives and false negatives carry comparable importance.
- Comparing continuous ranking models independently of threshold.

**Do NOT use an ROC Curve alone when:**
- The positive class is rare (< 5%) — use [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md).
- You must confirm that `0.75` means a 75% real probability — use [Calibration Curve](../07_Calibration_Curve/README.md).
- You need to pick an exact cutoff for business stakeholders — use [Precision vs Recall](../04_Precision_vs_Recall/README.md) or [Lift and Gain Charts](../08_Lift_and_Gain_Charts/README.md).

---

## 5. Common Mistakes & Debugging Tips

- **Passing `y_pred` instead of `y_score`:** Yields a misleading triangle with one bend. Always use `clf.predict_proba(X)[:, 1]`.
- **Ignoring class ordering:** Check `clf.classes_` to confirm index `1` corresponds to your positive class.
- **Assuming higher AUC = better probability:** Uncalibrated SVMs or Naive Bayes can have high AUC with terrible log-loss.
- **Forgetting confidence bands:** On small datasets ($N < 200$), bootstrap AUC or plot mean ± std across stratified CV folds.

---

## 6. Interview Q&A

**Q1: Two models both have AUC = 0.85, but their ROC curves cross. Which one do you pick?**
> Pick the model with higher TPR in the specific FPR region required by the business. For example, if fraud blocking caps FPR at 2%, choose whichever curve is higher at `FPR = 0.02`.

**Q2: What happens to ROC-AUC if you double all predicted probabilities (capped at 1) without changing order?**
> Nothing (aside from ties introduced by capping at 1). ROC-AUC depends strictly on relative ranking.

---

## 7. Cross-References

- [ROC Curve Guide](./README.md) • [Theory](./theory.md)
- [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)
- [Calibration Curve](../07_Calibration_Curve/README.md)
- [Confusion Matrix](../01_Confusion_Matrix/README.md)
