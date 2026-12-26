# 🔍 Calibration Curve — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Check the diagonal alignment:** The closer the curve tracks $y = x$, the more trustworthy the predicted probabilities.
2. **Identify the shape of deviation:** S-shape (overconfident extremes) vs. inverted S-shape (underconfident compression) vs. vertical shift (prior mismatch).
3. **Check the probability histogram underneath:** Ignore wild jumps caused by bins with only 2–5 samples.
4. **Compare Brier Score / Log-Loss** before and after calibration on held-out data.
5. **Confirm ranking didn't regress:** Verify ROC-AUC / AP remained stable after post-hoc calibration.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Curve hugs diagonal across bins** | Well-calibrated model | Safe for expected-value calculations & risk pricing. |
| **Below diagonal near `1`, above near `0` (S-shape)** | Overconfident (common in Naive Bayes, unregularized nets) | Apply Platt Scaling (`sigmoid`) or temperature scaling. |
| **Above diagonal near `0`, below near `1` (Inverted S)** | Underconfident (common in Random Forest, AdaBoost) | Apply Platt Scaling or Isotonic Regression. |
| **Entire curve shifted below diagonal** | Predicted probabilities systematically too high | Check class oversampling (e.g., SMOTE) without prior correction! |
| **All points clustered near prevalence $\pi$** | Uninformative / underfitted model | Improve features or model capacity—calibration won't fix weak signal. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Curve closely follows $y = x$ across *populated* bins, with predictions spreading broadly toward `0` and `1` (high sharpness).
- **Bad Pattern:** Curve swings wildly above/below diagonal, or all points sit tightly on the base rate $\pi$ with no discrimination.

---

## 4. When to Use / When NOT to Use

**Use a Calibration Curve when:**
- Predicted probabilities drive monetary risk, bidding, medical counseling, or threshold cost formulas.
- Combining probabilities from multiple diverse classifiers in an ensemble.

**Do NOT rely solely on a Calibration Curve when:**
- You only care about top-$k$ ranking (use [Lift and Gain Charts](../08_Lift_and_Gain_Charts/README.md) or [PR Curve](../03_Precision_Recall_Curve/README.md)).
- You need exact discrete error counts (use [Confusion Matrix](../01_Confusion_Matrix/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Forgetting SMOTE breaks calibration:** Training on 50/50 resampled data shifts predicted probabilities drastically upward relative to a real 5% positive world. Always recalibrate on *real-prevalence* validation data!
- **Calibrating on the training set:** Causes severe overfitting—especially with Isotonic Regression. Always use `CalibratedClassifierCV(cv=5)` or a separate calibration split.
- **Using too few/many bins:** On small datasets, try `strategy="quantile"` so every bin has equal sample count and stable variance.

---

## 6. Interview Q&A

**Q1: A dummy model always predicts the overall positive rate `0.20`. What does its calibration curve look like?**
> It has a single point right at `(0.20, 0.20)`—technically *perfectly calibrated*! That is why you must always check **sharpness** (histogram), **AUC**, and **resolution** alongside a calibration curve.

**Q2: Why do Random Forests often appear underconfident?**
> Averaging predictions across many noisy/regularized trees pulls extreme probabilities back toward the middle, preventing outputs from reaching `0.0` or `1.0`.

---

## 7. Cross-References

- [Calibration Curve Guide](./README.md) • [Theory](./theory.md)
- [ROC Curve](../02_ROC_Curve/README.md)
- [Lift and Gain Charts](../08_Lift_and_Gain_Charts/README.md)
- [Precision vs Recall](../04_Precision_vs_Recall/README.md)
