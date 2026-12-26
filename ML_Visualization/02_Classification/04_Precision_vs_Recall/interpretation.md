# 🔍 Precision vs Recall — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Locate the default `t = 0.5` line:** See what Precision and Recall you would get without tuning.
2. **Check the curve separation:** Wide flat high plateaus mean your model's predicted probabilities cleanly separate positives from negatives.
3. **Identify your business constraint:** Draw a horizontal line at your required minimum Precision or Recall, then read down to the x-axis threshold.
4. **Inspect the stability around your chosen $t$:** Avoid picking a narrow spike where a ±0.02 shift in score causes Precision to crash.
5. **Re-check the resulting Confusion Matrix** at your chosen $t$ to verify raw operational volumes.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Crossover high (`P = R >= 0.85`)** | Cleanly separable classes | Fine-tune around domain cost; model is production-ready. |
| **Precision jumps wildly near `t = 0.95`** | Very few samples exceed `0.95` (high variance) | Avoid extreme thresholds or gather more validation data. |
| **Both curves cross very early (`t < 0.2`)** | Imbalanced dataset or poorly calibrated low scores | Lower threshold or apply probability calibration. |
| **Precision stays flat & low across all `t`** | Weak model / noisy features | Retrain with stronger features before tuning threshold. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Smooth, broad curves with a high crossover point and gentle slopes near the chosen operating threshold.
- **Bad Pattern:** Choosing a brittle threshold on a noisy spike, or blindly keeping `t = 0.5` on a 5% positive dataset where Recall collapses to `0.15`.

---

## 4. When to Use / When NOT to Use

**Use Precision vs Recall vs Threshold when:**
- Deploying a binary classifier and deciding its production cutoff.
- Translating SLA targets ("catch 95% of fraud") into code.
- Explaining why raising/lowering sensitivity impacts alert volume.

**Do NOT use it alone when:**
- Comparing multiple model architectures across *all* thresholds simultaneously (use [ROC Curve](../02_ROC_Curve/README.md) or [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)).
- Checking whether probabilities match real frequencies (use [Calibration Curve](../07_Calibration_Curve/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Array length mismatch error:** `ValueError: x and y must have same first dimension` happens because `len(thresholds) == len(precision) - 1`. Use `precision[:-1]` and `recall[:-1]`.
- **Tuning on test data:** Always use out-of-fold validation predictions or a dedicated validation split.
- **Ignoring probability shift:** If your classifier outputs scores compressed in `[0.3, 0.7]`, inspect score histograms or calibrate before applying business cost formulas.

---

## 6. Interview Q&A

**Q1: If Precision and Recall are equally important, is the intersection `P = R` always the best threshold?**
> Often close, yes, though maximizing `F1` mathematically balances their harmonic mean and can differ slightly when slopes are asymmetric.

**Q2: How do you deploy a custom threshold in Scikit-learn 1.5+?**
> Wrap the estimator in `TunedThresholdClassifierCV` (or `FixedThresholdClassifier`) so the threshold is cleanly encapsulated inside the pipeline.

---

## 7. Cross-References

- [Precision vs Recall Guide](./README.md) • [Theory](./theory.md)
- [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)
- [F1 Score Comparison](../05_F1_Score_Comparison/README.md)
- [Confusion Matrix](../01_Confusion_Matrix/README.md)
