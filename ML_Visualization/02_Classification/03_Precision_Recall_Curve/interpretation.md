# 🔍 Precision-Recall Curve — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Plot the horizontal random baseline** at $y = \text{prevalence}$ so you know what "random" looks like.
2. **Inspect the left side (`Recall < 0.2`):** High Precision here means the highest-scored predictions are very trustworthy (ideal for automated actions or top-$k$ review).
3. **Trace how quickly Precision collapses** as Recall approaches `1.0`. A cliff drop shows where the model runs out of clean positives and starts emitting false alarms.
4. **Overlay iso-$F_1$ curves** (or check specific Precision targets like `Precision >= 0.80`) to see the maximum achievable Recall at your quality bar.
5. **Compare AP across models** on the exact same validation split so prevalence is identical.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Stays near `Precision = 1.0` up to high Recall** | Strong separation of positive class | Double-check for leakage; great candidate for production. |
| **High Precision at low Recall, rapid drop after 0.3** | Model captures obvious positives only | Good for top-$k$ alerts; add features for harder positives. |
| **Flat line near prevalence $\pi$** | Uninformative random ranking | Revisit features, model family, or label quality. |
| **Sawtooth spikes on small validation set** | Individual positive/negative flips change Precision | Use larger validation set or cross-validation curves. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Large area between the curve and the horizontal prevalence baseline, sustaining useful Precision across your target Recall band.
- **Bad Pattern:** Curve hovers near the baseline, or plunges below `0.2` Precision almost immediately even though ROC-AUC looked strong.

---

## 4. When to Use / When NOT to Use

**Use a Precision-Recall Curve when:**
- Positive class prevalence is low (< 10–15%).
- False positives directly waste expensive review capacity or annoy users.
- Both classes are *not* symmetrically important.

**Do NOT use a Precision-Recall Curve alone when:**
- Comparing two test sets with *different* class prevalences (PR curves are not comparable across different priors).
- You need to verify predicted probability accuracy (use [Calibration Curve](../07_Calibration_Curve/README.md)).
- Stakeholders specifically care about False Negative vs. False Positive trade-offs for a negative class too (add [ROC Curve](../02_ROC_Curve/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Forgetting to invert labels:** Always pass the minority/event class as positive (`pos_label=1`). Computing PR on a 98% majority class makes every model look falsely near-perfect.
- **Linearly interpolating PR-AUC:** Use `average_precision_score` instead of `auc(recall, precision)` for unbiased scoring.
- **Evaluating on artificially balanced test sets:** If you oversample the test set with SMOTE, the PR baseline shifts upward and no longer reflects real-world Precision!

---

## 6. Interview Q&A

**Q1: If you downsample negatives in your test set from 99:1 to 1:1, what happens to ROC vs. PR?**
> ROC stays approximately unchanged because TPR and FPR are invariant to class ratio. PR jumps dramatically upward because reducing negatives slashes FP and inflates Precision.

**Q2: A PR curve starts at `Recall = 0, Precision = 1` by convention—does that mean the top prediction was actually correct?**
> Not necessarily. Scikit-learn appends `(0, 1)` to anchor the curve at `t > max(score)`. Always check the *second* point to verify the top-ranked instance.

---

## 7. Cross-References

- [Precision-Recall Curve Guide](./README.md) • [Theory](./theory.md)
- [ROC Curve](../02_ROC_Curve/README.md)
- [Precision vs Recall](../04_Precision_vs_Recall/README.md)
- [F1 Score Comparison](../05_F1_Score_Comparison/README.md)
