# 🔍 Interpretation: Cross-Validation Score Plot

## 1. Step-by-Step Reading Guide

1. **Verify the Y-axis scale:** Check whether small differences are exaggerated by a zoomed axis.
2. **Read the central tendency (mean/median):** Does the model meet the baseline or target score?
3. **Inspect fold-to-fold spread (std/IQR):** Narrow spreads indicate reliable generalization; wide spreads indicate high sensitivity to which samples land in validation.
4. **Look for outlier folds:** A single fold sharply lower (or suspiciously higher) than the rest deserves direct row-level inspection.
5. **Check overlap between models:** If Model A's boxplot heavily overlaps Model B's boxplot, their difference may be negligible—consider speed, interpretability, or paired differences.
6. **For `TimeSeriesSplit`:** Read **left to right chronologically** to detect trend/drift or sample-size growth.

---

## 2. Pattern Catalog

### A. Underfitting (Uniformly Low)
- **Visual cue:** Tight, flat cluster of low scores across all folds.
- **Diagnosis:** Consistent high bias; model cannot capture signal regardless of which split is used.
- **Fix:** Try a more expressive model family or richer features.

### B. Overfitting / High Variance (Wide Spread)
- **Visual cue:** Large box/std band (e.g., scores ranging from 0.65 to 0.94 across folds).
- **Diagnosis:** Model is sensitive to exact training samples (overparameterized or small dataset).
- **Fix:** Add regularization, reduce model complexity, or gather more data.

### C. Good Fit (High & Tight)
- **Visual cue:** Consistently high bars / compact box with low std across every fold.
- **Diagnosis:** Strong, dependable out-of-sample performance.
- **Fix:** Proceed to final evaluation on untouched test set and error analysis.

### D. Noisy / Single Outlier Fold
- **Visual cue:** 4 folds at 0.90+, 1 fold at 0.68.
- **Diagnosis:** Rare class imbalance, corrupted labels, extreme outlier values, or subgroup shift in that fold.
- **Fix:** Print indices and inspect errors inside the outlier fold; verify stratification/grouping.

### E. Suspiciously Perfect / Divergent Fold (Leakage Alert)
- **Visual cue:** Fold score hits `0.999` or `1.000` unexpectedly, or `TimeSeriesSplit` drops sharply on latest fold.
- **Diagnosis:** Potential duplicate rows, target leakage, or sudden production regime shift.
- **Fix:** Deduplicate, audit feature pipeline, inspect time drift.

---

## 3. Good vs. Bad Patterns

| Feature | ✅ Good Pattern | ❌ Bad Pattern |
|---|---|---|
| Spread | Tight, consistent fold scores | Wild swings between folds |
| Outliers | None | One or more crashing folds |
| Model comparison | Clearly separated upper box | Heavy overlap with simpler baseline |
| Trend (time series) | Stable or gently improving | Sharp collapse on most recent fold |

---

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Comparing **different model families** (LogReg, SVM, RF, XGBoost, MLP) fairly.
- Auditing split stability before promoting a model to production.
- Checking `TimeSeriesSplit` performance across chronological windows.

### ❌ When NOT to Use
- To monitor **epoch-by-epoch** training convergence — use [Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md).
- To diagnose **data-size scaling** — use [Learning Curve](../03_Learning_Curve/README.md).

---

## 5. Common Mistakes & Debugging Tips

1. **Comparing Models on Different CV Splits:** Always pass a fixed `cv` object with `random_state` to every model.
2. **Preprocessing Outside `Pipeline`:** Scaling, imputing, or doing SMOTE before `cross_val_score` leaks validation statistics and inflates every fold artificially.
3. **Ignoring `train_score`:** Use `cross_validate(..., return_train_score=True)` when you want to see both train and val bars per fold to spot overfitting!
4. **Too Few Folds on Small Data:** `K=3` gives noisy estimates; use `K=10` or `RepeatedStratifiedKFold(n_splits=5, n_repeats=5)`.

---

## 6. Interview Q&A

**Q1: Your `cross_val_score` results are `[0.91, 0.90, 0.92, 0.89, 0.61]`. What do you do before changing the model?**  
**A:** Immediately inspect **Fold 5's validation indices and predictions**! A single collapsing fold usually indicates outliers, label errors, missing values, class imbalance, or a hidden group/time shift in those specific rows.

**Q2: Why can't you run a plain two-sample t-test on two models' 5-fold CV scores?**  
**A:** First, the two sets of scores are **paired** by fold. Second, even paired fold differences are **not strictly independent** because the training folds overlap heavily (each training sample appears in 4 out of 5 training sets). Use Nadeau & Bengio's corrected resampled t-test or repeated CV.

**Q3: When is `TimeSeriesSplit` fold plot expected to slope *upward* from Fold 1 to Fold 5?**  
**A:** In an expanding-window `TimeSeriesSplit`, Fold 1 trains on only a small slice of history while Fold 5 trains on almost all history—so upward progression reflects improved data volume (assuming stationary dynamics).

---

## 7. Cross-References

- [README.md](./README.md) — Overview & executable examples
- [theory.md](./theory.md) — Statistical formulation & corrected t-test
- [05 Hyperparameter Comparison](../05_Hyperparameter_Comparison/README.md)
- [03 Learning Curve](../03_Learning_Curve/README.md)
