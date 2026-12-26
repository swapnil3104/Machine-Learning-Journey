# 🔍 Interpretation: Hyperparameter Comparison

## 1. Step-by-Step Reading Guide

1. **Check the color scale / axis range first:** Small differences (e.g., `0.941` vs `0.944`) can look dramatic under a stretched colormap!
2. **Locate the brightest (or lowest-error) region:** Is there a single isolated cell or a smooth cluster of strong values?
3. **Inspect the borders/edges:** If optimal scores hug an edge of the heatmap, your grid likely stopped too early.
4. **Check for diagonal ridges:** Diagonal bands prove the two hyperparameters **interact** (e.g., higher `C` needs lower `gamma`).
5. **Inspect CV standard deviation (`± std`):** Tie-break close scores by choosing lower fold variance.
6. **Check training & inference time:** Prefer a much faster model if its CV score is within 1 standard error of the winner.

---

## 2. Pattern Catalog

### A. Underfitting Region (Uniformly Low Corner)
- **Visual cue:** Entire row/column of cool/dark low scores (e.g., tiny `C`, `max_depth=1`, very small `gamma`).
- **Fix:** Prune that region and shift grid resolution toward better-performing zones.

### B. Overfitting Region (High Train, Low CV Corner)
- **Visual cue:** Sharp score drop-off at extreme complexity (e.g., large `gamma`, unlimited `max_depth` with `min_samples_leaf=1`).
- **Fix:** Tighten regularization bounds around the high-CV ridge.

### C. Good Fit / Broad Plateau
- **Visual cue:** A wide contiguous block of high, uniform scores with low fold-to-fold variance.
- **Fix:** Select the simplest / fastest configuration near the center of the plateau.

### D. Noisy / Checkerboard Heatmap
- **Visual cue:** High and low scores alternate randomly with no smooth gradient.
- **Fix:** Too few CV folds, small dataset, or too few random seeds. Use `RepeatedStratifiedKFold` or enlarge the dataset.

### E. Divergence / Degenerate Corner
- **Visual cue:** Entire corner crashes to chance score (or `NaN` from invalid combos/exploding LR).
- **Fix:** Mask invalid combinations and narrow the learning-rate or regularization range.

---

## 3. Good vs. Bad Patterns

| Pattern | ✅ Good | ❌ Bad |
|---|---|---|
| Optimum geometry | Broad interior plateau | Isolated spike at grid edge |
| Fold variance | Tight std across top configs | Huge error bars overlapping baseline |
| Boundary check | Score falls off on all sides | Best cell pinned against grid corner |
| Runtime | Pareto-optimal fast & accurate | 20× slower for 0.001 gain |

---

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Visualizing `GridSearchCV` / `RandomizedSearchCV` / Optuna outputs.
- Tuning strongly interacting pairs (`C` × `gamma`, `learning_rate` × `n_estimators`, `max_depth` × `min_samples_leaf`).
- Justifying final model selection with accuracy + variance + latency evidence.

### ❌ When NOT to Use
- Early exploration of whether **more data** is needed — use [Learning Curve](../03_Learning_Curve/README.md).
- Comparing **completely different model families** (e.g., LogReg vs. XGBoost vs. SVM) — use [Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md).

---

## 5. Common Mistakes & Debugging Tips

1. **Unfair CV Splits:** Always pass the **exact same `cv` splitter object** (with `random_state`) when comparing searches.
2. **Using `pivot()` with 3+ Hyperparameters:** If a third hyperparameter varies, `pivot()` throws a duplicate index error—use `pivot_table(..., aggfunc="mean")` or filter to a fixed slice first.
3. **Ignoring `std_test_score`:** Two configs with `0.881 ± 0.008` and `0.882 ± 0.060` are NOT equal—pick the stable one!
4. **Treating Hyperparameter Grid Scores as Final Test Accuracy:** Always confirm on a fresh holdout set.

---

## 6. Interview Q&A

**Q1: How do you read a diagonal bright band on an SVM `C` vs. `gamma` heatmap?**  
**A:** It indicates a strong **inverse interaction**: increasing `gamma` makes each support vector's influence narrower (higher complexity), so `C` can/should be kept moderate; decreasing `gamma` smooths the kernel, requiring a higher `C` to maintain tight margins.

**Q2: Your heatmap shows the highest accuracy (`0.985`) in the bottom-right corner (`C=100, gamma=0.1`). What should your next step be?**  
**A:** Expand the search grid further toward larger `C` and larger `gamma` (and check for overfitting via train vs. CV gap) to verify whether accuracy keeps climbing or begins dropping.

**Q3: How can you reduce "winner's curse" when comparing 100+ hyperparameter configurations?**  
**A:** Use **nested cross-validation** (outer loop measures unbiased generalization), prefer the **1-SE simpler config**, and always hold out an untouched test set.

---

## 7. Cross-References

- [README.md](./README.md) — Overview & executable examples
- [theory.md](./theory.md) — Bilevel optimization & Pareto dominance
- [04 Validation Curve](../04_Validation_Curve/README.md)
- [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)
