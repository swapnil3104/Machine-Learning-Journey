# 🔍 Interpretation: Learning Curve

## 1. Step-by-Step Reading Guide

1. **Check the orientation (Score vs. Error):** Confirm whether higher is better (Accuracy, $R^2$, F1) or lower is better (RMSE, Log-Loss) before reading!
2. **Look at the right edge (maximum $m$):** What is the CV score at the full available training size, and how far is it from your target/business goal?
3. **Measure the gap at maximum $m$:**
   - Tiny gap → variance is mostly solved.
   - Large gap → significant variance remains.
4. **Check the slope of the CV curve:**
   - Flat horizontal line → more data of the same kind will give negligible improvement.
   - Clearly still climbing (or falling for error) → additional data has real payoff.
5. **Inspect the shaded std bands:** Very wide bands at large $m$ indicate unstable splits or outlier sensitivity.
6. **Compare the two curves' trajectories:** Project forward mentally to see whether they will meet at an acceptable score.

---

## 2. Pattern Catalog

### A. Underfitting / High Bias
- **Visual cue:** Training and CV curves rapidly converge to a **low score (or high error)** and run parallel and flat.
- **Root cause:** Model too simple, too much regularization, or features lack predictive signal.
- **Fixes:** Try more expressive models, add polynomial/interaction features, reduce regularization, verify feature engineering.

### B. Overfitting / High Variance
- **Visual cue:** Training score stays very high (near 1.0) while CV score sits markedly lower with a **wide gap**, often still curving upward at max $m$.
- **Root cause:** Too many parameters/features relative to sample size $m$.
- **Fixes:** Gather more training samples, increase regularization, prune trees, reduce features, or use simpler models.

### C. Good Fit (Ideal)
- **Visual cue:** Both curves converge near a **high score** with a small gap and narrow std bands.
- **Root cause:** Model capacity matches dataset complexity and size.
- **Fixes:** Lock in architecture, check final test metrics and error slices.

### D. Noisy / Erratic Validation Curve
- **Visual cue:** CV curve bounces up and down with wide shaded regions across sample sizes.
- **Root cause:** Unshuffled ordered data, small dataset, or extreme class imbalance.
- **Fixes:** Use `StratifiedKFold(shuffle=True)`, increase number of folds, or repeat CV (`RepeatedStratifiedKFold`).

### E. Divergence / Inverted Curve (Anomaly)
- **Visual cue:** CV score sits *above* training score, or drops suddenly as $m$ increases.
- **Root cause:** Usually data ordering artifacts, severe outliers entering at larger $m$, or bug/leakage in preprocessing.
- **Fixes:** Audit data shuffling, outlier rows, and pipeline isolation.

---

## 3. Good vs. Bad Patterns

| Feature | ✅ Good Pattern | ❌ Bad Pattern |
|---|---|---|
| Final CV score | Meets or exceeds target threshold | Plateaus well below target |
| Train–CV gap | Narrow & shrinking | Wide & stubbornly flat |
| Std band | Tight around mean curve | Wide, overlapping error bars |
| Trajectory | Smooth monotonic convergence | Jagged drops with more data |

---

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Deciding whether to spend time/budget acquiring more labeled training data.
- Diagnosing bias vs. variance for non-iterative models (SVM, k-NN, Random Forest, Decision Trees).
- Comparing sample efficiency across two candidate model families.

### ❌ When NOT to Use
- For tuning a specific hyperparameter like `max_depth` or `alpha` — use a [Validation Curve](../04_Validation_Curve/README.md).
- For selecting the optimal epoch/early-stopping round — use [Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md).
- On massive multi-hour deep learning models without subsampling/extrapolating cleverly.

---

## 5. Common Mistakes & Debugging Tips

1. **Forgetting to Shuffle Sorted Data:** In `learning_curve`, if data is sorted by class label, the first 20% slice may contain only Class 0! Always use `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
2. **Data Leakage Outside Pipeline:** Fitting `StandardScaler` or `TfidfVectorizer` before `learning_curve()` artificially inflates CV scores. Always wrap preprocessing in `make_pipeline(...)`.
3. **Reading High-Bias Curves as "Need More Data":** If train score is 72% and CV score is 71%, collecting 10x more data gives ~72% — wasted effort!
4. **Too Few `train_sizes` Points:** Using only 3 points can hide curvature; use 8–10 points with `np.linspace(0.1, 1.0, 10)`.
5. **Confusing Metric Direction:** Negative scorers in scikit-learn (`neg_mean_squared_error`, `neg_log_loss`) are inverted so higher is better — remember to negate them when labeling axes as error!

---

## 6. Interview Q&A

**Q1: If a model has 98% train score and 82% CV score, and the CV curve is flat from $m=5000$ to $m=10000$, what should you do?**  
**A:** Since doubling the data didn't lift CV noticeably, more data of the same distribution probably has low ROI. Instead, focus on reducing variance via regularization, feature selection, simpler architectures, or better/more informative features.

**Q2: Why do both curves sometimes drop suddenly when a specific sample size is reached?**  
**A:** Often a distribution shift inside the dataset (unshuffled data), a batch of noisy/corrupted labels, or an optimizer convergence issue at that sample count.

**Q3: How can you speed up plotting a learning curve for a large dataset?**  
**A:** Use `n_jobs=-1` for parallel folds, use fewer folds (e.g. `cv=3`), cap the maximum subsample size, or use logarithmic spacing for `train_sizes`.

---

## 7. Cross-References

- [README.md](./README.md) — Overview & executable examples
- [theory.md](./theory.md) — Mathematical formulation & bias–variance link
- [04 Validation Curve](../04_Validation_Curve/README.md)
- [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)
