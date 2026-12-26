# 🔎 Interpretation Guide: Permutation Importance

## 1. Step-by-Step Reading Guide

1. **Locate the $x = 0$ vertical line:** Everything overlapping or to the left of `0` adds no measurable generalization gain for this model.
2. **Check the top features (rightmost boxes):** Quantify *how much* performance drops—e.g., a `0.35` drop in $R^2$ is massive; `0.002` may be practically negligible.
3. **Inspect box widths / whiskers:** Narrow boxes imply stable reliance; wide boxes indicate small validation size or high variance (increase `n_repeats`).
4. **Compare Train vs. Validation plots:** Huge train permutation importance paired with near-zero validation importance is a textbook signature of **overfitting**.
5. **Cross-check correlations:** Before deleting features near `0`, check if they are highly correlated with other features near `0`.

## 2. Pattern Catalog

| Visual Pattern | Interpretation | Next Action |
|---|---|---|
| **Box strictly $> 0$, narrow IQR** | Strong, reliable predictive feature | Retain; inspect direction with SHAP/PDP |
| **Box centered near $0$** | Model does not rely on this feature for generalization | Candidate for pruning (check collinearity first) |
| **Slightly negative median** | Shuffling randomly improved the metric on this sample | Treat as zero importance; irrelevant feature |
| **Very wide box spanning negative and positive** | High uncertainty (small sample or few repeats) | Increase `n_repeats` or use cross-validated permutation |
| **All features unexpectedly near $0$** | Severe collinearity OR underperforming baseline model | Inspect correlation clusters and baseline metric |

## 3. Good vs. Bad Patterns

- **Good Pattern:** Clear separation between core predictors (strictly above `0` with tight IQRs) and noise features clustered around `0`.
- **Bad Pattern:** Running `permutation_importance` on `X_train` with an overfitted tree—noise features look spuriously important just like MDI.

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Final feature importance ranking across **any** trained model.
- Comparing feature sets with mixed data types (binary, categorical, continuous).
- Auditing whether a model overfits specific features (`train` vs. `test` comparison).

### ❌ When NOT to Use
- When features have extreme multicollinearity and you need individual attribution (cluster correlated features first, or use conditional permutation / SHAP).
- When evaluating a model whose baseline score is barely better than random guessing.
- When you need local explanations for a single customer/patient prediction.

## 5. Common Mistakes & Debugging Tips

| Mistake | Why It Happens | Fix |
|---|---|---|
| **Computing on `X_train`** | Overfitted models memorize training columns | Always pass held-out `X_val` / `X_test` |
| **Forgetting `n_repeats`** | Single shuffle produces noisy rankings | Use `n_repeats=10` to `30` |
| **Wrong metric polarity** | Passing a loss without negating it | In `sklearn`, always use higher-is-better (`neg_root_mean_squared_error`, `roc_auc`, `r2`) |
| **Dropping correlated pairs blindly** | Both appear low because each masks the other | Keep one representative from each correlated cluster (e.g., Ward linkage clustering on Spearman $|\rho|$) |

## 6. Interview Q&A

**Q: Why might a feature have high MDI on train but zero permutation importance on test?**
> The model split heavily on it to memorize training noise (common with high-cardinality continuous features), so it does not generalize to unseen data.

**Q: How do you fix correlated feature distortion in permutation importance?**
> Cluster highly correlated features using hierarchical clustering (e.g., Spearman correlation distance), keep one representative per cluster (or permute entire clusters together), and re-evaluate.

## 7. Cross-References

- Compare directly with [01. Feature Importance Plot (MDI)](../01_Feature_Importance_Plot/README.md).
- Understand *positive vs. negative* impact using [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md).
- Visualize marginal response curves with [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md).
