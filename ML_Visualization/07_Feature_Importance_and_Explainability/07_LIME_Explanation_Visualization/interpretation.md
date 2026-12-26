# 🔎 Interpretation Guide: LIME Explanation Visualization

## 1. Step-by-Step Reading Guide

1. **Check the predicted probability first:** Confirm *which class* the explanation is referencing (e.g., positive class `malignant` vs. `benign`).
2. **Verify local fidelity (`exp.score`):** Aim for high weighted $R^2$ (typically `> 0.70` for smooth tabular boundaries). If `exp.score < 0.50`, treat the explanation as unreliable!
3. **Read bar polarity:**
   - **Positive / green bars** push the prediction *toward* the target class (or higher regression value).
   - **Negative / red bars** push *away* from the target class (or lower regression value).
4. **Compare bar lengths:** Focus on the top 3–5 largest bars rather than tiny trailing weights near `0`.
5. **Inspect discretized rule boundaries:** Remember rules like `12.1 < radius <= 15.0` reflect quantile bins around the instance, **not** hard decision-tree splits in the original model!

## 2. Pattern Catalog

| LIME Pattern | Meaning | Action |
|---|---|---|
| **1–2 huge bars, high `exp.score`** | Clear, locally simple decision driver | Verify against domain rules |
| **Many tiny balanced bars** | Borderline instance near decision boundary ($p \approx 0.5$) | Inspect both competing classes |
| **Contradictory signs across seeds** | Instability from too few samples or bad `kernel_width` | Increase `num_samples` to `5000+`, fix `random_state` |
| **Very low `exp.score` ($< 0.4$)** | Highly curved/discontinuous local boundary | Cross-check with **SHAP waterfall/force plot** |

## 3. Good vs. Bad Patterns

- **Good Pattern:** High local fidelity (`exp.score`), stable top-3 features across multiple random seeds, and intuitive domain-aligned rules matching the model's probability.
- **Bad Pattern:** Dramatic diverging bars accompanied by `exp.score = 0.25` — the linear surrogate completely failed to mimic the black-box model.

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Explaining a **single prediction** to a customer, clinician, or reviewer.
- Auditing **NLP text** or **computer vision** models where SHAP is slow or less intuitive.
- Quick model-agnostic checks on arbitrary black-box APIs.

### ❌ When NOT to Use
- Summarizing **global model behavior** across the whole dataset (use Permutation Importance or SHAP Summary).
- Regulated settings requiring **mathematically guaranteed additive attributions** (prefer **SHAP**).
- Highly correlated tabular features without testing explanation stability across seeds.

## 5. Common Mistakes & Debugging Tips

| Mistake | Why It Happens | Fix |
|---|---|---|
| **Reading LIME bars as global importance** | LIME only reflects *one* instance's neighborhood | Never generalize one row to the full population |
| **Ignoring `exp.score`** | Plotting libraries don't display fidelity $R^2$ by default | Always print and report `exp.score` alongside the chart |
| **Running with tiny `num_samples`** | High Monte Carlo variance | Use `num_samples=5000` (or higher for wide tables) |
| **Forgetting `feature_names` / `class_names`** | Plot displays raw column indices `x_0, x_1` | Always pass human-readable labels to `LimeTabularExplainer` |

## 6. Interview Q&A

**Q: If you are auditing a model for legal/regulatory compliance, why might teams prefer TreeSHAP over LIME?**
> TreeSHAP is **deterministic**, **exact**, fast on tree ensembles, and mathematically guaranteed to satisfy Shapley's efficiency/consistency axioms. LIME is stochastic and sensitive to `kernel_width`, which can make audit reproducibility harder.

**Q: What do the interval labels like `mean_area > 780.0` mean in `LimeTabularExplainer`?**
> They come from LIME's **default quartile discretization** of continuous features so non-technical users get readable interval rules instead of raw linear regression slopes.

## 7. Cross-References

- Compare local explanations against [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md).
- Inspect global trends for LIME's top features using [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md) or [06. ICE Plot](../06_ICE_Plot/README.md).
