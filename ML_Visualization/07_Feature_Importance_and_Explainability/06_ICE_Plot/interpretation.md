# 🔎 Interpretation Guide: ICE Plot

## 1. Step-by-Step Reading Guide

1. **Start with the uncentered ICE plot:** Look at vertical spread to understand the full range of baseline predictions across observations.
2. **Switch to Centered ICE (`centered=True`):** Pinning all curves to `0` at the left edge makes **slope differences** pop out immediately.
3. **Assess parallelism vs. fan-out:**
   - Tight bundle of parallel lines → uniform global effect (PDP is trustworthy).
   - Fan-out or **X-shaped crossing** → strong feature interaction or distinct subgroups!
4. **Check individual outliers:** Single lines shooting sharply up or down at a specific threshold often indicate isolated decision-tree leaf artifacts.
5. **Follow up with a SHAP Dependence Plot** to discover *which* secondary feature separates the diverging lines.

## 2. Pattern Catalog

| ICE / c-ICE Pattern | Diagnosis | Next Step |
|---|---|---|
| **Tightly bundled parallel curves** | Pure additive effect; no strong interaction | Safe to summarize with 1D PDP |
| **Flat PDP + X-shaped crossing curves** | Canceling opposing subgroups | **Do NOT use PDP alone**; find interaction partner |
| **Wide fan-out in c-ICE** | Multiplicative or conditional interaction | Inspect 2D PDP or SHAP Dependence Plot |
| **Two distinct clusters of curves** | Binary/categorical subgroup effect | Stratify analysis by suspected grouping variable |
| **One line spikes wildly alone** | Possible tree overfit or rare outlier | Inspect that row's feature values |

## 3. Good vs. Bad Patterns

- **Good Pattern:** Subsampled semi-transparent curves (`alpha=0.25`) with a bold contrasting PDP mean line, inspected in both uncentered and centered (`centered=True`) modes.
- **Bad Pattern:** Plotting all 20,000 test rows at `alpha=1.0`, creating an opaque solid rectangle where neither trends nor the PDP line can be read.

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Every time you build a **1D PDP** — as a mandatory heterogeneity sanity check.
- Auditing whether a single global feature rule applies fairly across subgroups.
- Visually teaching interaction effects to technical and semi-technical teams.

### ❌ When NOT to Use
- As a standalone chart to identify *which* feature interacts with $x_j$ (pair with SHAP Dependence).
- For wide multi-feature overviews (only 1 feature per subplot).

## 5. Common Mistakes & Debugging Tips

| Mistake | Why It Happens | Fix |
|---|---|---|
| **Forgetting `subsample`** | Thousands of overlapping lines freeze plotting and hide structure | Set `subsample=50`–`150` with `random_state` |
| **Skipping `centered=True`** | Baseline vertical spread obscures slope divergence | Always inspect c-ICE beside uncentered ICE |
| **Missing PDP contrast** | ICE lines drown out the mean line | Use muted `ice_lines_kw` and bold high-contrast `pd_line_kw` |

## 6. Interview Q&A

**Q: When you see crossing curves in a centered ICE plot, what does that prove about the model?**
> It proves the model has learned a **non-additive interaction** involving that feature—its marginal effect changes magnitude or sign depending on the values of other features.

**Q: Can a linear regression model (with no interaction terms) ever show non-parallel ICE curves?**
> **No.** In a purely additive linear model $\hat{y} = \beta_0 + \beta_j x_j + \sum_{k \ne j} \beta_k x_k$, every ICE curve has the exact same slope $\beta_j$—they are strictly parallel (and collapse to a single line when centered!).

## 7. Cross-References

- Compare against the average curve in [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md).
- Identify the interacting feature using [04. SHAP Dependence Plot](../04_SHAP_Dependence_Plot/README.md).
- Inspect one specific observation with [07. LIME Explanation Visualization](../07_LIME_Explanation_Visualization/README.md).
