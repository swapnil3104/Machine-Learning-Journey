# 🔎 Interpretation Guide: SHAP Dependence Plot

## 1. Step-by-Step Reading Guide

1. **Check the overall trend shape:** Is it monotonic increasing, decreasing, U-shaped, step-wise, or flat with a sharp threshold?
2. **Locate where the curve crosses $\phi_j = 0$:** That crossover value marks the transition from negative to positive model contribution.
3. **Inspect sample density along the x-axis:** Trust densely populated regions; treat sparse outer tails cautiously.
4. **Look vertically at a single $x_j$ value:**
   - Tight cluster → pure main effect (little interaction).
   - Wide vertical spread with **random colors** → interacting with a *different* feature (try changing `color=`).
   - Wide vertical spread with **clean red/blue stratification** → strong two-way interaction with the coloring feature!
5. **Check slope inversion:** Does the red trend slope upward while the blue trend slopes downward? That is a classic **crossing interaction**.

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
|---|---|---|
| **Tight upward diagonal** | Pure positive linear effect | Keep; easy to explain |
| **Flat then sudden step jump** | Tree split threshold / nonlinear regime | Verify domain threshold validity |
| **U-shape / inverted U** | Optimal middle range (non-monotonic) | Flag for business rules; linear models would miss this |
| **Clean vertical red vs. blue bands** | Strong 2-way interaction with coloring feature | Inspect `shap_interaction_values` or add interaction term |
| **Wide vertical spread, mixed colors** | Interaction with a *third* unplotted feature | Try plotting against other top features |

## 3. Good vs. Bad Patterns

- **Good Pattern:** Clear, smooth or domain-meaningful curve supported by dense data points, with any vertical spread cleanly explained by a meaningful interacting feature.
- **Bad Pattern:** Wild jagged saw-tooth oscillations over small intervals of $x_j$ — a clear sign of **overfitting** (trees memorizing noise).

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Drilling into any top or mixed-color feature identified in the [SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md).
- Discovering exact decision thresholds or nonlinear saturation points.
- Searching for strong two-way interactions to engineer into simpler models.

### ❌ When NOT to Use
- Initial global ranking across 100 features (start with Summary or Permutation Importance first).
- Explaining a single individual prediction in isolation.
- When you specifically need pure population-averaged predictions in target units (use [PDP](../05_Partial_Dependence_Plot/README.md)).

## 5. Common Mistakes & Debugging Tips

| Mistake | Why It Happens | Fix |
|---|---|---|
| **Ignoring outliers on the x-axis** | One row with `AveOccup = 1000` squashes 99% of points | Clip display window (`ax.set_xlim(...)` or `xmax=`) |
| **Assuming no color gradient = no interaction** | Auto-color picks only one heuristic partner | Manually test top 3–5 other features as color |
| **Over-interpreting sparse tail bends** | 2–3 noisy samples determine the far right edge | Overlay a histogram/rug plot and ignore low-density bins |

## 6. Interview Q&A

**Q: On a SHAP dependence plot, vertical spread is huge but the colors are randomly mixed. What does that mean?**
> Feature $j$ interacts strongly with **some feature other than the one currently used for coloring**. Manually cycle the color feature or compute the full `shap_interaction_values` matrix to locate the true partner.

**Q: What does it mean if a curve flattens completely at high values of $x_j$?**
> **Saturation / diminishing returns:** Beyond that threshold, the model stops changing its prediction based on feature $j$ (common in tree models where no further splits occur in the upper tail).

## 7. Cross-References

- Start with [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md) to pick which features to plot.
- Cross-check heterogeneity with [06. ICE Plot](../06_ICE_Plot/README.md).
- Compare averaged curve against [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md).
