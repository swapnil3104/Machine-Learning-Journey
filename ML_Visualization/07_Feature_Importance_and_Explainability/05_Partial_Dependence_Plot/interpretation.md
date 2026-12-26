# 🔎 Interpretation Guide: Partial Dependence Plot (PDP)

## 1. Step-by-Step Reading Guide

1. **Check the y-axis scale & units first:** Is a curve spanning `0.48` to `0.50` (tiny effect) or `0.10` to `0.90` (massive effect)? Never judge steepness without reading the y-axis range!
2. **Inspect the decile rug ticks along the x-axis:** Wide gaps between ticks mean sparse data—treat that segment of the curve as low-confidence extrapolation.
3. **Identify the curve geometry:** Monotonic rising/falling, step threshold, saturation plateau, or non-monotonic U-shape.
4. **Check 2D PDP contour shapes:**
   - Strictly horizontal or vertical parallel bands → one feature dominates, no interaction.
   - Straight diagonal parallel bands → purely additive effect.
   - Curved, wavy, or corner-hotspot contours → genuine **two-way interaction**.
5. **Verify against [ICE curves](../06_ICE_Plot/README.md):** Ensure the average curve truly represents individual instances rather than canceling opposing groups.

## 2. Pattern Catalog

| PDP Shape | Meaning | Action |
|---|---|---|
| **Steep monotonic slope** | Strong consistent directional driver | Validate sign against domain knowledge |
| **Flat line (near-zero y range)** | Either irrelevant feature OR canceling subgroups | Check Permutation Importance & ICE plot |
| **Plateau on right/left tail** | Saturation / tree boundary (no more splits) | Avoid extrapolating beyond observed support |
| **Sharp staircase steps** | Tree-based discrete split thresholds | Expected in shallow trees; smoother in HGBR/MLP |
| **U-shape / Inverted-U** | Optimal interior range | Capture with nonlinear models or polynomial terms |

## 3. Good vs. Bad Patterns

- **Good Pattern:** Smooth, domain-consistent curve supported by tightly spaced decile ticks across its active range, aligned with tight parallel ICE curves.
- **Bad Pattern:** Extrapolated flat or wild swing across an empty gap between the 90th and 99th percentile; or a suspiciously flat curve hiding opposing subpopulations.

## 4. When to Use / When NOT to Use

### ✅ When to Use
- Explaining average feature-response curves to business or regulatory stakeholders.
- Auditing monotonicity constraints in credit/insurance models.
- Visualizing two-feature interactions cleanly with 2D contour plots.

### ❌ When NOT to Use
- When features are strongly correlated (consider **ALE — Accumulated Local Effects** or **conditional SHAP** instead).
- When checking individual predictions (use **LIME**, **SHAP**, or **ICE**).
- Without checking ICE curves when strong interactions are suspected.

## 5. Common Mistakes & Debugging Tips

| Mistake | Why It Happens | How to Fix |
|---|---|---|
| **Exaggerating tiny y-axis changes** | Matplotlib auto-zooms the y-axis | Compare y-ranges across subplots or plot all features with shared scale |
| **Ignoring `percentiles` clipping** | One extreme outlier leaves 95% of data squashed on the left | Set `percentiles=(0.02, 0.98)` |
| **Trusting PDP for correlated pairs** | Generates impossible combinations (`age=5, income=$300k`) | Check correlation matrix; verify with ALE or SHAP |

## 6. Interview Q&A

**Q: Why is `ALE (Accumulated Local Effects)` sometimes preferred over PDP?**
> ALE computes differences in predictions over small local windows using the **conditional** data distribution rather than replacing a feature globally across all rows—so it avoids creating unrealistic feature combinations when predictors are correlated.

**Q: On a 2D PDP, how can you tell there is no interaction between two features?**
> The contours form **straight parallel lines** (diagonal if both matter additively, purely horizontal/vertical if only one matters).

## 7. Cross-References

- Always verify average PDP curves using [06. ICE Plot](../06_ICE_Plot/README.md).
- Inspect exact sample-level scatter with [04. SHAP Dependence Plot](../04_SHAP_Dependence_Plot/README.md).
- Rank which features to plot using [02. Permutation Importance](../02_Permutation_Importance/README.md).
