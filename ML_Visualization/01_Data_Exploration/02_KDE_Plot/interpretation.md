# 🔍 KDE Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Inspect sample size first:** Verify $n$ is large enough (typically $n \ge 50$) so the smooth curve isn't just interpolating noise.
2. **Check `common_norm`:** When `hue` is used, confirm whether curves are normalized independently (`common_norm=False`) or weighted by class size (`common_norm=True`).
3. **Locate peaks & overlap:** How many modes exist? Where do class curves intersect?
4. **Check physical boundaries:** Are tails extending below 0 for strictly positive quantities? If so, note boundary bleed.
5. **Verify bandwidth:** Ensure `bw_adjust` is neither jagged (too small) nor flattening obvious modes (too large).

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Implication |
| :--- | :--- | :--- |
| **Two distinct separated class curves** | Minimal overlap in $p(x \mid y)$ | Single feature already has high predictive signal |
| **Nearly identical overlaid curves** | Feature distribution doesn't shift with class | Low univariate signal (may still help via interactions) |
| **Single curve with two peaks** | Mixture of two latent subpopulations | Look for a missing categorical feature or regime |
| **Long thin tail extending far right** | Extreme positive skew / rare large values | Apply `log1p` or check for outliers |
| **Tail crosses $x < 0$ for positive data** | Gaussian kernel boundary artifact | Set `cut=0` or transform with `log1p` before plotting |

---

## 3. Good vs. Bad Visual Patterns

| Good KDE | Bad KDE |
| :--- | :--- |
| Uses `common_norm=False` for imbalanced classes | Minority class looks flat because area is weighted by count |
| Includes `fill=True, alpha=0.3` for readable overlap | Solid opaque fills completely hiding curves behind |
| Uses `cut=0` for bounded variables like probabilities | Suggests impossible values (e.g., probability = 1.18) |
| Notes `bw_adjust` when changed from default | Default bandwidth blurs tight bimodal spike |

---

## 4. When to Use / When NOT to Use

**Use a KDE Plot when:** Comparing 2–4 continuous distributions on one axis; checking multimodality cleanly; inspecting predicted score separation.

**Do NOT use a KDE Plot when:** Data is discrete/categorical ([Count Plot](../08_Count_Plot/README.md)); checking hard censoring walls ([Histogram](../01_Histogram/README.md)); sample size is tiny ($n < 20$); comparing 5+ groups side by side ([Box Plot](../03_Box_Plot/README.md) or [Violin Plot](../04_Violin_Plot/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1: Reading Y-axis height as a percentage.** Density can exceed 1.0!
- **Mistake 2: Using KDE on discrete integer counts.** It creates wavy bumps between integers; use a histogram or count plot.
- **Mistake 3: Forgetting `common_norm=False`.** On a 95%/5% imbalanced dataset, `common_norm=True` flattens the minority class curve.
- **Debug Tip:** Overlay `sns.rugplot()` underneath small-sample KDEs to instantly see where real data points live vs. smooth extrapolation.

---

## 6. Interview Q&A

**Q1. What happens to a KDE plot if you triple `bw_adjust`?**
> Each kernel becomes 3× wider, increasing **bias** and decreasing **variance**. Sharp peaks flatten out and distinct bimodal peaks can merge into a single unimodal hump.

**Q2. How does a KDE plot relate to the Bayesian decision boundary?**
> Where two equal-prior class-conditional KDEs $p(x \mid y=0)$ and $p(x \mid y=1)$ intersect marks the optimal 1D Bayes threshold. The overlapping area beneath the minimum of the two curves directly approximates the irreducible error rate.

---

## 7. Cross-References

- [Histogram](../01_Histogram/README.md) • [Violin Plot](../04_Violin_Plot/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md)
