# 🔍 ECDF Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Trace from bottom-left (0) to top-right (1):** Steep slopes mean dense clusters; flat horizontal steps mean empty gaps.
2. **Draw mental horizontal lines at 0.25, 0.50, 0.75** to read exact $Q_1$, median, and $Q_3$.
3. **Compare multiple curves horizontally** (shift left/right = location shift) **and vertically** (max gap = KS statistic).

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Nearly vertical jump at $x=0$** | Zero-inflated feature (height = % zeros) | Add binary indicator `x > 0` |
| **Sharp jump straight to 1.0 at max** | Right-censored / capped value | Flag cap during modeling |
| **Two smooth S-ramps separated by flat plateau** | Bimodal distribution | Check subgroup / cluster split |
| **Large vertical gap between Train & Prod ECDFs** | Covariate shift / data drift | Retrain or investigate upstream change |

---

## 3. Good vs. Bad Visual Patterns

| Good ECDF | Bad ECDF |
| :--- | :--- |
| Includes subtle reference lines at `y=0.5`, `y=0.95` | Bare axis without quantile guides |
| Distinct colors for 2–4 groups | 10 tangled overlapping curves |

---

## 4. When to Use / When NOT to Use

**Use when:** Comparing train vs. test/prod distributions; reading exact percentiles or error SLAs; wanting a bin-free view on small or huge datasets.

**Do NOT use when:** Communicating distribution shape quickly to non-technical stakeholders ([Histogram](../01_Histogram/README.md)); visually emphasizing two peaks ([KDE Plot](../02_KDE_Plot/README.md)); checking strict Gaussian tail fit ([Q-Q Plot](../12_QQ_Plot/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Confusing a steep slope (high density) with a flat line (low density / gap).
- **Mistake 2:** Reading tiny KS $p$-values on $n = 1{,}000{,}000$ rows as meaningful drift—always inspect the **effect size $D$** itself!

---

## 6. Interview Q&A

**Q1. On an ECDF of absolute regression errors $|y - \hat{y}|$, is a curve shifted to the left or right better?**
> Shifted **left** (steeper rise closer to 0) is better—it means a higher proportion of predictions have very small errors.

---

## 7. Cross-References

- [Histogram](../01_Histogram/README.md) • [KDE Plot](../02_KDE_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md)
