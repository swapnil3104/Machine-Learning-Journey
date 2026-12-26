# 🔍 Lift and Gain Charts — Interpretation Guide

## 1. Step-by-Step Reading Guide

1. **Locate your budget cutoff on the x-axis** (e.g., top 20% of customers).
2. **Read the Cumulative Gain curve vertically** to see what % of all positives are captured at that budget.
3. **Check the Lift chart at the same cutoff** to express performance relative to random outreach (`e.g., 3.2× Lift`).
4. **Check decile monotonicity:** In a healthy model, non-cumulative decile lift drops smoothly from `D1` down to `D10`.
5. **Find the elbow / plateau** where the Gain curve flattens toward the top-right—targeting past that point wastes budget.

---

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
| :--- | :--- | :--- |
| **Steep initial Gain curve, high `D1` Lift** | Strong top-of-funnel ranking | Deploy immediately for top-$k$ targeting. |
| **Gain curve hugs $y = x$, Lift stays near `1.0`** | Random / uninformative model | Improve features or revisit target definition. |
| **Non-monotonic decile bars (e.g., `D3 > D2`)** | Small sample noise or overfitting | Check CV stability or increase test split size. |
| **Lift drops below `1.0` in top deciles** | Inverted score / wrong positive class index | Verify `predict_proba[:, 1]` targets the intended event. |

---

## 3. Good vs. Bad Patterns

- **Good Pattern:** Steep concave Gain curve arching well above the diagonal, high `D1`–`D2` Lift, and strictly decreasing decile response rates.
- **Bad Pattern:** Flat Lift around `1.0` across deciles, or jagged decile reversals indicating unstable ranking.

---

## 4. When to Use / When NOT to Use

**Use Lift and Gain Charts when:**
- Presenting ML value to marketing, sales, product, or operations leadership.
- Deciding how large a targeting campaign or manual review queue should be.

**Do NOT use them alone when:**
- You need exact dollar probabilities for expected-value pricing (add [Calibration Curve](../07_Calibration_Curve/README.md)).
- Every instance *must* receive a hard yes/no decision with no budget cap (use [Precision vs Recall](../04_Precision_vs_Recall/README.md) and [Confusion Matrix](../01_Confusion_Matrix/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Sorting ascending instead of descending:** Produces a curve *below* the random baseline (`Lift < 1`). Always sort `ascending=False`.
- **Confusing Cumulative Lift with Decile Lift:** Always label clearly whether a bar/curve shows *top $p\%$ cumulatively* or *only within the $p$-th bucket*.
- **Ignoring the maximum possible Lift ($1/\pi$):** A `2.0×` Lift sounds modest on paper, but if positive prevalence is `50%`, **`2.0×` is literally the theoretical maximum (perfect model)!**

---

## 6. Interview Q&A

**Q1: If a dataset has 40% positives, can a model achieve 4× Lift?**
> No! Maximum theoretical Lift is $1 / \pi = 1 / 0.40 = \mathbf{2.5\times}$. Any claim of `4×` Lift on a 40% positive dataset indicates a calculation bug.

**Q2: How do you convert a Cumulative Gain chart into a Profit Curve?**
> Multiply captured positives by revenue-per-positive ($R$) and subtract contact cost ($C$) times number of contacted records at each percentile, then pick the percentile maximizing total net profit.

---

## 7. Cross-References

- [Lift and Gain Charts Guide](./README.md) • [Theory](./theory.md)
- [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)
- [ROC Curve](../02_ROC_Curve/README.md)
- [Calibration Curve](../07_Calibration_Curve/README.md)
