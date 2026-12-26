# 🔍 Q-Q Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Inspect the middle 80% first:** Does it hug the diagonal line tightly?
2. **Inspect the right tail (top-right corner):** Pulling UP = heavier/longer right tail; bending DOWN = truncated/short right tail.
3. **Inspect the left tail (bottom-left corner):** Pulling DOWN = heavier/longer left tail; bending UP = floor/short left tail.
4. **Look for flat horizontal shelves:** Repeated identical values (rounding, zero-inflation, censoring).

---

## 2. Pattern Analysis Table

| Visual Pattern | Distribution Diagnosis | ML Action |
| :--- | :--- | :--- |
| **Points hug straight diagonal** | Matches reference (Normal) | OLS/parametric intervals trustworthy |
| **Both ends bend UP (U-shape)** | Right-skewed | Apply `np.log1p` / Box-Cox |
| **Both ends bend DOWN (∩-shape)** | Left-skewed | Reflect & log, or `PowerTransformer` |
| **Left end DOWN, right end UP (S-shape)** | Heavy tails (outliers!) | Use Huber / MAE loss; inspect outliers |
| **Left end UP, right end DOWN** | Light tails (bounded/uniform) | Standardize cleanly; no outlier issue |
| **Flat horizontal shelf at top/bottom** | Capped/censored feature or target | Add capping flag |

---

## 3. Good vs. Bad Visual Patterns

| Good Q-Q Plot | Bad Q-Q Plot |
| :--- | :--- |
| Includes clear reference line (red dashed) | Points plotted without diagonal line |
| Standardized axis labels | Confuses empirical quantiles with raw indices |

---

## 4. When to Use / When NOT to Use

**Use when:** Checking residual normality; verifying `log1p`/Box-Cox transformation; diagnosing fat tails before choosing MSE vs. MAE/Huber loss.

**Do NOT use when:** Presenting simple distribution shape to non-technical stakeholders ([Histogram](../01_Histogram/README.md)); checking discrete categories ([Count Plot](../08_Count_Plot/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Assuming **features $X$** must be Normal for Linear Regression. Only the **residuals $\varepsilon$** need approximate normality for classical OLS inference!
- **Mistake 2:** Panicking over 2–3 noisy points at the extreme ends when $n = 30$. Even genuine Normal draws wiggle at the tails.

---

## 6. Interview Q&A

**Q1. If a Linear Regression model's residuals look perfectly Normal in a Q-Q plot, does that mean the model has low error?**
> **No.** A Q-Q plot only checks the *shape* of the residuals, not their magnitude. You must still check RMSE/MAE and a [Residual Plot](../../03_Regression/02_Residual_Plot/README.md) for zero bias and constant variance.

---

## 7. Cross-References

- [Histogram](../01_Histogram/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [Residual Distribution](../../03_Regression/03_Residual_Distribution/README.md)
