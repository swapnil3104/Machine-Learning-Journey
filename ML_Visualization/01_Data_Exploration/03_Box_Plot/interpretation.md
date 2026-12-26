# 🔍 Box Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Check medians across groups:** Are the center lines clearly separated or aligned?
2. **Compare box heights (IQRs):** Which group has higher variability?
3. **Inspect asymmetry:** Is the median off-center inside the box, or is one whisker much longer?
4. **Count and examine fliers:** Are outliers scattered randomly, stacked on one side, or clustered at a sentinel value?
5. **Check raw counts / shape:** Overlay a stripplot (small $n$) or verify with a [Violin Plot](../04_Violin_Plot/README.md).

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **Box collapsed into a flat line** | Near-constant feature or heavy zero-inflation | Check variance threshold; consider binary indicator |
| **Long upper whisker + many upper fliers** | Strong right skew | Apply `np.log1p` before checking outliers again |
| **Non-overlapping boxes across classes** | Strong class separation | High-value discriminative feature |
| **One extreme flier squashes entire plot** | Extreme anomaly or sentinel code (`99999`) | Inspect raw row; fix data error or use log scale |
| **Similar medians, wildly different IQRs** | Variance difference (heteroscedasticity across groups) | May violate ANOVA / homoscedasticity assumptions |

---

## 3. Good vs. Bad Visual Patterns

| Good Box Plot | Bad Box Plot |
| :--- | :--- |
| Horizontal orientation when category names are long | Rotated/overlapping vertical category labels |
| Annotates group counts or pairs with `stripplot` | Compares $n=4$ vs. $n=4000$ without indicating size |
| Uses `showfliers=False` *only* when raw points are overlaid | Silently hides real outliers with no overlay |

---

## 4. When to Use / When NOT to Use

**Use a Box Plot when:** Comparing 3–20 groups quickly; auditing candidate outliers; comparing cross-validation model score stability.

**Do NOT use a Box Plot when:** Detecting bimodality is critical ([Violin Plot](../04_Violin_Plot/README.md)); checking exact quantiles ([ECDF Plot](../11_ECDF_Plot/README.md)); single-feature deep shape check ([Histogram](../01_Histogram/README.md) + [KDE Plot](../02_KDE_Plot/README.md)).

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1: Assuming whiskers always equal Min and Max.** By default in Seaborn/Matplotlib, whiskers stop at the last point inside $1.5 \times \mathrm{IQR}$.
- **Mistake 2: Dropping every flier blindly.** Always verify domain validity and transform skewed features *first*.
- **Mistake 3: Comparing unscaled features in one box plot.** Putting `age` (0–100) and `salary` (0–500,000) on one Y-axis makes `age` look like zero variance.

---

## 6. Interview Q&A

**Q1. If a feature is skewed right, how do you know from a box plot alone?**
> The median line sits closer to $Q_1$ (bottom of the box), the upper half of the box ($Q_3 - Q_2$) is taller than the lower half ($Q_2 - Q_1$), the upper whisker is longer, and outliers concentrate above the upper whisker.

**Q2. How does `RobustScaler` relate to a Box Plot?**
> `RobustScaler` transforms $x$ using the exact two statistics drawn by a box plot: $x_{\text{scaled}} = (x - Q_2) / (Q_3 - Q_1)$, making it resilient to the fliers that distort `StandardScaler`.

---

## 7. Cross-References

- [Violin Plot](../04_Violin_Plot/README.md) • [Histogram](../01_Histogram/README.md) • [KDE Plot](../02_KDE_Plot/README.md) • [CV Score Plot](../../04_Model_Training_and_Optimization/06_Cross_Validation_Score_Plot/README.md)
