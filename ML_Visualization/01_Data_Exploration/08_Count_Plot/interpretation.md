# 🔍 Count Plot — Interpretation & Debugging Guide

## 1. Step-by-Step Reading Guide

1. **Check total sum of bars:** Compare against `len(df)` to see if `NaN` values were silently dropped.
2. **Check dominance ratio:** Is one category vastly taller than the others?
3. **Scan the right tail for tiny bars:** Rare categories with $n < 10$ cause overfitting or missing-category errors during CV splits.
4. **Check spelling/capitalization:** Look for near-duplicate labels (`"Male"` vs `"male"`).

---

## 2. Pattern Analysis Table

| Visual Pattern | Meaning | ML Action |
| :--- | :--- | :--- |
| **1 dominant bar (>95% of rows)** | Near-constant feature or severe class imbalance | Drop if feature; use PR-AUC / `class_weight` if target |
| **Evenly flat bars** | Uniform / balanced classes | Standard metrics & splits work smoothly |
| **Many tiny trailing bars** | High cardinality / long tail | Group rare levels with `OneHotEncoder(min_frequency=...)` |
| **Split bar pairs with `hue`** | Conditional class distribution shifts | Strong categorical predictor! |

---

## 3. Good vs. Bad Visual Patterns

| Good Count Plot | Bad Count Plot |
| :--- | :--- |
| Sorted descending by count | Alphabetical jagged bars |
| Horizontal bars for long text labels | Overlapping rotated vertical labels |
| Explicit `"Missing"` bar shown | Silently drops 30% `NaN` rows |

---

## 4. When to Use / When NOT to Use

**Use when:** Checking target class balance, categorical feature cardinality, or train/test split proportions.

**Do NOT use when:** Variable is continuous ([Histogram](../01_Histogram/README.md)); plotting means/scores instead of counts ([Bar Chart](../09_Bar_Chart/README.md)); 50+ unique categories without Top-N filtering.

---

## 5. Common Mistakes & Debugging Tips

- **Mistake 1:** Forgetting `df[col].fillna("Missing")` hides missingness bias.
- **Mistake 2:** Not using `order=` so ordinal levels (`"Low"`, `"High"`, `"Medium"`) appear scrambled.
- **Debug Tip:** Always run `df[col].value_counts(dropna=False)` alongside `sns.countplot`.

---

## 6. Interview Q&A

**Q1. Why is it dangerous to one-hot encode a rare category appearing only twice in training?**
> It creates a near-zero-variance sparse column prone to severe overfitting—and may never appear in validation/test splits. Group rare levels into `"Other"` or use regularized target encoding.

---

## 7. Cross-References

- [Bar Chart](../09_Bar_Chart/README.md) • [Histogram](../01_Histogram/README.md) • [Precision-Recall Curve](../../02_Classification/03_Precision_Recall_Curve/README.md)
