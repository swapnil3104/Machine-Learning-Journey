# 📘 Count Plot — Theory & Mathematical Foundations

![Count Plot](../../assets/08_count_plot.png)

## 1. Definition & Introduction

A **Count Plot** displays the empirical frequency distribution of a discrete or categorical random variable $C \in \{c_1, \dots, c_K\}$ using separated rectangular bars whose lengths are strictly proportional to category counts.

---

## 2. Why Count Plots Are Important

Categorical imbalance silently breaks naive ML evaluation and one-hot encoding pipelines. A quick count plot catches imbalance, rare-level overfitting risks, and inconsistent string labels before training begins.

---

## 3. Mathematical Explanation & Formulas

Empirical probability mass function (PMF):

$$\hat{P}(C = c_k) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}(C_i = c_k) = \frac{n_k}{n}$$

**Entropy** quantifies categorical balance (0 = completely constant; $\log_2 K$ = perfectly balanced):

$$H(C) = -\sum_{k=1}^{K} \hat{p}_k \log_2 \hat{p}_k$$

**Imbalance Ratio (IR):**

$$\mathrm{IR} = \frac{\max_k n_k}{\min_k n_k}$$

---

## 4. Assumptions & Limitations

1. **Zero baseline mandatory:** Bar lengths encode counts visually, so truncating the count axis distorts perceived ratios.
2. **Cardinality limit:** Becomes cluttered beyond ~15–20 categories (show Top-N + `"Other"`).
3. **Ignores `NaN` by default** in Seaborn unless filled explicitly (e.g., `fillna("Missing")`).

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Chi-square goodness-of-fit, contingency table counts | Ensure expected cell counts $\ge 5$ |
| **Machine Learning** | Class imbalance, rare-level grouping, split stratification | Use `StratifiedKFold`, `class_weight`, `min_frequency` in `OneHotEncoder` |

---

## 6. Advantages & Limitations

**Advantages:** Effortless one-liner; universally understood; catches typos & imbalance immediately.

**Limitations:** Unreadable for high-cardinality columns; hides missing values unless explicitly filled.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-08_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Single_Categorical-F7931E?style=for-the-badge)
- [Seaborn `countplot`](https://seaborn.pydata.org/generated/seaborn.countplot.html)
- [Pandas `value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html)
