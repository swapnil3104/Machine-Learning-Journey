# 📘 Box Plot — Theory & Mathematical Foundations

![Box Plot](../../assets/03_box_plot.png)

## 1. Definition & Introduction

A **Box Plot** (Box-and-Whisker Plot), popularized by John Tukey in *Exploratory Data Analysis* (1977), is a standardized, non-parametric visualization based on **order statistics** (quantiles) rather than moments (mean and variance).

---

## 2. Why Box Plots Are Important

Means and standard deviations have a **breakdown point of 0%**—a single corrupted observation ($10^9$) can push both arbitrarily far from the bulk of the data. Quartiles and the IQR have a **breakdown point of 25%–50%**, making box plots one of the most reliable tools for comparing distributions contaminated with outliers.

---

## 3. What Information It Represents

| Component | Quantile / Meaning |
| :--- | :--- |
| **Median line ($Q_2$)** | Robust measure of central tendency (50th percentile) |
| **Box height ($\mathrm{IQR}$)** | Robust spread containing the middle 50% of observations |
| **Median position inside box** | Skewness indicator (closer to $Q_1$ $\Rightarrow$ right skew) |
| **Whisker lengths** | Tail reach within non-outlier bounds |
| **Outlier markers** | Individual points beyond Tukey fences |

---

## 4. X-Axis, Y-Axis & Terminology

- **Categorical Axis (X for vertical, Y for horizontal):** Group labels or feature names.
- **Numeric Axis:** Continuous measurement scale.
- **Hinges / Box Edges:** Lower ($Q_1$) and upper ($Q_3$) quartiles.
- **Whiskers:** Solid lines extending from box edges to the furthest *observed* points inside the fences.
- **Fliers:** Plotted points exceeding the fences.
- **Notch (optional):** Approximate 95% confidence interval around the median: $\text{Median} \pm 1.57 \cdot \mathrm{IQR} / \sqrt{n}$.

---

## 5. Mathematical Explanation & Formulas

Let $x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}$ be sorted observations:

$$\mathrm{IQR} = Q_3 - Q_1$$

$$F_{\text{low}} = Q_1 - k \cdot \mathrm{IQR}, \qquad F_{\text{high}} = Q_3 + k \cdot \mathrm{IQR}$$

- Standard outlier fence: $k = 1.5$
- Extreme outlier ("far out") fence: $k = 3.0$

Exact whisker endpoints:

$$W_{\text{low}} = \min\{x_i : x_i \ge F_{\text{low}}\}, \qquad W_{\text{high}} = \max\{x_i : x_i \le F_{\text{high}}\}$$

---

## 6. Assumptions & Limitations

1. Makes **no normality assumption**—works on arbitrary distributions.
2. **Symmetric fence limitation:** On strongly right-skewed data (income, insurance claims), $1.5 \times \mathrm{IQR}$ flags many valid tail points as outliers.
3. **Blind to density shape:** Cannot distinguish unimodal, bimodal, or uniform distributions inside the box.
4. **Hides sample size:** A group of $n=5$ and $n=50{,}000$ produce the same visual box width unless scaled or annotated.

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Typical Decision |
| :--- | :--- | :--- |
| **Statistics** | Robust comparison of medians & dispersion across experimental groups | Non-parametric tests (Kruskal–Wallis, Mann–Whitney $U$) |
| **Machine Learning** | Outlier diagnostics, feature scaling selection, CV fold stability | Choose `RobustScaler`, clipping/winsorizing, or outlier-tolerant tree models |

---

## 8. Advantages & Limitations

**Advantages:** Extremely compact (compare 10–20 groups cleanly); resistant to extreme outliers; directly flags candidate anomalies; standardized visual language.

**Limitations:** Hides multimodality and gaps; obscures sample size; Tukey fences over-flag valid skewed tails.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-03_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Numeric_(%2B_Groups)
- [Seaborn `boxplot`](https://seaborn.pydata.org/generated/seaborn.boxplot.html)
- [Matplotlib `boxplot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html)
