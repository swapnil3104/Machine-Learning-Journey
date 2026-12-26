# 📊 Bar Chart — Aggregated Metric & Category Comparisons

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-09_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Categorical_%2B_Numeric-F7931E?style=for-the-badge)

**Compare aggregated numeric quantities (mean, median, sum, rate, model accuracy, or F1 score) across discrete categories with zero-baseline honesty and error bars.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Bar Chart Design Decision Flow](#2-️-bar-chart-design-decision-flow)
- [3. 📐 Aggregation & Error Bar Formulas](#3--aggregation-and-error-bar-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Bar Chart** maps discrete categories to rectangular bars whose **length strictly starts at zero** and equals an aggregated numeric value (mean, median, total revenue, conversion rate, or cross-validated ML score). Adding **error bars** (95% confidence interval or standard deviation) prevents over-interpreting tiny noisy differences.

![Bar Chart](../../assets/09_bar_chart.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Bar-length perception, mean vs. median, bootstrap CIs, truncated-axis distortion.
> - [`interpretation.md`](./interpretation.md) — Overlapping error bars, zero-baseline rules, sorting best practices.
> - [`bar_chart.ipynb`](./bar_chart.ipynb) — Runnable notebook comparing model scores & group metrics with CIs.

---

## 2. 🗺️ Bar Chart Design Decision Flow

```mermaid
flowchart LR
    A["Category + Numeric Metric"] --> B{"Long Category Names?"}
    B -->|"Yes"| C["Horizontal Bar Chart (barh)\nSorted Descending"]
    B -->|"No"| D["Vertical Bar Chart (bar)\nSorted or Ordinal"]
    C --> E["Start Axis at 0 +\nAdd Error Bars (95% CI / SD)"]
    D --> E
```

---

## 3. 📐 Aggregation & Error Bar Formulas

For category $g$ with observations $\{y_{g,1}, \dots, y_{g,n_g}\}$:

$$\bar{y}_g = \frac{1}{n_g} \sum_{i=1}^{n_g} y_{g,i}, \qquad \mathrm{SE}_g = \frac{s_g}{\sqrt{n_g}}$$

Approximate 95% confidence interval (mean bar chart):

$$\mathrm{CI}_{95\%} = \bar{y}_g \pm t_{0.975,\,n_g-1} \cdot \mathrm{SE}_g$$

*(Seaborn computes bootstrap 95% CIs by default via `errorbar=("ci", 95)`—valid even for non-normal data!)*

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 categorical variable + 1 aggregated numeric metric |
| **Baseline Rule** | MUST start numeric axis at `0` |
| **Error Bars** | `errorbar="sd"`, `"se"`, or `("ci", 95)` |
| **Best Companions** | [Count Plot](../08_Count_Plot/README.md), [F1 Score Comparison](../../02_Classification/05_F1_Score_Comparison/README.md), [Box Plot](../03_Box_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine

sns.set_theme(style="whitegrid")
wine = load_wine(as_frame=True)
df = wine.frame.copy()
df["class"] = df["target"].map(dict(enumerate(wine.target_names)))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

# Panel 1: Mean feature value with 95% bootstrap CI
sns.barplot(data=df, x="class", y="proline", hue="class", errorbar=("ci", 95), palette="Set2", legend=False, ax=axes[0])
axes[0].set_title("Mean Proline by Wine Class (95% CI)")
axes[0].set_ylabel("Mean Proline")

# Panel 2: Horizontal sorted bar chart of top correlations with target
corrs = wine.frame.corr()["target"].drop("target").abs().sort_values(ascending=True)
corrs.tail(7).plot(kind="barh", color="#3776AB", ax=axes[1])
axes[1].set_title("Top 7 Features by |Correlation| with Target")
axes[1].set_xlabel("Absolute Pearson r")

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Model Benchmark Leaderboard:** Comparing Logistic Regression, Random Forest, XGBoost, and SVM CV scores side by side.
- **Target Rate by Category (EDA):** Plotting churn rate or fraud rate per region/plan to confirm categorical feature signal.
- **Feature Importance Summary:** Horizontal sorted bar charts displaying top-15 SHAP/tree importances.

---

## 7. 💡 Interview Questions & Answers

**Q1. Why is truncating the Y-axis of a bar chart (e.g., starting at 0.85 instead of 0.0) considered misleading?**
> Humans decode bar charts visually by **bar length/area ratio**. Starting at 0.85 makes a model scoring `0.90` look **5× taller** than one scoring `0.86`, dramatically exaggerating a tiny 4-point gap.

**Q2. When should you plot the *median* instead of the *mean* in a bar chart?**
> Whenever the underlying metric is strongly **skewed or has extreme outliers** (e.g., house prices, salaries, latency). Pass `estimator="median"` in Seaborn.

---

## 8. ⚡ Quick Revision

- **Bar Chart = Category vs. Metric; Count Plot = Category vs. Frequency.**
- **Zero baseline is non-negotiable.**
- **Always add error bars** when comparing means/CV scores.
- **Hide hidden spread risk:** If group variance matters, switch to a [Box Plot](../03_Box_Plot/README.md) or [Violin Plot](../04_Violin_Plot/README.md).

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Count Plot](../08_Count_Plot/README.md) • [Box Plot](../03_Box_Plot/README.md) • [Histogram](../01_Histogram/README.md)
- **Model Comparison:** [F1 Score Comparison](../../02_Classification/05_F1_Score_Comparison/README.md) • [Feature Importance Plot](../../07_Feature_Importance_and_Explainability/01_Feature_Importance_Plot/README.md)
- **Official Docs:** [Seaborn `barplot`](https://seaborn.pydata.org/generated/seaborn.barplot.html) • [Matplotlib `bar`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.bar.html)
