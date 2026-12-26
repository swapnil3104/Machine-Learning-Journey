# 📊 Count Plot — Categorical Frequencies & Class Imbalance

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-08_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Single_Categorical-F7931E?style=for-the-badge)

**Visualize exact observation counts per category—your first mandatory check for target class imbalance, rare categories, and encoding strategy.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Class Imbalance Decision Flow](#2-️-class-imbalance-decision-flow)
- [3. 📐 Imbalance Ratio Formula](#3--imbalance-ratio-formula)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Count Plot** is a specialized bar chart for a **categorical or discrete variable** where bar height directly equals the **number of observations** in each category (no Y-axis metric needed). Think of it as the categorical equivalent of a [Histogram](../01_Histogram/README.md).

![Count Plot](../../assets/08_count_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Empirical categorical probability, imbalance ratio, rare-category smoothing.
> - [`interpretation.md`](./interpretation.md) — Class imbalance thresholds, ordering, missing-label traps.
> - [`count_plot.ipynb`](./count_plot.ipynb) — Runnable notebook auditing Breast Cancer & categorical distributions.

---

## 2. 🗺️ Class Imbalance Decision Flow

```mermaid
flowchart LR
    A["Count Plot of Target (y)"] --> B{"Imbalance Ratio\n(Majority / Minority)"}
    B -->|"~1:1 to 2:1"| C["Balanced\nStandard split & Accuracy OK"]
    B -->|"3:1 to 10:1"| D["Moderate Imbalance\nStratifiedKFold + F1 / PR-AUC"]
    B -->|"> 10:1"| E["Severe Imbalance\nclass_weight / SMOTE / Threshold Tuning\nNever use Accuracy!"]
```

---

## 3. 📐 Imbalance Ratio Formula

For a categorical target with class counts $c_1, \dots, c_K$ and total $n = \sum_{k=1}^{K} c_k$:

$$\hat{p}_k = \frac{c_k}{n}, \qquad \mathrm{IR} = \frac{\max_k c_k}{\min_k c_k}$$

**Majority-class baseline accuracy** (what a dumb constant classifier achieves):

$$\mathrm{Acc}_{\text{baseline}} = \frac{\max_k c_k}{n}$$

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 categorical/discrete feature (+ optional `hue`) |
| **X-Axis / Y-Axis** | Categories vs. exact row counts (use horizontal for long names) |
| **Key Check** | Class imbalance ratio, rare levels ($<1\%$), typos/case duplicates (`"Yes"` vs `"yes"`) |
| **Best Companions** | [Bar Chart](../09_Bar_Chart/README.md), [Histogram](../01_Histogram/README.md), [Confusion Matrix](../../02_Classification/01_Confusion_Matrix/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

sns.set_theme(style="whitegrid")
cancer = load_breast_cancer(as_frame=True)
df = cancer.frame.copy()
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})

plt.figure(figsize=(7, 4.5))
order = df["diagnosis"].value_counts().index
ax = sns.countplot(data=df, x="diagnosis", hue="diagnosis", order=order, palette={"Benign": "#2A9D8F", "Malignant": "#E63946"}, legend=False)

# Annotate exact counts and percentages
total = len(df)
for p in ax.patches:
    count = int(p.get_height())
    ax.annotate(f"{count} ({count/total:.1%})", (p.get_x() + p.get_width()/2, count),
                ha="center", va="bottom", fontsize=11, fontweight="bold", xytext=(0, 4), textcoords="offset points")

ax.set_title("Breast Cancer Target Class Distribution")
ax.set_ylabel("Count")
ax.set_ylim(0, max(df["diagnosis"].value_counts()) * 1.15)
plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Fraud, Churn & Medical Screening:** Immediately revealing 99:1 or 90:10 class imbalance so you switch from Accuracy to PR-AUC / F1 / Recall.
- **Data Cleaning:** Spotting inconsistent category labels (`"USA"`, `"usa"`, `"U.S.A."`) or unexpected missing string placeholders (`"unknown"`, `"N/A"`).
- **Encoding Choice:** Identifying high-cardinality rare levels ($< 20$ rows) that should be grouped into `"Other"` before one-hot encoding.

---

## 7. 💡 Interview Questions & Answers

**Q1. What is the difference between a Count Plot and a Bar Chart?**
> A **Count Plot** automatically counts the number of rows per category (univariate frequency). A **Bar Chart** plots a pre-computed or aggregated numeric metric (mean, sum, F1 score, revenue) per category.

**Q2. If your target count plot shows 95% Class 0 and 5% Class 1, what three changes should you make immediately?**
> (1) Use **stratified splitting** (`stratify=y`), (2) replace Accuracy with **PR-AUC, F1, or Recall@K**, and (3) address imbalance via `class_weight="balanced"`, threshold tuning, or resampling (train fold only!).

---

## 8. ⚡ Quick Revision

- **Count Plot = `value_counts()` visualized.**
- **Always annotate counts AND percentages.**
- **Always sort bars by frequency** (unless categories are naturally ordinal like Low/Med/High).
- **Always start the count axis at zero.**

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Bar Chart](../09_Bar_Chart/README.md) • [Histogram](../01_Histogram/README.md)
- **Imbalanced Classification:** [Precision-Recall Curve](../../02_Classification/03_Precision_Recall_Curve/README.md) • [Confusion Matrix](../../02_Classification/01_Confusion_Matrix/README.md)
- **Official Docs:** [Seaborn `countplot`](https://seaborn.pydata.org/generated/seaborn.countplot.html) • [Pandas `value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html)
