# 🎻 Violin Plot — Combined Quartiles & Density Profiles

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-04_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Numeric_%2B_Categorical-F7931E?style=for-the-badge)

**Fuse the robust quartile summary of a box plot with the full mirrored density curve of a KDE plot so multimodality and skewness are never hidden.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ When to Choose Violin vs. Box vs. KDE](#2-️-when-to-choose-violin-vs-box-vs-kde)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Violin Plot** places a miniature [Box Plot](../03_Box_Plot/README.md) (median and IQR) inside a symmetrical, mirrored [KDE Plot](../02_KDE_Plot/README.md) for every category. The wider the violin at a given value, the denser the observations there. When comparing two binary subgroups per category, `split=True` turns each half of the violin into one subgroup for ultra-compact comparison.

![Violin Plot](../../assets/04_violin_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Density mirroring, normalization options (`area`, `count`, `width`), KDE assumptions.
> - [`interpretation.md`](./interpretation.md) — Reading bulges, narrow necks, split violins, small-sample pitfalls.
> - [`violin_plot.ipynb`](./violin_plot.ipynb) — Runnable notebook with Wine & Breast Cancer datasets.

---

## 2. 🗺️ When to Choose Violin vs. Box vs. KDE

```mermaid
flowchart TD
    A["Compare Numeric Feature Across Groups"] --> B{"How Many Groups?"}
    B -->|"2–3 Groups"| C["KDE Plot\n(Direct curve overlap)"]
    B -->|"3–8 Groups"| D{"Suspect Bimodality\nor Skew?"}
    D -->|"Yes"| E["Violin Plot\n(Box + Full Density)"]
    D -->|"No / Quick Scan"| F["Box Plot\n(Compact Outliers)"]
    B -->|"9+ Groups"| F
```

---

## 3. 📐 Core Formulas

Each side of a violin plots the scaled group-conditional kernel density estimate:

$$\hat{f}_{g}(y) = \frac{1}{n_g h_g} \sum_{i \in g} K\!\left(\frac{y - y_i}{h_g}\right)$$

The horizontal half-width $w_g(y)$ at vertical coordinate $y$ is proportional to $\hat{f}_g(y)$, normalized according to `density_norm`:
- **`"area"` (default):** Every violin has equal total area $\int w_g(y)\,dy = C$.
- **`"count"`:** Violin area scales proportionally to sample size $n_g$.
- **`"width"`:** Every violin shares the same maximum width $\max_y w_g(y) = W$.

Inside the violin, the inner quartile bar marks $[Q_1, Q_3]$ and the central dot/line marks $Q_2$ (median).

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 continuous numeric variable + 1 categorical grouping variable (+ optional binary `hue`) |
| **Categorical Axis** | Groups / classes |
| **Numeric Axis** | Feature values |
| **Width Encoding** | Local probability density $\hat{f}_g(y)$ |
| **Inner Markers** | `inner="box"`, `"quartile"`, `"point"`, or `"stick"` |
| **Best Companions** | [Box Plot](../03_Box_Plot/README.md), [KDE Plot](../02_KDE_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_wine

sns.set_theme(style="whitegrid")
wine = load_wine(as_frame=True)
df = wine.frame.copy()
df["class"] = df["target"].map(dict(enumerate(wine.target_names)))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Panel 1: Standard violin plot with inner quartile lines
sns.violinplot(
    data=df, x="class", y="flavanoids", hue="class",
    inner="quartile", palette="Set2", legend=False, cut=0, ax=axes[0],
)
axes[0].set_title("Violin Plot: Flavanoids by Wine Class")

# Panel 2: Split violin comparing binary target across feature quantiles
cancer = load_breast_cancer(as_frame=True)
cdf = cancer.frame.copy()
cdf["diagnosis"] = cdf["target"].map({0: "Malignant", 1: "Benign"})
cdf["size_bin"] = cdf["mean radius"].apply(lambda v: "Small (<14)" if v < 14 else "Large (>=14)")

sns.violinplot(
    data=cdf, x="size_bin", y="mean texture", hue="diagnosis",
    split=True, inner="quartile", palette={"Malignant": "#E63946", "Benign": "#2A9D8F"},
    cut=0, ax=axes[1],
)
axes[1].set_title("Split Violin: Texture by Size & Diagnosis")

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Feature Discriminability Across Multi-Class Targets:** Instantly see whether class distributions separate cleanly *and* whether any single class contains hidden sub-clusters.
- **Subgroup Fairness / Error Auditing:** Compare prediction errors or probability scores across demographic or geographic groups (`split=True` for ground truth 0 vs. 1).
- **Model Residual Shapes by Segment:** Check if residuals are bimodal or skewed inside specific product tiers or regions.

---

## 7. 💡 Interview Questions & Answers

**Q1. When is a Violin Plot strictly better than a Box Plot?**
> When distributions are **multimodal** (multiple peaks), strongly non-normal, or when you want to see where data actually concentrates inside the IQR—information a box plot completely discards.

**Q2. What does `split=True` require in Seaborn?**
> It requires a `hue` variable with **exact binary cardinality** (2 levels), placing one group's density on the left half and the other on the right half of each violin.

---

## 8. ⚡ Quick Revision

- **Violin = Box Plot + Mirrored KDE.**
- **Bulges = modes / high density; Pinch/neck = sparse region.**
- **Imbalanced groups:** Use `density_norm="count"` when you want size differences visible; `"area"` when comparing shapes fairly.
- **Avoid on tiny samples ($n < 20$ per group):** Use `inner="stick"` or a stripplot instead.

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Box Plot](../03_Box_Plot/README.md) • [KDE Plot](../02_KDE_Plot/README.md) • [Histogram](../01_Histogram/README.md)
- **Official Docs:** [Seaborn `violinplot`](https://seaborn.pydata.org/generated/seaborn.violinplot.html) • [Matplotlib `violinplot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.violinplot.html)
