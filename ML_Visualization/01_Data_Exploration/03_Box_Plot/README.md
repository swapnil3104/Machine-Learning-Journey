# 📦 Box Plot — Five-Number Summary & Outlier Detection

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-03_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Numeric_(%2B_Groups)-F7931E?style=for-the-badge)

**Summarize center, spread, skewness, and extreme outliers in one ultra-compact visual built on robust quartiles and the Interquartile Range (IQR).**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Tukey Outlier Decision Flow](#2-️-tukey-outlier-decision-flow)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Box Plot** (or Box-and-Whisker Plot, introduced by John Tukey) displays the **five-number summary** of a numeric variable: minimum non-outlier, first quartile ($Q_1$), median ($Q_2$), third quartile ($Q_3$), and maximum non-outlier, plus individual markers for candidate **outliers**. It excels at comparing **many groups side by side** without visual clutter.

![Box Plot](../../assets/03_box_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Tukey fences, robust statistics, breakdown point, why mean/std fail.
> - [`interpretation.md`](./interpretation.md) — Reading skew, outlier types, hidden bimodality warning.
> - [`box_plot.ipynb`](./box_plot.ipynb) — Runnable notebook comparing Wine classes & CV fold stability.

---

## 2. 🗺️ Tukey Outlier Decision Flow

```mermaid
flowchart LR
    A["Numeric Feature"] --> B["Compute Q1, Median, Q3\nand IQR = Q3 - Q1"]
    B --> C["Set Fences:\nQ1 - 1.5*IQR to Q3 + 1.5*IQR"]
    C --> D{"Points Outside Fences?"}
    D -->|"No"| E["Clean Compact Distribution"]
    D -->|"Yes"| F{"Inspect Domain Meaning"}
    F -->|"Data Entry / Sensor Error"| G["Fix or Replace with NaN"]
    F -->|"Real Heavy-Tailed Values"| H["Keep + Use RobustScaler /\nlog1p / Tree Models"]
```

---

## 3. 📐 Core Formulas

$$\mathrm{IQR} = Q_3 - Q_1$$

**Tukey Outlier Fences** (standard $1.5 \times \mathrm{IQR}$ rule):

$$\text{Lower Fence} = Q_1 - 1.5 \times \mathrm{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \times \mathrm{IQR}$$

Whiskers extend to the **most extreme actual observations** still inside the fences (NOT necessarily to the fence values themselves).

For a perfectly Normal distribution, $Q_1, Q_3 = \mu \pm 0.6745\sigma$, $\mathrm{IQR} \approx 1.349\sigma$, and the Tukey fences lie at $\mu \pm 2.698\sigma$—meaning about **0.7%** of truly Normal points naturally appear as "outliers."

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 numeric variable, optionally grouped by 1–2 categorical variables |
| **Box Edges** | $Q_1$ (25th percentile) to $Q_3$ (75th percentile) — middle 50% of data |
| **Center Line** | Median ($Q_2$, 50th percentile) |
| **Whiskers** | Most extreme points within $[Q_1 - 1.5\,\mathrm{IQR},\; Q_3 + 1.5\,\mathrm{IQR}]$ |
| **Flier Dots** | Observations outside the whiskers (candidate outliers) |
| **Best Companions** | [Violin Plot](../04_Violin_Plot/README.md), [Histogram](../01_Histogram/README.md), [CV Score Plot](../../04_Model_Training_and_Optimization/06_Cross_Validation_Score_Plot/README.md) |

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

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Panel 1: Comparing a feature across classes
sns.boxplot(data=df, x="class", y="proline", hue="class", palette="Set2", legend=False, ax=axes[0])
axes[0].set_title("Proline Distribution by Wine Class")
axes[0].set_ylabel("Proline Concentration")

# Panel 2: Adding jittered stripplot to expose sample size & hidden clusters
sns.boxplot(data=df, x="class", y="malic_acid", hue="class", palette="Pastel1", legend=False, showfliers=False, ax=axes[1])
sns.stripplot(data=df, x="class", y="malic_acid", color="#264653", alpha=0.55, size=4, jitter=True, ax=axes[1])
axes[1].set_title("Malic Acid: Box Plot + Raw Points")
axes[1].set_ylabel("Malic Acid")

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Outlier Screening Before Linear/Neural Modeling:** Identifying features where a few huge values would dominate MSE loss or `StandardScaler`.
- **Cross-Validation Model Stability:** Comparing fold accuracy/RMSE distributions across 5 models side by side.
- **Class Separation Check:** Quickly ranking which numeric features have non-overlapping IQRs across classes.
- **A/B Testing & Latency Monitoring:** Checking median and 75th-percentile shifts in response times across experiments.

---

## 7. 💡 Interview Questions & Answers

**Q1. What major pattern can a Box Plot completely hide?**
> **Bimodality (multiple peaks).** A U-shaped bimodal dataset and a flat uniform dataset can produce the exact same box plot. Always pair with a [Violin Plot](../04_Violin_Plot/README.md) or [Histogram](../01_Histogram/README.md) when checking distribution shape.

**Q2. Should you automatically delete every point flagged beyond the whiskers?**
> **No.** First investigate whether it is a data/sensor error or a genuine rare event (e.g., fraud, VIP customer, extreme claim). Furthermore, in skewed distributions, the $1.5 \times \mathrm{IQR}$ rule flags many valid upper-tail points.

---

## 8. ⚡ Quick Revision

- **IQR:** $Q_3 - Q_1$ (middle 50% spread; robust to outliers)
- **Fences:** $Q_1 - 1.5\,\mathrm{IQR}$ and $Q_3 + 1.5\,\mathrm{IQR}$
- **Key Limitation:** Hides bimodality and sample size $n$.
- **Best Upgrade:** Overlay a `stripplot` or switch to a [Violin Plot](../04_Violin_Plot/README.md).

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Violin Plot](../04_Violin_Plot/README.md) • [Histogram](../01_Histogram/README.md) • [KDE Plot](../02_KDE_Plot/README.md)
- **Model Evaluation:** [Cross-Validation Score Plot](../../04_Model_Training_and_Optimization/06_Cross_Validation_Score_Plot/README.md)
- **Official Docs:** [Seaborn `boxplot`](https://seaborn.pydata.org/generated/seaborn.boxplot.html) • [Matplotlib `boxplot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html)
