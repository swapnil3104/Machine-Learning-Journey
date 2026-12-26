# 🪜 ECDF Plot — Empirical Cumulative Distribution Function

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-11_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Single_Numeric_(%2B_Hue)-F7931E?style=for-the-badge)

**Plot the exact, bin-free proportion of observations $\le x$ so every percentile, median, IQR, and Kolmogorov–Smirnov drift gap can be read directly without tuning any hyperparameter.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ ECDF Reading & KS-Test Flow](#2-️-ecdf-reading--ks-test-flow)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

The **ECDF (Empirical Cumulative Distribution Function)** plot draws a monotonically non-decreasing step function rising from **0** to **1**. At any value $x$ on the horizontal axis, the height $\hat{F}_n(x)$ is the **exact fraction of observations less than or equal to $x$**. Unlike [Histograms](../01_Histogram/README.md) (bin choice) and [KDE Plots](../02_KDE_Plot/README.md) (bandwidth choice), the ECDF has **zero tuning parameters** and shows **every single data point honestly**.

![ECDF Plot](../../assets/11_ecdf_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Glivenko–Cantelli theorem, KS statistic, exact quantile inversion.
> - [`interpretation.md`](./interpretation.md) — Reading percentiles, steep vs. flat slopes, comparing train vs. test drift.
> - [`ecdf_plot.ipynb`](./ecdf_plot.ipynb) — Runnable notebook with Iris separation & two-sample KS drift test.

---

## 2. 🗺️ ECDF Reading & KS-Test Flow

```mermaid
flowchart LR
    A["Numeric Feature (1 or 2 Groups)"] --> B["Plot ECDF (0 to 1)"]
    B --> C["Read Horizontal Line at y = 0.5\nfor Exact Median"]
    B --> D["Read Vertical Gap Between\nTwo ECDFs = KS Statistic (D)"]
    D --> E{"Large D / Small p-value?"}
    E -->|"Yes"| F["Significant Shift / Class Separation!"]
    E -->|"No"| G["Distributions Closely Match"]
```

---

## 3. 📐 Core Formulas

Empirical Cumulative Distribution Function:

$$\hat{F}_n(x) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}(x_i \le x)$$

**Two-Sample Kolmogorov–Smirnov (KS) Statistic** (maximum vertical distance between two ECDFs—used directly for drift detection and binary classifier separation!):

$$D_{n,m} = \sup_{x} \bigl|\hat{F}_n(x) - \hat{G}_m(x)\bigr|$$

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 continuous numeric feature (+ optional `hue` groups) |
| **X-Axis** | Feature value $x$ |
| **Y-Axis** | Cumulative proportion $\hat{F}_n(x) \in [0, 1]$ |
| **Hyperparameters** | **None!** (No bins, no bandwidth) |
| **Best Companions** | [Histogram](../01_Histogram/README.md), [KDE Plot](../02_KDE_Plot/README.md), [Q-Q Plot](../12_QQ_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_iris

sns.set_theme(style="whitegrid")
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

plt.figure(figsize=(8.5, 4.8))
sns.ecdfplot(data=df, x="petal length (cm)", hue="species", linewidth=2.2, palette="Set2")
plt.axhline(0.5, color="gray", linestyle="--", linewidth=1.2, label="Median (y = 0.50)")
plt.axhline(0.95, color="lightgray", linestyle=":", linewidth=1.2, label="95th Percentile")
plt.title("ECDF of Iris Petal Length by Species")
plt.ylabel("Cumulative Proportion P(X ≤ x)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Quantitative KS test between versicolor and virginica
a = df.loc[df["species"] == "versicolor", "petal length (cm)"]
b = df.loc[df["species"] == "virginica", "petal length (cm)"]
ks_stat, p_val = stats.ks_2samp(a, b)
print(f"KS statistic (versicolor vs virginica): D = {ks_stat:.3f}, p = {p_val:.2e}")
```

---

## 6. 🌍 Real-World ML Use Cases

- **Production Data Drift Detection:** Visually and statistically comparing `train` vs. `prod` feature ECDFs via the KS statistic $D$.
- **SLA & Latency Thresholding:** Immediately answering *"What percentage of requests finish in under 200 ms?"* without binning errors.
- **Exact Error Tolerance Reading:** Plotting absolute regression error $|y - \hat{y}|$ as an ECDF to say *"90% of predictions are within \$15k."*

---

## 7. 💡 Interview Questions & Answers

**Q1. What is the single biggest advantage of an ECDF over a Histogram and KDE plot?**
> It is **completely parameter-free**—no bin widths or bandwidths to choose, no smoothing distortion, and every single observation is represented exactly.

**Q2. How do you spot the KS statistic visually on an overlaid ECDF plot?**
> It is literally the **largest vertical distance** between the two curves across the entire X-axis.

---

## 8. ⚡ Quick Revision

- **Zero hyperparameters** (unlike histograms & KDE).
- **Steep climb = high density (mode); Flat plateau = sparse gap.**
- **Read $y = 0.5$ → exact median; $y = 0.25, 0.75$ → exact IQR.**
- **Max vertical gap between two ECDFs = KS statistic $D$.**

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Histogram](../01_Histogram/README.md) • [KDE Plot](../02_KDE_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md)
- **Official Docs:** [Seaborn `ecdfplot`](https://seaborn.pydata.org/generated/seaborn.ecdfplot.html) • [SciPy `ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)
