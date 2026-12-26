# 📊 Histogram — Distribution & Frequency Visualization

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-01_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Single_Numeric-F7931E?style=for-the-badge)

**Partition continuous numeric features into contiguous intervals (bins) to inspect shape, central tendency, spread, skewness, multimodality, gaps, and outliers before modeling.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ How a Histogram Guides ML Decisions](#2-️-how-a-histogram-guides-ml-decisions)
- [3. 📐 Core Formulas & Bin Selection Rules](#3--core-formulas--bin-selection-rules)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **histogram** groups observations of a single continuous (or discrete numeric) variable into equal-width, non-overlapping bins and draws a contiguous rectangle whose height represents the count, relative frequency, or probability density in each bin. Unlike a [Bar Chart](../09_Bar_Chart/README.md), there are **no gaps** between bins because the horizontal axis represents a continuous number line.

![Histogram](../../assets/01_histogram.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Formal definitions, mathematical foundations, statistical vs. ML interpretation, assumptions & limitations.
> - [`interpretation.md`](./interpretation.md) — Step-by-step reading guide, pattern catalog, good vs. bad visuals, common mistakes & debugging tips.
> - [`histogram.ipynb`](./histogram.ipynb) — Runnable Jupyter notebook with California Housing & synthetic experiments.

---

## 2. 🗺️ How a Histogram Guides ML Decisions

```mermaid
flowchart LR
    A["Raw Numeric Feature"] --> B["Plot Histogram\n(Check 2–3 bin rules)"]
    B --> C{"Observed Shape?"}
    C -->|"Symmetric / Bell"| D["StandardScaler\nLinear / Gaussian Models"]
    C -->|"Heavy Right/Left Skew"| E["log1p / Box-Cox / Yeo-Johnson\nCheck Tree Alternative"]
    C -->|"Bimodal / Multimodal"| F["Inspect Subgroup Split\nAdd Cluster/Segment Feature"]
    C -->|"Extreme Outliers / Spikes"| G["Audit Data Errors\nRobustScaler or Winsorize"]
    C -->|"Zero-Inflated Spike"| H["Add Binary Indicator Flag\n(x > 0)"]
```

---

## 3. 📐 Core Formulas & Bin Selection Rules

For a sample $x_1, x_2, \dots, x_n$ partitioned into $k$ contiguous bins $B_1, \dots, B_k$ of width $h$:

$$h = \frac{\max(x) - \min(x)}{k}, \qquad c_j = \sum_{i=1}^{n} \mathbf{1}(x_i \in B_j)$$

When plotted as a **density histogram** (area sums to 1):

$$\hat{f}(x) = \frac{c_j}{n \cdot h} \quad \text{for } x \in B_j, \qquad \sum_{j=1}^{k} \hat{f}(x_j) \cdot h = 1$$

| Bin Rule | Formula | Best Used When |
| :--- | :--- | :--- |
| **Sturges** | $k = \lceil \log_2 n + 1 \rceil$ | Small, roughly normal datasets ($n < 200$) |
| **Scott** | $h = \dfrac{3.49\,\hat{\sigma}}{n^{1/3}}$ | Smooth, near-Gaussian continuous data |
| **Freedman–Diaconis (FD)** | $h = \dfrac{2\,\mathrm{IQR}(x)}{n^{1/3}}$ | Skewed data or features with outliers (robust default) |
| **Square Root** | $k = \lceil \sqrt{n} \rceil$ | Quick exploratory check |

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 continuous numeric feature (or ordinal/integer with many unique values) |
| **X-Axis** | Feature value intervals (contiguous bins) |
| **Y-Axis** | Count (`stat="count"`), Probability (`stat="probability"`), or Density (`stat="density"`) |
| **Primary Insights** | Shape, skewness, kurtosis, multimodality, gaps, outliers, rounding/capping artifacts |
| **Key Hyperparameter** | Number of bins $k$ (or bin width $h$) |
| **Best Companions** | [KDE Plot](../02_KDE_Plot/README.md), [ECDF Plot](../11_ECDF_Plot/README.md), [Box Plot](../03_Box_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import fetch_california_housing

sns.set_theme(style="whitegrid", palette="muted")

# Load real-world ML dataset: California Housing (median income & house value)
housing = fetch_california_housing(as_frame=True).frame
income = housing["MedInc"].values

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Panel 1: Raw skewed feature with FD binning + KDE + mean/median
sns.histplot(income, bins="fd", kde=True, stat="density", color="#3776AB", alpha=0.55, ax=axes[0])
axes[0].axvline(np.mean(income), color="#E63946", linestyle="--", linewidth=2, label=f"Mean = {np.mean(income):.2f}")
axes[0].axvline(np.median(income), color="#2A9D8F", linestyle="-", linewidth=2, label=f"Median = {np.median(income):.2f}")
axes[0].set_title(f"Raw MedInc (skew = {stats.skew(income):.2f})")
axes[0].set_xlabel("Median Income (10k USD)")
axes[0].set_ylabel("Density")
axes[0].legend()

# Panel 2: Log-transformed feature showing symmetrization
log_income = np.log1p(income)
sns.histplot(log_income, bins="fd", kde=True, stat="density", color="#2A9D8F", alpha=0.55, ax=axes[1])
axes[1].axvline(np.mean(log_income), color="#E63946", linestyle="--", linewidth=2, label=f"Mean = {np.mean(log_income):.2f}")
axes[1].axvline(np.median(log_income), color="#264653", linestyle="-", linewidth=2, label=f"Median = {np.median(log_income):.2f}")
axes[1].set_title(f"log1p(MedInc) (skew = {stats.skew(log_income):.2f})")
axes[1].set_xlabel("log(1 + Median Income)")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Credit Risk & FinTech:** Detecting extreme right-skew in annual income and loan amount before applying `log1p` or `QuantileTransformer`.
- **Target Diagnostics in Regression:** Spotting capped targets (e.g., California Housing `MedHouseVal` hard-capped at `5.00001`), which distort RMSE and linear model slopes.
- **Data Quality & Leakage Checks:** Catching sentinel values (`-999`, `9999`), rounding spikes, or unexpected zero inflation.
- **Train vs. Test Drift Monitoring:** Comparing normalized (`stat="density"`) histograms of production inputs against training baselines.

---

## 7. 💡 Interview Questions & Answers

**Q1. What is the difference between a histogram and a bar chart?**
> A histogram displays the distribution of a **continuous numeric** variable using contiguous bins (no gaps) where bar area represents frequency or density. A bar chart compares **discrete categories** with gaps between bars, and bar order is arbitrary unless ordinal.

**Q2. How does choosing too few or too many bins affect interpretation?**
> Too few bins **oversmooth** (underfit) the distribution, hiding bimodality, gaps, and sharp spikes. Too many bins **undersmooth** (overfit) sampling noise, creating spiky artifacts that obscure the true shape. Always test Freedman–Diaconis (`bins="fd"`) and compare across at least two bin widths.

**Q3. When should you plot `stat="density"` instead of `stat="count"`?**
> Whenever comparing two groups of **different sample sizes** (e.g., imbalanced classes or train vs. validation splits), or when overlaying a theoretical PDF / KDE curve whose total area equals 1.

---

## 8. ⚡ Quick Revision

- **Area Formula (Density):** $\sum_j \hat{f}(x_j) \cdot h = 1$
- **Robust Bin Width:** Freedman–Diaconis $h = 2\,\mathrm{IQR}(x)/n^{1/3}$
- **Skewness Signal:** Right-skewed $\Rightarrow \text{Mean} > \text{Median}$; Left-skewed $\Rightarrow \text{Mean} < \text{Median}$.
- **Rule of Thumb:** Never rely on a single default `bins=10` histogram—overlay a KDE or check an [ECDF Plot](../11_ECDF_Plot/README.md) to verify.

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [KDE Plot](../02_KDE_Plot/README.md) • [Box Plot](../03_Box_Plot/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md) • [Count Plot](../08_Count_Plot/README.md)
- **Downstream Modeling:** [Residual Distribution](../../03_Regression/03_Residual_Distribution/README.md) • [Error Distribution](../../03_Regression/05_Error_Distribution/README.md)
- **Official Docs:** [Seaborn `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html) • [Matplotlib `hist`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.hist.html) • [NumPy `histogram_bin_edges`](https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html)
