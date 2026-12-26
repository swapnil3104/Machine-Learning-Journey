# 📈 KDE Plot — Kernel Density Estimation

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-02_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Single_Numeric_(%2B_Hue)-F7931E?style=for-the-badge)

**Estimate a smooth, continuous probability density function directly from data—without arbitrary bin edges—to reveal multimodality, skewness, and class overlap.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ KDE Bandwidth & Decision Flow](#2-️-kde-bandwidth--decision-flow)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Kernel Density Estimate (KDE) plot** places a small, smooth bump (a *kernel function*, typically Gaussian) centered at every data point and sums them up to form a continuous probability density curve whose total area equals **1**. Compared to a [Histogram](../01_Histogram/README.md), KDE eliminates jagged bin-edge artifacts and makes **overlaying multiple classes** effortless.

![KDE Plot](../../assets/02_kde_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Kernel functions, bandwidth derivations, Silverman's rule, boundary bias.
> - [`interpretation.md`](./interpretation.md) — Reading overlap, bandwidth tuning, spotting multimodal splits.
> - [`kde_plot.ipynb`](./kde_plot.ipynb) — Runnable notebook with Iris class separability & bandwidth sweep.

---

## 2. 🗺️ KDE Bandwidth & Decision Flow

```mermaid
flowchart LR
    A["Continuous Feature + Optional Class"] --> B["Compute KDE with Silverman Bandwidth"]
    B --> C{"Check Bandwidth Fit"}
    C -->|"Spiky / Noisy"| D["Increase bw_adjust\n(e.g., 1.2 – 2.0)"]
    C -->|"Flat / Blurred Peaks"| E["Decrease bw_adjust\n(e.g., 0.4 – 0.8)"]
    C -->|"Balanced Smooth Curve"| F{"Class Overlap?"}
    F -->|"Well-Separated Peaks"| G["Strong Discriminative Feature"]
    F -->|"Heavy Overlap"| H["Combine with Other Features / Interactions"]
```

---

## 3. 📐 Core Formulas

For i.i.d. observations $x_1, \dots, x_n$, kernel $K(\cdot)$, and smoothing bandwidth $h > 0$:

$$\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)$$

The most common kernel is the **Gaussian kernel**:

$$K(u) = \frac{1}{\sqrt{2\pi}} \exp\!\left(-\frac{u^2}{2}\right)$$

**Silverman's Rule of Thumb** for automatic Gaussian bandwidth selection:

$$h_{\text{Silverman}} = 0.9 \cdot \min\!\left(\hat{\sigma},\; \frac{\mathrm{IQR}(x)}{1.34}\right) \cdot n^{-1/5}$$

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 continuous numeric feature (or 2D joint density contour) |
| **X-Axis** | Continuous feature value |
| **Y-Axis** | Estimated probability density $\hat{f}_h(x)$ (can exceed 1.0!) |
| **Total Area** | Always integrates to $\int_{-\infty}^{\infty} \hat{f}_h(x)\,dx = 1$ |
| **Key Hyperparameter** | Bandwidth $h$ (`bw_adjust` in Seaborn) |
| **Best Companions** | [Histogram](../01_Histogram/README.md), [Violin Plot](../04_Violin_Plot/README.md), [ECDF Plot](../11_ECDF_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set_theme(style="whitegrid")
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

# Panel 1: Overlaid class-conditional KDEs (discriminative feature)
sns.kdeplot(
    data=df,
    x="petal length (cm)",
    hue="species",
    fill=True,
    alpha=0.35,
    common_norm=False,
    linewidth=2,
    ax=axes[0],
)
axes[0].set_title("Class-Conditional KDE: Petal Length")

# Panel 2: Bandwidth sensitivity comparison
for bw, color in [(0.3, "#E63946"), (1.0, "#3776AB"), (2.5, "#2A9D8F")]:
    sns.kdeplot(
        data=df,
        x="petal length (cm)",
        bw_adjust=bw,
        linewidth=2,
        label=f"bw_adjust={bw}",
        color=color,
        ax=axes[1],
    )
axes[1].set_title("Bandwidth Bias–Variance Tradeoff")
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Feature Discriminability Screening:** Overlay KDEs of `y=0` vs. `y=1` to instantly see which features separate classes cleanly.
- **Covariate Shift / Data Drift Monitoring:** Plot `train` vs. `production` feature KDEs side by side after deployment.
- **Score Distribution Diagnostics:** Inspect predicted probability distributions from classifiers to locate bimodal separation near 0 and 1.
- **Generative Modeling & Anomaly Detection:** `sklearn.neighbors.KernelDensity` directly flags low-density regions as anomalies.

---

## 7. 💡 Interview Questions & Answers

**Q1. Can a KDE plot's Y-axis value exceed 1.0?**
> **Yes.** The Y-axis is probability **density**, not probability. What must equal 1.0 is the **area under the curve** ($\int \hat{f}(x)\,dx = 1$). If a feature has values tightly clustered in $[0.1, 0.2]$ (width 0.1), the peak density must be around 10 to integrate to 1.

**Q2. Why can a KDE plot appear to show negative values for a strictly non-negative feature like Age or Price?**
> Because symmetric kernels (like Gaussian) bleed probability mass past hard boundaries ($x = 0$). Use `cut=0` in Seaborn to clip display at data extrema, or apply a log transform before estimating density.

---

## 8. ⚡ Quick Revision

- **Core Formula:** $\hat{f}_h(x) = \frac{1}{nh} \sum_{i=1}^n K\!\left(\frac{x - x_i}{h}\right)$
- **Bandwidth Role:** Small $h$ = high variance (spiky); Large $h$ = high bias (oversmoothed).
- **Area = 1:** Y-axis is density, NOT probability.
- **Multiple Classes:** Always set `common_norm=False` to compare class shapes fairly when classes are imbalanced.

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Histogram](../01_Histogram/README.md) • [Violin Plot](../04_Violin_Plot/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [Q-Q Plot](../12_QQ_Plot/README.md)
- **Official Docs:** [Seaborn `kdeplot`](https://seaborn.pydata.org/generated/seaborn.kdeplot.html) • [SciPy `gaussian_kde`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html) • [Scikit-learn `KernelDensity`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html)
