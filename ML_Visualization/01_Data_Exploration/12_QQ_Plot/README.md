# 📐 Q-Q Plot — Quantile–Quantile Normality & Tail Diagnostics

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-12_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Single_Numeric_vs_Theoretical-F7931E?style=for-the-badge)

**Compare exact sample quantiles against theoretical distribution quantiles (usually Standard Normal) to diagnose skewness, heavy tails, and light tails far more sharply than a histogram.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Q-Q Shape Diagnostic Flow](#2-️-q-q-shape-diagnostic-flow)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Q-Q (Quantile–Quantile) Plot** sorts your sample observations and plots them on the Y-axis against the expected quantiles of a reference theoretical distribution (typically $\mathcal{N}(0, 1)$) on the X-axis. **If the data truly follows that distribution, all points fall along the straight diagonal reference line.** Systematic bends instantly reveal skewness or tail heaviness.

![Q-Q Plot](../../assets/12_qq_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Order statistics, plotting positions, Shapiro–Wilk pairing, tail geometry.
> - [`interpretation.md`](./interpretation.md) — S-curves, U-curves, inverted-U curves, residual diagnostics.
> - [`qq_plot.ipynb`](./qq_plot.ipynb) — Runnable notebook comparing Normal, Right-Skewed, Heavy-Tailed, and Light-Tailed data.

---

## 2. 🗺️ Q-Q Shape Diagnostic Flow

```mermaid
flowchart LR
    A["Plot Sample vs. Normal Quantiles"] --> B{"Deviation from\n45° Line?"}
    B -->|"Tight Straight Line"| C["Consistent with Normal!\nOLS / Parametric Tests Valid"]
    B -->|"Curved Up (U-Shape)"| D["Right-Skewed\nApply log1p / Box-Cox"]
    B -->|"Curved Down (∩-Shape)"| E["Left-Skewed\nReflect + Transform"]
    B -->|"S-Shape (Both Ends Pull Away)"| F["Heavy Tails (High Kurtosis)\nUse Huber / MAE Loss"]
    B -->|"Flat Ends Inside Line"| G["Light Tails (Uniform / Bounded)"]
```

---

## 3. 📐 Core Formulas

For sorted sample values $x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}$, compute plotting position $p_i$ (e.g., Filliben or Hazen approximation):

$$p_i = \frac{i - 0.5}{n}$$

Plot the pairs:

$$\bigl(F^{-1}(p_i),\;\; x_{(i)}\bigr)$$

where $F^{-1} = \Phi^{-1}$ is the inverse CDF (quantile function) of the Standard Normal distribution $\mathcal{N}(0, 1)$.

If $X \sim \mathcal{N}(\mu, \sigma^2)$, the points lie along the straight line:

$$x_{(i)} \approx \mu + \sigma \cdot \Phi^{-1}(p_i)$$

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 continuous numeric variable (feature or model residuals) |
| **X-Axis** | Theoretical quantiles $F^{-1}(p_i)$ |
| **Y-Axis** | Ordered sample quantiles $x_{(i)}$ |
| **Reference Line** | Straight line matching target distribution (slope = $\sigma$, intercept = $\mu$) |
| **Best Companions** | [Residual Distribution](../../03_Regression/03_Residual_Distribution/README.md), [Histogram](../01_Histogram/README.md), [ECDF Plot](../11_ECDF_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)

datasets = {
    "Normal N(0, 1)": rng.normal(0, 1, 500),
    "Right-Skewed (Log-Normal)": rng.lognormal(0, 0.7, 500),
    "Heavy-Tailed (Student-t, df=3)": rng.standard_t(3, 500),
    "Light-Tailed (Uniform)": rng.uniform(-2, 2, 500),
}

fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
for ax, (name, data) in zip(axes.flat, datasets.items()):
    stats.probplot(data, dist="norm", plot=ax)
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.get_lines()[0].set_color("#3776AB")
    ax.get_lines()[0].set_alpha(0.65)
    ax.get_lines()[1].set_color("#E63946")
    ax.get_lines()[1].set_linewidth(2)

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Linear Regression Residual Diagnostics:** Confirming residuals are approximately Normal so confidence intervals, $p$-values, and prediction intervals are trustworthy.
- **Validating `log1p` / Box-Cox Transforms:** Comparing a feature's Q-Q plot before and after `PowerTransformer` to verify symmetrization.
- **Financial Risk & Tail Modeling:** Detecting fat tails (Student-$t$) where Gaussian VaR/MSE severely underestimates extreme losses.

---

## 7. 💡 Interview Questions & Answers

**Q1. On a Normal Q-Q plot, what does it mean if the left tail bends *down* below the line and the right tail bends *up* above the line (an S-shape)?**
> **Heavy tails (leptokurtic / high kurtosis).** Extreme values occur much more often than a Normal distribution predicts—consider Huber loss, MAE, or Student-$t$ modeling instead of ordinary least squares.

**Q2. Why is a Q-Q plot often preferred over a Shapiro–Wilk $p$-value on large datasets?**
> On large datasets ($n > 5{,}000$), Shapiro–Wilk rejects normality for trivially tiny, practically meaningless deviations ($p < 0.001$). A Q-Q plot lets you judge *where* and *how severely* the data departs from normality.

---

## 8. ⚡ Quick Revision

- **Straight line = matches reference distribution.**
- **U-shape (both ends up) = right-skewed; ∩-shape (both ends down) = left-skewed.**
- **S-shape (left down, right up) = heavy tails (outliers!).**
- **Inverted-S (left up, right down) = light tails (bounded/uniform).**

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Histogram](../01_Histogram/README.md) • [ECDF Plot](../11_ECDF_Plot/README.md) • [KDE Plot](../02_KDE_Plot/README.md)
- **Regression Diagnostics:** [Residual Distribution](../../03_Regression/03_Residual_Distribution/README.md) • [Residual Plot](../../03_Regression/02_Residual_Plot/README.md)
- **Official Docs:** [SciPy `stats.probplot`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.probplot.html) • [Statsmodels `qqplot`](https://www.statsmodels.org/stable/generated/statsmodels.graphics.gofplots.qqplot.html)
