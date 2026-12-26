# 📊 Residual Distribution Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #23](https://img.shields.io/badge/Graph-%2323-10B981?style=for-the-badge)
![Use: Normality Check](https://img.shields.io/badge/Use-Normality%20Check-7C3AED?style=for-the-badge)

> A **Residual Distribution Plot** displays a histogram and/or KDE curve of a regression model's residuals ($e_i = y_i - \hat{y}_i$), typically overlaid with a reference **Gaussian curve** $\mathcal{N}(0, \hat{\sigma}^2)$. It answers: *"Are my model's errors centered at zero, symmetric, unimodal, and free of heavy tails?"*

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Key Statistical Formulas](#-key-statistical-formulas)
- [Normality Tests Comparison](#-normality-tests-comparison)
- [Complete Python Implementation](#-complete-python-implementation)
- [Practical ML Example](#-practical-ml-example)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References & Documentation](#-cross-references--documentation)

---

## 🖼️ Visual Preview

![Residual Distribution](../../assets/23_residual_distribution.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./residual_distribution.ipynb)

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart LR
    A["Compute Residuals<br/>e = y - ŷ"] --> B["Plot Histogram + KDE<br/>+ Normal Fit Curve"]
    B --> C{"Check 3 Properties"}
    C -- "Mean ≠ 0" --> D["Systematic Bias<br/>Check intercept / shift"]
    C -- "Skewed or Bimodal" --> E["Missing feature /<br/>transform target"]
    C -- "Heavy Tails" --> F["Outliers present<br/>Try Huber / MAE loss"]
    C -- "Bell-shaped at 0" --> G["Verify tails with<br/>Q-Q Plot & Shapiro-Wilk"]
```

---

## 🧮 Key Statistical Formulas

Given residuals $e_1, \dots, e_n$ with sample mean $\bar{e}$ and standard deviation $s_e$:

$$
\text{Skewness } (g_1) = \frac{\frac{1}{n}\sum_{i=1}^{n}(e_i - \bar{e})^3}{\left(\frac{1}{n}\sum_{i=1}^{n}(e_i - \bar{e})^2\right)^{3/2}}
$$

$$
\text{Excess Kurtosis } (g_2) = \frac{\frac{1}{n}\sum_{i=1}^{n}(e_i - \bar{e})^4}{\left(\frac{1}{n}\sum_{i=1}^{n}(e_i - \bar{e})^2\right)^{2}} - 3
$$

For an ideal normal residual distribution:

$$
e_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2) \implies \bar{e} \approx 0, \quad g_1 \approx 0, \quad g_2 \approx 0
$$

---

## 📊 Normality Tests to Pair with This Plot

| Test | Function (`scipy.stats`) | Best Sample Size | Null Hypothesis ($H_0$) |
| :--- | :--- | :--- | :--- |
| **Shapiro–Wilk** | `shapiro(residuals)` | $n < 5{,}000$ | Residuals are normally distributed |
| **D'Agostino–Pearson** | `normaltest(residuals)` | $n \ge 20$ | Skewness = 0 and excess kurtosis = 0 |
| **Jarque–Bera** | `jarque_bera(residuals)` | Large $n$ (econometrics) | Sample skewness/kurtosis match normal |
| **Kolmogorov–Smirnov** | `kstest(z, 'norm')` | General | Empirical CDF matches $\mathcal{N}(0, 1)$ |

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=1000, n_features=12, noise=18.0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = Ridge(alpha=1.0).fit(X_train, y_train)
residuals = y_test - model.predict(X_test)

mu, sigma = residuals.mean(), residuals.std()
skew = stats.skew(residuals)
kurt = stats.kurtosis(residuals)
shapiro_stat, shapiro_p = stats.shapiro(residuals)

fig, ax = plt.subplots(figsize=(8.5, 5.2))
sns.histplot(residuals, bins=30, stat="density", kde=True, color="#6366F1", alpha=0.45, ax=ax, label="Residuals + KDE")

x_grid = np.linspace(residuals.min(), residuals.max(), 300)
ax.plot(x_grid, stats.norm.pdf(x_grid, mu, sigma), "r--", lw=2, label=f"Normal Fit N({mu:.2f}, {sigma:.2f}²)")
ax.axvline(0, color="black", linestyle=":", lw=1.8, label="Zero Error")
ax.axvline(mu, color="#10B981", linestyle="-", lw=1.5, label=f"Mean = {mu:.2f}")

ax.set_title(
    f"Residual Distribution\nSkew={skew:.2f} | Excess Kurtosis={kurt:.2f} | Shapiro p={shapiro_p:.3f}",
    fontweight="bold",
)
ax.set_xlabel("Residual (y - ŷ)")
ax.set_ylabel("Density")
ax.legend()
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

A pricing team builds a linear model on raw home sale prices. The **Residual Distribution** shows a pronounced **right skew** ($g_1 = +2.3$) with a long positive tail — the model badly under-predicts rare luxury estates, making 95% prediction intervals far too wide on the low end and dangerously narrow on the high end. Taking `log(price)` brings residual skewness down to `+0.08`, restoring symmetric bell-shaped errors and trustworthy prediction intervals.

---

## 🌍 Real-World Use Cases

- **Prediction Intervals:** Validating $\hat{y} \pm 1.96\,\hat{\sigma}$ actually achieves ~95% empirical coverage.
- **Hypothesis Testing:** Checking OLS normality before trusting $p$-values on small datasets.
- **Loss Function Selection:** Heavy tails (high kurtosis) signal you should switch from MSE to **Huber** or **MAE** loss.
- **Subpopulation Discovery:** A **bimodal** residual histogram strongly suggests a missing binary/categorical feature (e.g., weekday vs weekend, domestic vs international).

---

## 🎤 Interview Q&A

**Q1. Does linear regression require normally distributed *features* or normally distributed *residuals*?**  
Neither the features $X$ nor the raw target $y$ need to be normal! Classic linear regression inference only assumes that the **conditional error term / residuals** $\varepsilon \mid X$ are approximately normal — and even that is mainly required for exact small-sample $t$- and $F$-tests, not for unbiased estimation.

**Q2. What does a bimodal residual distribution usually indicate?**  
It typically means the data comes from **two distinct regimes or groups** that your model treats as one (for example, missing a categorical indicator like region, product tier, or shift).

---

## ⚡ Quick Revision

- **Plot:** Histogram + KDE of signed residuals $e_i = y_i - \hat{y}_i$ overlaid with $\mathcal{N}(\mu, \sigma^2)$.
- **Ideal look:** Centered at `0`, symmetric (`skew ≈ 0`), bell-shaped (`excess kurtosis ≈ 0`), unimodal.
- **Always pair with:** [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md) because tail deviations are easier to spot on a Q-Q line than in histogram bars.

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md) · [Error Distribution](../05_Error_Distribution/README.md) · [Residual Plot](../02_Residual_Plot/README.md) · [Histogram](../../01_Data_Exploration/01_Histogram/README.md)
- **Official Documentation:**
  - [Seaborn `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html)
  - [SciPy `stats.shapiro`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)
  - [SciPy `stats.normaltest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.normaltest.html)
