# 📏 Regression Line Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #26](https://img.shields.io/badge/Graph-%2326-10B981?style=for-the-badge)
![Use: Trend & Inference](https://img.shields.io/badge/Use-Trend%20%26%20Inference-0D9488?style=for-the-badge)

> A **Regression Line Plot** overlays a fitted model curve ($\hat{y} = \hat{f}(x)$) onto a raw **scatter plot** of a predictor $x$ versus the target $y$, almost always accompanied by a **95% confidence band** around the mean trend (and optionally a wider **prediction band** for individual observations).

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Key Formulas](#-key-formulas)
- [Confidence Interval vs Prediction Interval](#-confidence-interval-vs-prediction-interval)
- [Complete Python Implementation](#-complete-python-implementation)
- [Practical ML Example](#-practical-ml-example)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References & Documentation](#-cross-references--documentation)

---

## 🖼️ Visual Preview

![Regression Line Plot](../../assets/26_regression_line_plot.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./regression_line_plot.ipynb)

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart LR
    A["Plot Raw Scatter<br/>(x vs y)"] --> B["Fit OLS / Polynomial /<br/>LOWESS Curve"]
    B --> C["Add 95% Confidence Band<br/>(and optional Prediction Band)"]
    C --> D{"Does the line<br/>match the data?"}
    D -- "Yes, smooth & unbiased" --> E["Interpret Slope, Intercept<br/>& Effect Size"]
    D -- "Curves away" --> F["Try Polynomial / Spline /<br/>Log transform"]
    D -- "1 extreme point pulls line" --> G["Check High-Leverage Outlier<br/>Use Huber / Robust fit"]
```

---

## 🧮 Key Formulas

Simple Linear Regression (Ordinary Least Squares):

$$
\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x
$$

$$
\hat{\beta}_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}, \qquad
\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}
$$

**95% Confidence Interval (CI) for the mean response** at $x_0$:

$$
\hat{y}_0 \pm t_{n-2,\,0.975} \cdot s \sqrt{\frac{1}{n} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{n}(x_i - \bar{x})^2}}
$$

**95% Prediction Interval (PI) for a new single observation** at $x_0$:

$$
\hat{y}_0 \pm t_{n-2,\,0.975} \cdot s \sqrt{1 + \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{n}(x_i - \bar{x})^2}}
$$

---

## ⚖️ Confidence Interval vs Prediction Interval

| Property | Confidence Interval (CI) | Prediction Interval (PI) |
| :--- | :--- | :--- |
| **Captures** | Uncertainty in the **mean line** $E[Y \mid X = x_0]$ | Uncertainty in a **single future point** $y_0$ |
| **Width as $n \to \infty$** | Shrinks toward **0** | Converges to **$\pm 1.96\sigma$** (irreducible noise) |
| **Visual role** | Narrow shaded band around the line (e.g. `sns.regplot`) | Wide outer band enclosing ~95% of scatter points |

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

rng = np.random.default_rng(42)
n = 120
x = rng.uniform(1, 10, n)
y = 5.0 + 3.2 * x + rng.normal(0, 3.0, n)

res = stats.linregress(x, y)
x_grid = np.linspace(x.min(), x.max(), 200)
y_hat = res.intercept + res.slope * x_grid

# Compute exact 95% CI and 95% PI bands
y_fit = res.intercept + res.slope * x
s = np.sqrt(np.sum((y - y_fit) ** 2) / (n - 2))
t_crit = stats.t.ppf(0.975, df=n - 2)
sxx = np.sum((x - x.mean()) ** 2)
se_mean = s * np.sqrt(1 / n + ((x_grid - x.mean()) ** 2) / sxx)
se_pred = s * np.sqrt(1 + 1 / n + ((x_grid - x.mean()) ** 2) / sxx)

fig, ax = plt.subplots(figsize=(8.8, 5.5))
ax.scatter(x, y, alpha=0.65, s=36, color="#2563EB", edgecolors="white", lw=0.5, label="Observations")
ax.plot(x_grid, y_hat, color="#DC2626", lw=2.4, label=f"OLS: ŷ = {res.slope:.2f}x + {res.intercept:.2f} (R²={res.rvalue**2:.3f})")
ax.fill_between(x_grid, y_hat - t_crit * se_mean, y_hat + t_crit * se_mean,
                color="#DC2626", alpha=0.22, label="95% Confidence Interval (mean)")
ax.fill_between(x_grid, y_hat - t_crit * se_pred, y_hat + t_crit * se_pred,
                color="#64748B", alpha=0.14, label="95% Prediction Interval (new point)")

ax.set_title("Regression Line Plot with 95% Confidence & Prediction Bands", fontweight="bold")
ax.set_xlabel("Feature (x)")
ax.set_ylabel("Target (y)")
ax.legend(loc="upper left")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

A marketing analyst plots ad spend ($x$) against monthly revenue ($y$) with a straight OLS line and sees a positive slope (`+$4.10 per $1 spent`). However, overlaying the scatter reveals **diminishing returns**: revenue rises steeply from `$0` to `$50k`, then **flattens** past `$100k`. Switching to `log(x)` (a concave curve) fits the data tightly and prevents the company from overspending on saturated ad channels.

---

## 🌍 Real-World Use Cases

- **A/B & Dose–Response Curves:** Visualizing how dosage, price, or discount affects response rate with uncertainty bands.
- **EDA & Feature Screening:** Checking linearity and outlier leverage for top correlated predictors before modeling.
- **Scientific Publications:** Reporting bivariate slopes, $R^2$, $p$-values, and 95% confidence bands.
- **Trend Analysis:** Comparing regression slopes across subgroups (`sns.lmplot(..., hue="group")`).

---

## 🎤 Interview Q&A

**Q1. Why is the 95% confidence band *narrowest* at $\bar{x}$ and *widest* at the edges?**  
Because the standard error of $\hat{y}_0$ contains the term $\frac{(x_0 - \bar{x})^2}{\sum (x_i - \bar{x})^2}$, which is **zero at $x_0 = \bar{x}$** and grows quadratically as you move toward extremes (where slope uncertainty magnifies).

**Q2. What is the difference between a confidence interval and a prediction interval on a regression line plot?**  
A **confidence interval** bounds the *true average* response $E[y \mid x_0]$; a **prediction interval** bounds an *individual new observation* $y_0$, so it is always wider because it adds the irreducible noise variance $+1$ inside the square root.

---

## ⚡ Quick Revision

- **Plot:** Scatter $(x_i, y_i)$ + fitted curve $\hat{y}(x)$ + shaded 95% confidence band (and optional prediction band).
- **Equation:** $\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x$.
- **Watch out for:** High-leverage outliers at the edges, non-linear curves disguised by a straight line, and Simpson's paradox across hidden subgroups!

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Scatter Plot](../../01_Data_Exploration/05_Scatter_Plot/README.md) · [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Residual Plot](../02_Residual_Plot/README.md) · [Pair Plot](../../01_Data_Exploration/06_Pair_Plot/README.md)
- **Official Documentation:**
  - [Seaborn `regplot`](https://seaborn.pydata.org/generated/seaborn.regplot.html)
  - [Seaborn `lmplot`](https://seaborn.pydata.org/generated/seaborn.lmplot.html)
  - [SciPy `stats.linregress`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html)
