# 📉 Residual Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #22](https://img.shields.io/badge/Graph-%2322-10B981?style=for-the-badge)
![Use: Diagnostics](https://img.shields.io/badge/Use-Diagnostics-F59E0B?style=for-the-badge)

> A **Residual Plot** graphs the **residuals** ($e_i = y_i - \hat{y}_i$) on the Y-axis against the **predicted values** ($\hat{y}_i$) — or an input feature $x_j$ — on the X-axis, with a horizontal reference line at $e = 0$. It is the single most powerful visual test for **non-linearity**, **heteroscedasticity**, and **missing features**.

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Key Formulas](#-key-formulas)
- [Common Residual Patterns](#-common-residual-patterns)
- [Complete Python Implementation](#-complete-python-implementation)
- [Practical ML Example](#-practical-ml-example)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References & Documentation](#-cross-references--documentation)

---

## 🖼️ Visual Preview

![Residual Plot](../../assets/22_residual_plot.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./residual_plot.ipynb)

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart TD
    A["Compute Residuals<br/>eᵢ = yᵢ - ŷᵢ"] --> B["Plot eᵢ vs ŷᵢ<br/>with horizontal line y = 0"]
    B --> C{"Random cloud<br/>centered at 0?"}
    C -- "Curved U / arch" --> D["Non-linearity:<br/>Add polynomial terms or splines"]
    C -- "Funnel / cone" --> E["Heteroscedasticity:<br/>Apply log(y) or Box-Cox / WLS"]
    C -- "Vertical drift / wave" --> F["Autocorrelation:<br/>Add lag features / time series model"]
    C -- "Isolated extreme points" --> G["Outliers / high leverage:<br/>Check Cook's distance & Huber loss"]
    C -- "Yes (homoscedastic noise)" --> H["Proceed to Residual Distribution<br/>& Q-Q Plot"]
```

---

## 🧮 Key Formulas

Raw residual, standardized residual, and studentized residual:

$$
e_i = y_i - \hat{y}_i
$$

$$
r_i^{\text{std}} = \frac{e_i}{\hat{\sigma}\sqrt{1 - h_{ii}}}, \qquad
h_{ii} = \mathbf{x}_i^\top (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{x}_i
$$

where $h_{ii}$ is the **leverage** (diagonal entry of the hat matrix $\mathbf{H}$), and $\hat{\sigma} = \sqrt{\frac{1}{n - p}\sum_{i=1}^{n} e_i^2}$ is the residual standard error.

To formally test **heteroscedasticity**, pair the visual plot with the Breusch–Pagan statistic:

$$
\text{LM} = n \cdot R^2_{\text{aux}} \sim \chi^2_{p-1}
$$

---

## 📊 Common Residual Patterns

| Pattern | Meaning | Action |
| :--- | :--- | :--- |
| Even horizontal band around `0` | Linearity + homoscedasticity satisfied | Good model specification |
| Inverted U or smile curve | Unmodeled quadratic/non-linear signal | Add `PolynomialFeatures`, splines, or GBDT |
| Cone widening to the right | Non-constant variance (heteroscedasticity) | Transform $y \leftarrow \log(y)$ or use WLS |
| Diagonal line/slope | Omitted bias or unscaled/missing linear term | Verify intercept & feature engineering |

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
X = np.linspace(0, 10, 250).reshape(-1, 1)
y = 2.0 + 1.5 * X.ravel() + 0.6 * (X.ravel() ** 2) + rng.normal(0, 4.0, size=250)

# Compare underfit Linear vs well-specified Degree-2 Polynomial
models = {
    "Linear (Underfit)": LinearRegression(),
    "Polynomial Degree 2": make_pipeline(PolynomialFeatures(2), LinearRegression()),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (name, model) in zip(axes, models.items()):
    model.fit(X, y)
    y_pred = model.predict(X)
    residuals = y - y_pred

    ax.scatter(y_pred, residuals, alpha=0.65, s=30, color="#0D9488", edgecolors="white", linewidth=0.4)
    ax.axhline(0, color="crimson", linestyle="--", lw=2, label="Zero residual (e = 0)")
    sns.regplot(x=y_pred, y=residuals, scatter=False, lowess=True, ax=ax,
                line_kws={"color": "#1E293B", "lw": 2}, label="LOWESS trend")

    skew = stats.skew(residuals)
    ax.set_title(f"{name}\nResidual Std={residuals.std():.2f} | Skew={skew:.2f}", fontweight="bold")
    ax.set_xlabel("Predicted Value (ŷ)")
    ax.set_ylabel("Residual (y - ŷ)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

You deploy a demand-forecasting model for retail stores. Average error looks acceptable (`MAE = 18 units`), yet **large stores complain constantly**. Plotting **residuals vs predicted demand** immediately shows a **textbook funnel**: residuals are within `±5` for small stores (`ŷ = 50`), but explode to `±150` for flagship stores (`ŷ = 800`). Switching the target from raw units $y$ to $\log(1 + y)$ stabilizes the variance across all store sizes and improves flagship forecast accuracy substantially.

---

## 🌍 Real-World Use Cases

- **Econometrics & Pricing:** Detecting heteroscedasticity before trusting OLS $t$-statistics and confidence intervals.
- **Sensor Calibration:** Verifying measurement drift is random noise rather than quadratic thermal bias.
- **Time-Series Forecasting:** Plotting residuals against time index to spot missed seasonality or autocorrelation.
- **Clinical Bioassays:** Checking assay variance stability across low and high analyte concentrations.

---

## 🎤 Interview Q&A

**Q1. Why do we plot residuals against *predicted values* $\hat{y}$ rather than *actual values* $y$?**  
Even for a perfect OLS model, residuals $e = y - \hat{y}$ are **mathematically correlated with $y$** ($\text{Cov}(e, y) = \sigma^2 > 0$), creating a misleading upward diagonal tilt. By contrast, in OLS, residuals are strictly **orthogonal to $\hat{y}$** ($\text{Cov}(e, \hat{y}) = 0$), so any visible pattern indicates genuine model misspecification.

**Q2. Does heteroscedasticity bias OLS coefficient estimates?**  
No — OLS coefficients $\hat{\beta}$ remain **unbiased** under heteroscedasticity, but their **standard errors are biased** (so $p$-values and confidence intervals become unreliable), and OLS is no longer BLUE (Best Linear Unbiased Estimator).

---

## ⚡ Quick Revision

- **Formula:** $e_i = y_i - \hat{y}_i$.
- **X vs Y:** Predicted $\hat{y}$ (X-axis) vs Residual $e$ (Y-axis).
- **Ideal look:** Horizontal, structureless band around `e = 0` with constant vertical width.
- **Always add:** A `LOWESS` smooth line to catch subtle curvature hidden in noisy scatter clouds.

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Residual Distribution](../03_Residual_Distribution/README.md) · [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md) · [Scatter Plot](../../01_Data_Exploration/05_Scatter_Plot/README.md)
- **Official Documentation:**
  - [scikit-learn `PredictionErrorDisplay` (`kind="residual_vs_predicted"`)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
  - [Seaborn `residplot`](https://seaborn.pydata.org/generated/seaborn.residplot.html)
  - [statsmodels OLS Residual Diagnostics](https://www.statsmodels.org/stable/diagnostic.html)
