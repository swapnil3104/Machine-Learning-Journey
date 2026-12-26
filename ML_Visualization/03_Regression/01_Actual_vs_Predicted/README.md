# 🎯 Actual vs Predicted Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #21](https://img.shields.io/badge/Graph-%2321-10B981?style=for-the-badge)
![Use: Model Evaluation](https://img.shields.io/badge/Use-Model%20Evaluation-8B5CF6?style=for-the-badge)

> The **Actual vs Predicted plot** compares each true target value $y_i$ against the model's prediction $\hat{y}_i$ on a 2D scatter plot, anchored by the **45° identity line** ($y = \hat{y}$). It is the fastest visual sanity check for any regression model.

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Key Metrics & Formulas](#-key-metrics--formulas)
- [When to Use](#-when-to-use)
- [Complete Python Implementation](#-complete-python-implementation)
- [Practical ML Example](#-practical-ml-example)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References & Documentation](#-cross-references--documentation)

---

## 🖼️ Visual Preview

![Actual vs Predicted](../../assets/21_actual_vs_predicted.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./actual_vs_predicted.ipynb)

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart LR
    A["Split Data<br/>(Train / Test)"] --> B["Fit Regression<br/>Model"]
    B --> C["Generate ŷ<br/>on Test Set"]
    C --> D["Scatter y vs ŷ<br/>+ 45° Identity Line"]
    D --> E{"Check Pattern"}
    E -- "Tight cloud on y = ŷ" --> F["Strong Fit<br/>Verify Residuals"]
    E -- "Curved S or U shape" --> G["Non-linearity<br/>Try richer features/model"]
    E -- "Flat horizontal bands" --> H["Tree clipping or<br/>constant prediction"]
    E -- "Widening spread" --> I["Heteroscedasticity<br/>Transform target"]
```

---

## 🧮 Key Metrics & Formulas

A perfect model satisfies $\hat{y}_i = y_i$ for every sample $i = 1, \dots, n$. The vertical gap between any point and the identity line is the signed prediction error:

$$
e_i = y_i - \hat{y}_i
$$

Summary metrics displayed alongside an Actual vs Predicted plot:

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}, \qquad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}, \qquad
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|
$$

---

## ✅ When to Use

| Scenario | Recommended? | Reason |
| :--- | :-: | :--- |
| Comparing multiple regressors side by side | ✅ Yes | Instant visual comparison of bias, variance, and extreme misses |
| Presenting model quality to stakeholders | ✅ Yes | Intuitive: "closer to the diagonal line = better prediction" |
| Detecting prediction clipping or saturation | ✅ Yes | Hard caps (e.g., tree extrapolation limits) stand out as flat walls |
| Diagnosing subtle variance patterns | ⚠️ Pair with Residual Plot | Vertical deviation is easier to see around a flat $y=0$ line |

---

## 💻 Complete Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Load dataset (use synthetic fallback if offline)
try:
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target
    target_name = "Median House Value ($100k)"
except Exception:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "area": rng.uniform(500, 3500, 1000),
        "rooms": rng.integers(2, 9, 1000),
        "age": rng.uniform(1, 50, 1000),
    })
    y = 0.12 * X["area"] + 25 * X["rooms"] - 1.2 * X["age"] + rng.normal(0, 30, 1000)
    target_name = "House Price ($k)"

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
for ax, (name, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    ax.scatter(y_test, y_pred, alpha=0.45, s=22, color="#2563EB", edgecolors="none", label="Test samples")
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=2, label="Ideal Fit (y = ŷ)")
    ax.set_title(f"{name}\nR²={r2:.3f} | RMSE={rmse:.3f} | MAE={mae:.3f}", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Actual {target_name}")
    ax.set_ylabel(f"Predicted {target_name}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Suppose you train a **Gradient Boosting Regressor** to predict house prices. Its overall $R^2$ is `0.81`, which sounds solid. When you inspect the **Actual vs Predicted** plot, you spot two critical facts invisible in $R^2$ alone:
1. A **vertical wall at $y = 5.0$** caused by target censoring in the dataset (`$500,000+` capped at `5.0`).
2. Predictions for luxury homes are systematically **under-predicted** (falling below the diagonal), while very cheap homes are slightly **over-predicted** (regression-to-the-mean bias).

Actionable fix: filter or model censored targets explicitly (e.g., Tobit/survival regression or separate classification flag for capped homes) and add interaction features for high-value neighborhoods.

---

## 🌍 Real-World Use Cases

- **Real Estate Valuation:** Verifying automated valuation models (AVMs) don't systematically underprice luxury properties.
- **Energy Demand Forecasting:** Comparing predicted vs actual megawatt load across peak and off-peak regimes.
- **Delivery ETA Prediction:** Checking whether late deliveries (long tail) are severely under-predicted.
- **Insurance Claims Severity:** Identifying whether high-cost claims are compressed toward the mean.

---

## 🎤 Interview Q&A

**Q1. What does it mean if points lie consistently *below* the $y = \hat{y}$ line for high actual values?**  
It indicates **systematic under-prediction** at the upper tail (regression to the mean or underfitting non-linear growth). The model lacks capacity, features, or appropriate loss weighting to capture extreme high targets.

**Q2. Can a model have $R^2 = 0.90$ and still look bad on an Actual vs Predicted plot?**  
Yes. A high $R^2$ can hide strong curvature at the edges, a handful of massive outliers, or target clipping — all of which are immediately visible in the scatter plot.

**Q3. Why should both axes share the exact same scale and limits?**  
If the X and Y axes use different scales, the $45^\circ$ identity line loses its geometric meaning and a slope of $0.6$ can visually masquerade as a slope of $1.0$.

---

## ⚡ Quick Revision

- **Plot:** Actual $y$ vs Predicted $\hat{y}$ with dashed identity line $y = \hat{y}$.
- **Ideal look:** Tight, uniform cloud symmetrically hugging the $45^\circ$ diagonal.
- **Key formulas:** $e_i = y_i - \hat{y}_i$, $R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}$, $\text{RMSE} = \sqrt{\frac{1}{n}\sum e_i^2}$.
- **Golden rule:** Always enforce equal axis limits (`ax.set_aspect('equal')`) and evaluate on **out-of-sample** test/CV predictions.

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Prediction Error Plot](../04_Prediction_Error_Plot/README.md) · [Residual Plot](../02_Residual_Plot/README.md) · [Regression Line Plot](../06_Regression_Line_Plot/README.md) · [Scatter Plot](../../01_Data_Exploration/05_Scatter_Plot/README.md)
- **Official Documentation:**
  - [scikit-learn `PredictionErrorDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
  - [scikit-learn Regression Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
  - [Matplotlib `scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)
