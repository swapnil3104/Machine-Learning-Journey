# 📐 Prediction Error Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #24](https://img.shields.io/badge/Graph-%2324-10B981?style=for-the-badge)
![Use: Calibration & Fit](https://img.shields.io/badge/Use-Calibration%20%26%20Fit-0EA5E9?style=for-the-badge)

> A **Prediction Error Plot** plots **actual targets** ($y$) against **predicted values** ($\hat{y}$) together with **both** the **45° identity line** ($y = \hat{y}$) and the **best-fit regression line** ($\hat{y} = \beta_0 + \beta_1 y$), often annotated with $R^2$ and error bars/segments. Comparing the *two lines* reveals **calibration slope and intercept bias** at a glance.

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Actual vs Predicted vs Prediction Error Plot](#-actual-vs-predicted-vs-prediction-error-plot)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Key Formulas](#-key-formulas)
- [Complete Python Implementation](#-complete-python-implementation)
- [Practical ML Example](#-practical-ml-example)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References & Documentation](#-cross-references--documentation)

---

## 🖼️ Visual Preview

![Prediction Error Plot](../../assets/24_prediction_error_plot.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./prediction_error_plot.ipynb)

---

## ⚖️ Actual vs Predicted vs Prediction Error Plot

| Aspect | Actual vs Predicted | Prediction Error Plot |
| :--- | :--- | :--- |
| **Reference Lines** | Identity line ($y = \hat{y}$) only | **Identity line** + **Best-fit line** ($\hat{y} = a + by$) |
| **Primary Emphasis** | Point cloud alignment & outliers | Slope/intercept calibration gap & variance explained ($R^2$) |
| **Error Segments** | Rarely shown | Optional vertical drop lines showing individual errors $e_i$ |
| **Popular Library API** | Custom `plt.scatter` | `sklearn.metrics.PredictionErrorDisplay` / Yellowbrick `PredictionError` |

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart LR
    A["Generate Out-of-Sample<br/>Predictions (ŷ)"] --> B["Scatter y vs ŷ<br/>+ Identity Line (y = ŷ)"]
    B --> C["Fit Best-Fit Line<br/>between y and ŷ"]
    C --> D{"Compare Lines"}
    D -- "Overlap closely (b ≈ 1, a ≈ 0)" --> E["Well-Calibrated Model"]
    D -- "Best-fit flatter (b < 1)" --> F["Shrinkage / Under-fit extremes<br/>Check regularization"]
    D -- "Parallel shift (a ≠ 0)" --> G["Constant Bias<br/>Recalibrate intercept"]
    D -- "Large vertical drop lines" --> H["High Variance / Outliers<br/>Inspect top error points"]
```

---

## 🧮 Key Formulas

Calibration regression of $\hat{y}$ on $y$:

$$
\hat{y}_{\text{fit}} = \beta_0 + \beta_1 y, \qquad
\beta_1 = \frac{\text{Cov}(y, \hat{y})}{\text{Var}(y)}, \qquad
\beta_0 = \bar{\hat{y}} - \beta_1 \bar{y}
$$

Coefficient of determination ($R^2$) and normalized RMSE (NRMSE):

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}, \qquad
\text{NRMSE} = \frac{\text{RMSE}}{y_{\max} - y_{\min}}
$$

Ideal calibration holds when $\beta_1 = 1$, $\beta_0 = 0$, and $R^2 \to 1$.

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import PredictionErrorDisplay, r2_score, mean_squared_error

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = Ridge(alpha=0.5).fit(X_train, y_train)
y_pred = model.predict(X_test)

# Calibration line: y_pred = slope * y_test + intercept
slope, intercept = np.polyfit(y_test, y_pred, 1)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

fig, ax = plt.subplots(figsize=(7.5, 6.2))
ax.scatter(y_test, y_pred, alpha=0.7, s=42, color="#2563EB", edgecolors="white", linewidth=0.5, label="Test samples")

# Vertical prediction error segments for clarity
for yt, yp in zip(y_test, y_pred):
    ax.plot([yt, yt], [yt, yp], color="#94A3B8", alpha=0.35, lw=0.9, zorder=1)

lims = [min(y_test.min(), y_pred.min()) - 10, max(y_test.max(), y_pred.max()) + 10]
ax.plot(lims, lims, "k--", lw=2, label="Identity (y = ŷ)")
x_line = np.array(lims)
ax.plot(x_line, slope * x_line + intercept, color="#EF4444", lw=2.2,
        label=f"Best fit: ŷ = {slope:.2f}y + {intercept:.1f}")

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_aspect("equal", adjustable="box")
ax.set_title(f"Prediction Error Plot (Ridge)\nR² = {r2:.3f} | RMSE = {rmse:.2f}", fontweight="bold")
ax.set_xlabel("Actual Target (y)")
ax.set_ylabel("Predicted Target (ŷ)")
ax.legend(loc="upper left")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

You train a heavily regularized `Ridge(alpha=100)` model on medical progression scores. Even though the scatter looks vaguely diagonal, the **Prediction Error Plot** immediately shows the red **best-fit line tilted sharply flatter** than the $45^\circ$ identity line ($\beta_1 = 0.34$). Patients with severe disease are drastically under-predicted while mild patients are over-predicted — textbook **over-regularization / shrinkage bias**. Dropping `alpha` to `0.5` brings the best-fit slope up to `0.72` and slashes test RMSE.

---

## 🌍 Real-World Use Cases

- **Clinical Risk Scoring:** Ensuring continuous biomarker predictions don't compress extreme patient scores toward the average.
- **Automated Model Reports:** Standard visual in model cards using `scikit-learn`'s `PredictionErrorDisplay`.
- **Financial Forecasting:** Quantifying systematic slope bias before feeding predictions into portfolio optimizers.
- **Engineering Surrogate Models:** Checking ML surrogate fidelity against expensive physics simulations.

---

## 🎤 Interview Q&A

**Q1. On a Prediction Error Plot, what causes the best-fit line to have a slope strictly less than 1 when $\hat{y}$ is on the Y-axis?**  
**Shrinkage / regression to the mean**: the model pulls extreme high predictions downward and extreme low predictions upward. This happens with heavy regularization, underfitting, or irreducible noise in the target.

**Q2. How does `sklearn.metrics.PredictionErrorDisplay` help standardize diagnostics?**  
It provides a single API that toggles between `kind="actual_vs_predicted"` and `kind="residual_vs_predicted"`, ensuring consistent axes, dashed identity/zero lines, and clean styling across experiments.

---

## ⚡ Quick Revision

- **Signature feature:** Compares **two lines** — Identity ($y = \hat{y}$) vs Best-Fit ($\hat{y} = \beta_0 + \beta_1 y$).
- **Ideal values:** $\beta_1 \approx 1$, $\beta_0 \approx 0$, high $R^2$, short vertical error segments.
- **Key distinction:** Highlights **calibration slope/intercept mismatch** much more clearly than a plain scatter plot.

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Actual vs Predicted](../01_Actual_vs_Predicted/README.md) · [Residual Plot](../02_Residual_Plot/README.md) · [Error Distribution](../05_Error_Distribution/README.md)
- **Official Documentation:**
  - [scikit-learn `PredictionErrorDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
  - [scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
