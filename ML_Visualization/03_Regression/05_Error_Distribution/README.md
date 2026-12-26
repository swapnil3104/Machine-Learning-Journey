# 📈 Error Distribution Plot

![Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
![Graph: #25](https://img.shields.io/badge/Graph-%2325-10B981?style=for-the-badge)
![Use: Risk & SLA Analysis](https://img.shields.io/badge/Use-Risk%20%26%20SLA%20Analysis-DC2626?style=for-the-badge)

> An **Error Distribution Plot** visualizes the frequency, density, or cumulative distribution of **prediction error magnitudes** — such as **absolute error** ($|e_i|$), **signed error** ($e_i$), or **absolute percentage error** ($\text{APE}_i$). Unlike a pure normality check, it directly answers business questions like: *"What percentage of predictions fall within ±10% of the true value, and how bad is the worst 5% (P95)?"*

---

## 📑 Table of Contents

- [Visual Preview](#-visual-preview)
- [Residual Distribution vs Error Distribution](#-residual-distribution-vs-error-distribution)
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

![Error Distribution](../../assets/25_error_distribution.png)

*Further reading:* [Theory & Math](./theory.md) | [Step-by-Step Interpretation](./interpretation.md) | [Interactive Notebook](./error_distribution.ipynb)

---

## ⚖️ Residual Distribution vs Error Distribution

| Feature | Residual Distribution (#23) | Error Distribution (#25) |
| :--- | :--- | :--- |
| **Quantity Plotted** | Signed residual $e_i = y_i - \hat{y}_i$ | Magnitude $|e_i|$, signed $e_i$, or relative $\text{APE}_i$ |
| **Primary Goal** | Verify zero bias, symmetry, and Gaussian normality | Quantify error tail risk, SLA compliance, P50 / P90 / P95 misses |
| **Key Vertical Markers** | Mean $\bar{e}$, Zero line $e = 0$ | Median (P50), MAE, RMSE, P90 / P95 / P99 thresholds |

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart LR
    A["Compute Error Metrics<br/>|eᵢ| and APEᵢ"] --> B["Plot Histogram / KDE<br/>+ Cumulative Curve (ECDF)"]
    B --> C["Annotate P50, P90,<br/>P95, MAE & SLA Target"]
    C --> D{"Compare MAE vs P95"}
    D -- "Short tail, P95 close to MAE" --> E["Predictable, reliable errors"]
    D -- "Extreme long right tail" --> F["Tail risk! Audit worst 5%<br/>Check RMSE vs MAE & outliers"]
```

---

## 🧮 Key Formulas

$$
\text{Absolute Error: } |e_i| = |y_i - \hat{y}_i|, \qquad
\text{APE}_i = 100\% \times \left|\frac{y_i - \hat{y}_i}{y_i}\right| \quad (y_i \neq 0)
$$

$$
\text{Symmetric APE (sAPE): } 100\% \times \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}
$$

$$
\text{SLA Hit Rate at tolerance } \tau: \quad \text{Acc}@\tau = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}(|e_i| \le \tau)
$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

X, y = make_regression(n_samples=1200, n_features=10, noise=15.0, random_state=42)
# Inject a few rare large shocks to mimic real-world tail errors
rng = np.random.default_rng(42)
outlier_idx = rng.choice(len(y), size=25, replace=False)
y[outlier_idx] += rng.normal(0, 95, size=25)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestRegressor(n_estimators=150, random_state=42).fit(X_train, y_train)
y_pred = model.predict(X_test)

abs_err = np.abs(y_test - y_pred)
mae = abs_err.mean()
rmse = np.sqrt(np.mean(abs_err ** 2))
p50, p90, p95 = np.percentile(abs_err, [50, 90, 95])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Left: Histogram + KDE of Absolute Errors
sns.histplot(abs_err, bins=35, stat="density", kde=True, color="#F97316", alpha=0.5, ax=axes[0])
axes[0].axvline(mae, color="#2563EB", lw=2, linestyle="--", label=f"MAE = {mae:.1f}")
axes[0].axvline(rmse, color="#7C3AED", lw=2, linestyle="-.", label=f"RMSE = {rmse:.1f}")
axes[0].axvline(p95, color="#DC2626", lw=2, linestyle=":", label=f"P95 = {p95:.1f}")
axes[0].set_title("Absolute Error Distribution (|y - ŷ|)", fontweight="bold")
axes[0].set_xlabel("Absolute Error")
axes[0].set_ylabel("Density")
axes[0].legend()

# Right: Cumulative Error Distribution (ECDF)
sns.ecdfplot(abs_err, color="#0D9488", lw=2.5, ax=axes[1])
axes[1].axvline(p50, color="#64748B", linestyle="--", lw=1.5, label=f"P50 = {p50:.1f}")
axes[1].axvline(p90, color="#F59E0B", linestyle="--", lw=1.5, label=f"P90 = {p90:.1f}")
axes[1].axvline(p95, color="#DC2626", linestyle="--", lw=1.5, label=f"P95 = {p95:.1f}")
axes[1].set_title("Cumulative Error Distribution (ECDF)", fontweight="bold")
axes[1].set_xlabel("Absolute Error")
axes[1].set_ylabel("Proportion of Predictions ≤ Error")
axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

A food-delivery ETA team celebrates achieving a median absolute error (`P50`) of **3.1 minutes**. However, plotting the **Error Distribution (|e|)** alongside its ECDF reveals a brutal **long right tail**: `P95 = 19.4 minutes`! While typical orders look great, the worst 5% of orders are late by 20+ minutes — driving 70% of customer support refunds. The team switches focus from minimizing mean error to optimizing **P95 tail error** (quantile/pinball loss + restaurant congestion features).

---

## 🌍 Real-World Use Cases

- **Delivery / Ride-Hailing ETAs:** Tracking `% of predictions within ±5 minutes` and `P90/P95` late misses.
- **Inventory & Supply Chain:** Sizing safety stock from the 95th percentile of absolute forecast error.
- **Algorithmic Pricing & Lending:** Stress-testing worst-case valuation misses (`P99` tail loss).
- **A/B Model Selection:** Choosing a slightly higher-MAE model if its `P95` tail is dramatically shorter.

---

## 🎤 Interview Q&A

**Q1. Why is the gap between RMSE and MAE a quick indicator of tail shape in the Error Distribution?**  
By Cauchy–Schwarz, $\text{MAE} \le \text{RMSE}$ always holds. When all errors are identical in magnitude, $\text{RMSE} = \text{MAE}$. The larger the ratio $\text{RMSE} / \text{MAE}$, the **heavier the right tail** of extreme errors.

**Q2. What is the main danger of plotting Percentage Error (APE) distributions?**  
When actual target values $y_i$ are near zero, dividing by $y_i$ explodes $\text{APE}_i \to \infty$, creating a massively skewed tail driven solely by tiny targets. Use **sMAPE**, **WMAPE**, or **absolute error** instead when $y$ approaches 0.

---

## ⚡ Quick Revision

- **Plot:** Histogram/KDE + ECDF of $|e_i|$, $e_i$, or $\text{APE}_i$.
- **Key markers:** `P50` (median), `MAE`, `RMSE`, `P90`, `P95`, and business SLA cutoff.
- **Rule of thumb:** If `P95 ≫ P50` or `RMSE ≫ MAE`, inspect the worst 5% rows immediately.

---

## 🔗 Cross-References & Documentation

- **Related Graphs:** [Residual Distribution](../03_Residual_Distribution/README.md) · [Histogram](../../01_Data_Exploration/01_Histogram/README.md) · [ECDF Plot](../../01_Data_Exploration/11_ECDF_Plot/README.md) · [Box Plot](../../01_Data_Exploration/03_Box_Plot/README.md)
- **Official Documentation:**
  - [Seaborn `ecdfplot`](https://seaborn.pydata.org/generated/seaborn.ecdfplot.html)
  - [scikit-learn `mean_absolute_error`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html)
  - [scikit-learn `mean_absolute_percentage_error`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html)
