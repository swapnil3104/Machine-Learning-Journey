# 📈 Line Plot — Trends, Time Series & Ordered Sequences

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-10_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Ordered_%2F_Time_%2B_Numeric-F7931E?style=for-the-badge)

**Connect sequential observations across time, steps, epochs, or hyperparameter grids to expose trends, seasonality, regime shifts, and drift before modeling.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Time-Series Pattern to ML Strategy](#2-️-time-series-pattern-to-ml-strategy)
- [3. 📐 Moving Average & Trend Decomposition Formulas](#3--moving-average--trend-decomposition-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Line Plot** connects data points $(t_i, y_i)$ ordered strictly along a continuous or sequential X-axis (time, epoch, sample size, or threshold). Because line segments imply continuity and order, it is the foundational visual for **time-series forecasting, concept drift monitoring, and training-loop diagnostics**.

![Line Plot](../../assets/10_line_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Decomposition (trend/seasonality/residual), rolling averages, stationarity.
> - [`interpretation.md`](./interpretation.md) — Spotting concept drift, variance growth, missing timestamps, split strategy.
> - [`line_plot.ipynb`](./line_plot.ipynb) — Runnable notebook with synthetic time-series decomposition & rolling windows.

---

## 2. 🗺️ Time-Series Pattern to ML Strategy

```mermaid
flowchart LR
    A["Ordered / Time-Series Line Plot"] --> B{"Observed Behavior?"}
    B -->|"Steady Trend"| C["Use Time-Based Split\nDifferencing / Trend Feature"]
    B -->|"Repeating Cycles"| D["Engineer Lag & Cyclical\n(sin/cos) Features"]
    B -->|"Sudden Step / Shift"| E["Concept / Regime Drift!\nRetrain or Add Era Flag"]
    B -->|"Growing Amplitude"| F["Multiplicative Variance\nApply log(y) First"]
```

---

## 3. 📐 Moving Average & Trend Decomposition Formulas

**Simple Moving Average (SMA)** over window $w$:

$$\mathrm{SMA}_w(t) = \frac{1}{w} \sum_{k=0}^{w-1} y_{t-k}$$

**Additive Time-Series Decomposition:**

$$y_t = T_t + S_t + \varepsilon_t$$

where $T_t$ is the trend component, $S_t$ is the seasonal component, and $\varepsilon_t$ is the irregular residual.

*(For multiplicative seasonality where swing amplitude scales with level, apply $\log(y_t) = \log T_t + \log S_t + \log \varepsilon_t$.)*

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 1 strictly ordered/numeric axis (time, epoch, step) + 1+ numeric series |
| **X-Axis** | Time, sequence index, epoch, or ordered parameter |
| **Y-Axis** | Continuous value (count, rate, temperature, loss, metric) |
| **Best Companions** | [Training vs. Validation Loss](../../04_Model_Training_and_Optimization/01_Training_vs_Validation_Loss/README.md), [Learning Curve](../../04_Model_Training_and_Optimization/03_Learning_Curve/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)

# Create realistic daily demand time series with trend + weekly seasonality + noise
dates = pd.date_range("2025-01-01", periods=180, freq="D")
t = np.arange(len(dates))
y = 100 + 0.35 * t + 18 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 6, size=len(dates))
ts = pd.DataFrame({"date": dates, "demand": y})
ts["rolling_14d"] = ts["demand"].rolling(window=14).mean()

plt.figure(figsize=(11, 4.5))
plt.plot(ts["date"], ts["demand"], color="#457B9D", alpha=0.55, linewidth=1.2, label="Daily Demand")
plt.plot(ts["date"], ts["rolling_14d"], color="#E63946", linewidth=2.4, label="14-Day Rolling Mean")
plt.title("Daily Demand Time Series with 14-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Time-Series Forecasting EDA:** Identifying trend, seasonality, and holidays before choosing `TimeSeriesSplit` instead of random K-Fold (preventing future data leakage!).
- **Production Drift Monitoring:** Tracking weekly average feature values or model F1 over time to detect concept/data drift.
- **Optimization & Training Curves:** Plotting loss/accuracy per epoch or score vs. hyperparameter value.

---

## 7. 💡 Interview Questions & Answers

**Q1. If a Line Plot shows a clear upward trend over time, why is random `train_test_split` a serious mistake?**
> Random splitting leaks future observations into training, letting the model interpolate between nearby timestamps and wildly overestimate real-world forecasting accuracy. Always use chronological **`TimeSeriesSplit`**.

**Q2. When should you NEVER use a Line Plot?**
> When the X-axis is **unordered categorical data** (e.g., countries, product brands). Connecting unordered categories creates false slopes and implies a nonexistent ordering—use a [Bar Chart](../09_Bar_Chart/README.md) instead.

---

## 8. ⚡ Quick Revision

- **Order is mandatory** on the X-axis (sort before plotting!).
- **Overlay a rolling mean** to cut through high-frequency noise.
- **Upward/downward trend $\Rightarrow$ non-stationary** → use differencing or chronological split.
- **Sudden step jump** → investigate pipeline change or regime shift.

---

## 9. 🔗 Cross-References & Official Docs

- **Related Modeling Graphs:** [Training vs. Validation Loss](../../04_Model_Training_and_Optimization/01_Training_vs_Validation_Loss/README.md) • [Learning Curve](../../04_Model_Training_and_Optimization/03_Learning_Curve/README.md) • [Gradient Descent Convergence](../../04_Model_Training_and_Optimization/07_Gradient_Descent_Convergence/README.md)
- **Official Docs:** [Seaborn `lineplot`](https://seaborn.pydata.org/generated/seaborn.lineplot.html) • [Matplotlib `plot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.plot.html)
