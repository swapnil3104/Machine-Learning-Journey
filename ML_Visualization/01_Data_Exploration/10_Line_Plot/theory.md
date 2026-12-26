# 📘 Line Plot — Theory & Mathematical Foundations

![Line Plot](../../assets/10_line_plot.png)

## 1. Definition & Introduction

A **Line Plot** connects ordered coordinate pairs $(t_1, y_1), \dots, (t_n, y_n)$ with straight segments, encoding sequential change, slope (rate of change), and continuity across an ordered domain $t_1 < t_2 < \dots < t_n$.

---

## 2. Why Line Plots Are Important

Time-dependent and sequential phenomena violate the i.i.d. (independent and identically distributed) assumption of standard ML. A line plot immediately reveals autocorrelation, trend, seasonality, and structural breaks so you choose leak-free validation and proper lag features.

---

## 3. Mathematical Explanation & Formulas

**First-order differencing** (to stabilize a linear trend and achieve stationarity):

$$\Delta y_t = y_t - y_{t-1}$$

**Exponentially Weighted Moving Average (EWMA)** (weights recent observations more heavily):

$$S_t = \alpha y_t + (1 - \alpha) S_{t-1}, \qquad \alpha \in (0, 1]$$

**Slope between consecutive steps:**

$$m_t = \frac{y_t - y_{t-1}}{t_t - t_{t-1}}$$

---

## 4. Assumptions & Limitations

1. **Strictly ordered X-axis:** Unsorted rows create chaotic zig-zag scribbles.
2. **Irregular gaps:** Drawing straight lines across missing timestamps falsely suggests smooth linear interpolation.
3. **Spaghetti clutter:** More than 4–6 overlaid lines become hard to distinguish.

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Stationarity, trend significance, autocorrelation, seasonality | Differencing, SARIMA, ADF test |
| **Machine Learning** | Chronological CV splitting, lag/rolling features, drift & epoch monitoring | `TimeSeriesSplit`, early stopping, retraining alerts |

---

## 6. Advantages & Limitations

**Advantages:** Effortlessly shows trends, slopes, cycles, anomalies, and regime shifts over time.

**Limitations:** Misleading on unordered categories; hides missing intervals unless marked with dots; cluttered with > 6 lines.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-10_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Ordered_%2F_Time_%2B_Numeric-F7931E?style=for-the-badge)
- [Seaborn `lineplot`](https://seaborn.pydata.org/generated/seaborn.lineplot.html)
- [Matplotlib `plot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.plot.html)
