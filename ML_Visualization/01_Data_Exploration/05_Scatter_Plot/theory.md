# 📘 Scatter Plot — Theory & Mathematical Foundations

![Scatter Plot](../../assets/05_scatter_plot.png)

## 1. Definition & Introduction

A **Scatter Plot** (Cartesian X–Y plot) visualizes paired observations $\{(x_i, y_i)\}_{i=1}^{n}$ of two quantitative variables without aggregation or binning, preserving exact individual positions.

---

## 2. Why Scatter Plots Are Important

In 1973, Francis Anscombe published **Anscombe's Quartet**: four datasets with virtually identical means, variances, Pearson correlations ($r = 0.816$), and regression lines—yet completely different scatter geometries (linear, quadratic, outlier-driven, vertical cluster). Scatter plots prevent blind reliance on summary metrics.

---

## 3. What Information It Represents

- **Form:** Linear, quadratic, exponential, logarithmic, sinusoidal, or clustered.
- **Direction:** Positive (slopes up), negative (slopes down), or null.
- **Strength:** Tightness of the point cloud around the trend.
- **Variance Structure:** Homoscedastic (constant band) vs. heteroscedastic (fan/cone).
- **Special Points:** Outliers (extreme $y$), high-leverage points (extreme $x$), influential points (both).

---

## 4. X-Axis, Y-Axis & Terminology

- **X-Axis:** Predictor/feature $X$ (or first coordinate).
- **Y-Axis:** Response/target $Y$ (or second coordinate).
- **Aesthetic Channels:** `hue` (3rd variable via color), `size` (4th variable via marker area), `style` (marker shape).
- **Leverage:** Distance of $x_i$ from $\bar{x}$, measured by the diagonal of the hat matrix $h_{ii}$.

---

## 5. Mathematical Explanation & Formulas

Pearson linear correlation:

$$r = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^n (x_i - \bar{x})^2 \sum_{i=1}^n (y_i - \bar{y})^2}}$$

Spearman rank correlation (monotonic, robust to outliers & nonlinear monotonic curves):

$$\rho = r\bigl(\mathrm{rank}(X),\, \mathrm{rank}(Y)\bigr)$$

Coefficient of determination for simple linear regression:

$$R^2 = r^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$

---

## 6. Assumptions & Limitations

1. **Overplotting:** For large $n$ ($n > 5{,}000$), dots stack into solid opaque blobs, hiding density peaks.
2. **Dimensionality:** Directly displays 2 numeric axes; adding color/size encodes at most 3–4 variables before cognitive overload.
3. **Correlation $\ne$ Causation:** Strong visual alignment never proves causal direction (confounders may drive both).

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Decision |
| :--- | :--- | :--- |
| **Statistics** | Testing association, checking OLS assumptions (linearity, homoscedasticity), influential observations | Run hypothesis tests, apply variance-stabilizing transforms |
| **Machine Learning** | Model family selection, feature engineering (polynomials/interactions), cluster discovery | Pick linear vs. nonlinear models, engineer $x^2$ or `log(x)` |

---

## 8. Advantages & Limitations

**Advantages:** Shows every raw observation; catches nonlinear patterns, heteroscedasticity, clusters, and Anscombe traps.

**Limitations:** Overplotting at scale; limited to 2 spatial axes; cluttered if too many `hue` categories are used.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-05_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Two_Numeric_(%2B_Hue%2FSize)
- [Seaborn `scatterplot`](https://seaborn.pydata.org/generated/seaborn.scatterplot.html)
- [Matplotlib `scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)
