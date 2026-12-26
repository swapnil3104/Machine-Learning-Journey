# 📚 Theory: Residual Plot

![Residual Plot](../../assets/22_residual_plot.png)

## 1. Definition

A **Residual Plot** is a scatter plot of **residuals** $e_i = y_i - \hat{y}_i$ plotted vertically against fitted/predicted values $\hat{y}_i$ (or a single predictor $x_{ij}$, or observation order $t$), centered around the zero-error line $e = 0$.

## 2. Why It Is Important

Linear regression and many parametric models rely on assumptions about the unobserved error term $\varepsilon_i = y_i - f(\mathbf{x}_i)$. Because $\varepsilon_i$ is unobservable, **residuals $e_i$ are our empirical window into $\varepsilon_i$**. Plotting them directly turns implicit model assumptions into visual evidence.

## 3. Information Represented & Axes

| Element | Meaning |
| :--- | :--- |
| **X-Axis** | Predicted value $\hat{y}_i$ (standard), feature $x_{ij}$ (partial/feature residual plot), or time index $t$ (independence check) |
| **Y-Axis** | Residual $e_i = y_i - \hat{y}_i$ (or standardized/studentized residual) |
| **Horizontal Line $y = 0$** | Exact match boundary: points above are **under-predictions** ($y > \hat{y}$), points below are **over-predictions** ($y < \hat{y}$) |
| **LOWESS Smooth Curve** | Non-parametric local average revealing subtle systematic bias |

## 4. Components & Terminology

- **Raw Residual ($e_i$):** Difference in original target units.
- **Leverage ($h_{ii}$):** Measure of how extreme observation $i$'s feature vector $\mathbf{x}_i$ is relative to the data centroid. High leverage pulls the fitted line toward itself, artificially *shrinking* its raw residual.
- **Standardized Residual:** Scales $e_i$ by its estimated standard deviation $\hat{\sigma}\sqrt{1 - h_{ii}}$ so points have comparable variance across leverage levels.
- **Homoscedasticity:** Constant conditional error variance, $\text{Var}(\varepsilon_i \mid \mathbf{X}) = \sigma^2$.
- **Heteroscedasticity:** Non-constant conditional error variance, $\text{Var}(\varepsilon_i \mid \mathbf{X}) = \sigma_i^2$.

## 5. Mathematical Formulas

Under OLS with design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$:

$$
\mathbf{H} = \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top, \qquad
\mathbf{e} = (\mathbf{I} - \mathbf{H})\mathbf{y}
$$

Variance of the $i$-th residual:

$$
\text{Var}(e_i) = \sigma^2 (1 - h_{ii})
$$

**Studentized (externally) residual** using the leave-one-out variance estimate $\hat{\sigma}_{(i)}$:

$$
t_i = \frac{e_i}{\hat{\sigma}_{(i)}\sqrt{1 - h_{ii}}}
$$

**Orthogonality property of OLS (with intercept):**

$$
\sum_{i=1}^{n} e_i = 0, \qquad \sum_{i=1}^{n} \hat{y}_i e_i = 0
$$

**Durbin–Watson statistic** (checks first-order autocorrelation when residuals are ordered by time $t$):

$$
DW = \frac{\sum_{t=2}^{n}(e_t - e_{t-1})^2}{\sum_{t=1}^{n} e_t^2} \approx 2 \quad (\text{no autocorrelation})
$$

## 6. Statistical vs Machine Learning Interpretation

- **Statistical inference:** Residual plots verify the Gauss–Markov conditions required for valid standard errors, $t$-tests, $F$-tests, and prediction intervals.
- **Machine learning:** Even for non-parametric models (Random Forests, XGBoost, Neural Nets) that make no normality assumption, residual plots reveal **reducible bias** (missing features, non-linearity, regime shifts, data leakage).

## 7. Key Assumptions Tested

1. **Linearity / Zero conditional mean:** $E[e_i \mid \hat{y}_i] = 0$.
2. **Homoscedasticity:** Constant spread of $e_i$ across $\hat{y}_i$.
3. **Independence:** No correlation between consecutive residuals (when plotted against time/index).
4. **Absence of extreme outliers:** Few standardized residuals beyond $\pm 3$.

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Far sharper than Actual vs Predicted for spotting curvature & funnels | Does not directly show marginal normality (pair with histogram / Q-Q plot) |
| Pinpoints heteroscedasticity and variance scaling needs | Can be noisy and hard to read on very small datasets ($n < 30$) |
| Directly highlights high-error subgroups and data bugs | Raw residuals mask high-leverage points unless standardized |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #22](https://img.shields.io/badge/Graph-%2322-10B981?style=for-the-badge)
- [Use: Diagnostics](https://img.shields.io/badge/Use-Diagnostics-F59E0B?style=for-the-badge)
- [scikit-learn `PredictionErrorDisplay` (`kind="residual_vs_predicted"`)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
- [Seaborn `residplot`](https://seaborn.pydata.org/generated/seaborn.residplot.html)
- [statsmodels OLS Residual Diagnostics](https://www.statsmodels.org/stable/diagnostic.html)
