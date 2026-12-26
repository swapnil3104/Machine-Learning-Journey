# 📚 Theory: Regression Line Plot

![Regression Line Plot](../../assets/26_regression_line_plot.png)

## 1. Definition

A **Regression Line Plot** pairs a bivariate scatter plot of $(x_i, y_i)$ with a fitted conditional expectation curve $\hat{y} = \hat{f}(x)$ — most commonly an Ordinary Least Squares (OLS) line, polynomial curve, robust regressor (e.g., Huber/Theil–Sen), or non-parametric LOWESS smoother — typically shaded with a **confidence band**.

## 2. Why It Is Important

- **Direct interpretability:** Shows both the *direction* (positive/negative) and *magnitude* (slope) of the relationship in native units.
- **Visual hypothesis testing:** A horizontal line ($\beta_1 = 0$) lying completely inside the 95% confidence band indicates no statistically significant linear relationship.
- **Exposes Anscombe's Quartet traps:** Four datasets can share the exact same mean, variance, correlation, and OLS line while looking completely different visually!

## 3. Information Represented & Axes

| Element | Representation |
| :--- | :--- |
| **X-Axis** | Predictor / independent variable $x$ |
| **Y-Axis** | Response / dependent variable $y$ |
| **Points** | Observed samples $(x_i, y_i)$ |
| **Fitted Line** | Estimated conditional mean $\hat{E}[Y \mid X = x]$ |
| **Confidence Band (inner)** | Uncertainty around the regression line itself |
| **Prediction Band (outer)** | Expected range for new individual observations |

## 4. Components & Terminology

- **Slope ($\hat{\beta}_1$):** Expected change in $y$ per 1-unit increase in $x$.
- **Intercept ($\hat{\beta}_0$):** Expected value of $y$ when $x = 0$ (may be unphysical if $x = 0$ is outside observed data).
- **Leverage:** Observations far from $\bar{x}$ exert disproportionately large pull on $\hat{\beta}_1$.
- **Simpson's Paradox:** A trend that appears in aggregated data but reverses when split by a confounding subgroup (`hue`).

## 5. Mathematical Formulas

OLS minimizes the Residual Sum of Squares (RSS):

$$
(\hat{\beta}_0, \hat{\beta}_1) = \arg\min_{\beta_0, \beta_1} \sum_{i=1}^{n}\left(y_i - \beta_0 - \beta_1 x_i\right)^2
$$

Closed-form connection to Pearson correlation $r_{xy}$:

$$
\hat{\beta}_1 = r_{xy} \frac{s_y}{s_x}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}
$$

**Hypothesis test for slope ($H_0: \beta_1 = 0$):**

$$
t = \frac{\hat{\beta}_1}{\text{SE}(\hat{\beta}_1)} \sim t_{n-2}, \qquad
\text{SE}(\hat{\beta}_1) = \frac{s}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2}}
$$

## 6. Statistical vs Machine Learning Interpretation

- **Statistical view:** Estimates interpretable causal/associational effect sizes with exact uncertainty bands and $p$-values under Gauss–Markov assumptions.
- **ML view:** A fast visual diagnostic for univariate signal, feature transformations (`log`, `poly`, splines), and subgroup interactions.

## 7. Underlying Assumptions

1. Correct functional form (linear if plotting a straight line).
2. Independent observations.
3. Homoscedastic errors around the line.
4. Approximately normal errors (for exact small-sample CI/PI bands).

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Extremely intuitive and publication-ready | Directly plots only **1 predictor vs 1 target** at a time |
| Exposes non-linearity, outliers, and Simpson's paradox | Can mislead if extrapolated beyond observed range of $x$ |
| Visualizes uncertainty directly via CI and PI bands | OLS line is highly sensitive to single extreme leverage points |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #26](https://img.shields.io/badge/Graph-%2326-10B981?style=for-the-badge)
- [Use: Trend & Inference](https://img.shields.io/badge/Use-Trend%20%26%20Inference-0D9488?style=for-the-badge)
- [Seaborn `regplot`](https://seaborn.pydata.org/generated/seaborn.regplot.html)
- [Seaborn `lmplot`](https://seaborn.pydata.org/generated/seaborn.lmplot.html)
- [SciPy `stats.linregress`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html)
