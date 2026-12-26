# 📚 Theory: Actual vs Predicted Plot

![Actual vs Predicted](../../assets/21_actual_vs_predicted.png)

## 1. Definition

An **Actual vs Predicted plot** (also called an *Observed vs Predicted* plot) is a bivariate scatter plot that places each observation's ground-truth response $y_i$ against the model's predicted response $\hat{y}_i = \hat{f}(\mathbf{x}_i)$, overlaid with the **identity line** $y = \hat{y}$.

Unlike a feature-space scatter plot ($x$ vs $y$), it collapses an arbitrarily high-dimensional input space $\mathbf{x}_i \in \mathbb{R}^p$ into a single 2D diagnostic view.

## 2. Why It Is Important

- **Direct visual calibration:** Shows whether predictions are unbiased across the entire dynamic range of $y$, not just on average.
- **High-dimensional applicability:** Works identically whether your model uses 1 feature or 10,000 features.
- **Exposes metric blind spots:** Two models with identical RMSE or $R^2$ can have radically different error profiles (e.g., uniform moderate error vs accurate center with catastrophic tail misses).

## 3. Information Represented & Axes

| Element | Representation |
| :--- | :--- |
| **X-Axis** | Observed (actual) target value $y_i$ *(note: scikit-learn's `PredictionErrorDisplay` defaults to `actual_vs_predicted` with $\hat{y}$ on X and $y$ on Y; state axes explicitly!)* |
| **Y-Axis** | Predicted target value $\hat{y}_i$ |
| **Diagonal Reference Line** | Identity line $\hat{y} = y$ representing zero error ($e_i = 0$) |
| **Vertical Distance to Line** | Signed prediction error $e_i = \hat{y}_i - y_i$ (or residual $y_i - \hat{y}_i$ depending on axis choice) |
| **Point Density / Color** | Sample concentration, fold ID, or categorical subgroup |

## 4. Components & Terminology

- **Identity Line ($45^\circ$ Line):** The locus where predicted equals actual.
- **Calibration Slope ($\beta_1$):** Slope of the OLS line regressing $y$ on $\hat{y}$. Ideally $\beta_1 = 1$.
- **Calibration Intercept ($\beta_0$):** Intercept of regressing $y$ on $\hat{y}$. Ideally $\beta_0 = 0$.
- **Over-prediction Region:** Points where $\hat{y}_i > y_i$ (above the line when $\hat{y}$ is on Y).
- **Under-prediction Region:** Points where $\hat{y}_i < y_i$ (below the line when $\hat{y}$ is on Y).

## 5. Mathematical Formulas

Given predictions $\hat{y}_i$ and true targets $y_i$ for $i = 1, \dots, n$:

$$
\text{Residual: } r_i = y_i - \hat{y}_i
$$

$$
\text{Pearson Correlation: } r_{y,\hat{y}} = \frac{\sum_{i=1}^{n}(y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}\sqrt{\sum_{i=1}^{n}(\hat{y}_i - \bar{\hat{y}})^2}}
$$

Note the key connection to $R^2$: for unpenalized OLS with an intercept on **training data**, $R^2 = r_{y,\hat{y}}^2$. On **test data** or for regularized/non-linear models, $R^2$ can be strictly lower than $r_{y,\hat{y}}^2$ — and can even be **negative**!

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} \in (-\infty, 1]
$$

**Decomposition of Mean Squared Error (Bias–Slope–Scatter):**

$$
\text{MSE} = \underbrace{(\bar{\hat{y}} - \bar{y})^2}_{\text{Mean Bias}^2} + \underbrace{(\sigma_{\hat{y}} - r_{y,\hat{y}}\sigma_y)^2}_{\text{Slope / Variance Mismatch}} + \underbrace{(1 - r_{y,\hat{y}}^2)\sigma_y^2}_{\text{Irreducible Scatter}}
$$

## 6. Statistical vs Machine Learning Interpretation

- **Statistical view:** Evaluates *calibration* ($E[Y \mid \hat{Y} = \hat{y}] = \hat{y}$) and checks for attenuation bias (slope $< 1$).
- **ML view:** Evaluates *generalization* on held-out folds or test sets. Comparing Train vs Test Actual vs Predicted plots side by side exposes overfitting immediately.

## 7. Underlying Assumptions

- Target $y$ is continuous (or ordinal with meaningful numeric intervals).
- Observations should ideally be evaluated out-of-sample (avoiding data leakage).
- Equal-scale axes are required for geometric interpretation of the $45^\circ$ diagonal.

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Works for any regression model and any number of features | Severe overplotting on large datasets ($n > 10{,}000$) without alpha/hexbin |
| Intuitive for non-technical stakeholders | Subtle non-linearity is harder to spot along a diagonal than a horizontal residual plot |
| Reveals clipping, censoring, and range compression instantly | Does not identify *which* feature is responsible for the error |
| Naturally pairs with $R^2$, RMSE, and MAE annotations | Sensitive to axis aspect ratio distortion if axes aren't matched |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #21](https://img.shields.io/badge/Graph-%2321-10B981?style=for-the-badge)
- [Use: Model Evaluation](https://img.shields.io/badge/Use-Model%20Evaluation-8B5CF6?style=for-the-badge)
- [scikit-learn `PredictionErrorDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
- [scikit-learn Regression Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
- [Matplotlib `scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)
