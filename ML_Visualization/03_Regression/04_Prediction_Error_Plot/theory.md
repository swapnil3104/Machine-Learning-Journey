# 📚 Theory: Prediction Error Plot

![Prediction Error Plot](../../assets/24_prediction_error_plot.png)

## 1. Definition

A **Prediction Error Plot** is a regression calibration diagnostic that graphs actual target values $y_i$ against predicted values $\hat{y}_i$ alongside:
1. The **identity line** ($\hat{y} = y$), representing an ideal error-free predictor.
2. The **best-fit linear trend** between actual and predicted values, quantifying global bias and slope mismatch.
3. Optional **vertical error segments** connecting each point $(y_i, \hat{y}_i)$ to $(y_i, y_i)$.

## 2. Why It Is Important

RMSE and MAE compress errors into single scalars, hiding whether errors come from **random noise**, **constant offset**, or **slope compression** (under-predicting highs and over-predicting lows). The Prediction Error Plot visually separates those three failure modes.

## 3. Information Represented & Axes

| Element | Meaning |
| :--- | :--- |
| **X-Axis** | Actual target $y_i$ (or predicted $\hat{y}_i$ in `sklearn`'s convention) |
| **Y-Axis** | Predicted target $\hat{y}_i$ (or actual $y_i$) |
| **Identity Line ($45^\circ$)** | Perfect calibration locus where $e_i = 0$ |
| **Best-Fit Line** | Empirical average prediction as a linear function of $y$ |
| **Vertical Drop Lines** | Magnitude & direction of individual prediction errors $e_i = \hat{y}_i - y_i$ |

## 4. Components & Terminology

- **Calibration-in-the-Large (Intercept Bias):** Difference between average predicted and average actual value, $\bar{\hat{y}} - \bar{y}$.
- **Calibration Slope ($\beta_1$):** Measures whether the predicted range expands or shrinks relative to the true range.
- **Identity Gap:** Geometric angle and vertical offset between the best-fit line and the $45^\circ$ diagonal.

## 5. Mathematical Formulas

If we fit $\hat{y} = \beta_0 + \beta_1 y$:

$$
\beta_1 = r_{y,\hat{y}} \frac{\sigma_{\hat{y}}}{\sigma_y}, \qquad
\beta_0 = \bar{\hat{y}} - \beta_1 \bar{y}
$$

Notice why **noise automatically flattens $\beta_1$** even for an optimal predictor! Suppose the Bayes-optimal predictor satisfies $E[Y \mid \hat{Y}] = \hat{Y}$ (perfectly calibrated in the *other* direction). Then $\text{Cov}(Y, \hat{Y}) = \text{Var}(\hat{Y})$, so:

$$
\beta_1 = \frac{\text{Var}(\hat{Y})}{\text{Var}(Y)} = R^2 < 1
$$

> **Subtle theoretical insight!** For a *Bayes-optimal* model with $R^2 = 0.70$:
> - Regressing **$\hat{y}$ on $y$** yields slope $\approx 0.70 < 1$ (attenuation appears normal!).
> - Regressing **$y$ on $\hat{y}$** yields slope $\approx 1.00$ (true calibration slope!).

## 6. Statistical vs Machine Learning Interpretation

- **Statistical view:** Distinguishes *weak calibration* (slope of $y$ on $\hat{y}$ equals `1`, intercept equals `0`) from *discrimination/explained variance* ($R^2$).
- **ML view:** Compares how regularization strength (`alpha`, `max_depth`, `weight_decay`) trades variance (scatter width) against bias (slope mismatch).

## 7. Underlying Assumptions

- Meaningful continuous target scale.
- Equal X/Y scaling (`aspect='equal'`) for honest visual comparison of the two lines.
- Out-of-sample predictions so $R^2$ and slope reflect true generalization.

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Visually separates bias, slope shrinkage, and scatter | Vertical error segments clutter plots when $n > 200$ |
| Immediately communicates $R^2$ and calibration quality | Direction of best-fit regression ($y$ on $\hat{y}$ vs $\hat{y}$ on $y$) changes slope interpretation |
| Standard, stakeholder-friendly evaluation artifact | Does not directly expose non-constant variance as sharply as a [Residual Plot](../02_Residual_Plot/README.md) |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #24](https://img.shields.io/badge/Graph-%2324-10B981?style=for-the-badge)
- [Use: Calibration & Fit](https://img.shields.io/badge/Use-Calibration%20%26%20Fit-0EA5E9?style=for-the-badge)
- [scikit-learn `PredictionErrorDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PredictionErrorDisplay.html)
- [scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
