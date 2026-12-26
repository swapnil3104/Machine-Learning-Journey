# 📘 Theory: Learning Curve

![Learning Curve](../../assets/29_learning_curve.png)

## 1. Definition

A **Learning Curve** is a diagnostic plot showing a model's performance (score or error) on both the **training set** and a **cross-validation set** as a function of the **number of training examples $m$**.

## 2. Why It Is Important

Adding more data is expensive (labeling, storage, compute), while changing model architecture or regularization is cheap. Learning curves give empirical proof of whether a model is **data-limited (high variance)** or **capacity-limited (high bias)** before you commit engineering or labeling budgets.

## 3. Information Represented

| Visual Feature | Interpretation |
|---|---|
| **Training score at small $m$** | Ease of memorizing tiny subsets (usually near-perfect). |
| **CV score slope at max $m$** | Marginal return on adding more training examples. |
| **Asymptotic convergence level** | Estimated upper bound of the model family given current features. |
| **Train–CV gap at max $m$** | Remaining variance / overfitting. |
| **Shaded std band width** | Sensitivity of performance to random sampling of folds. |

## 4. Axes Definition

- **X-Axis:** Number of training samples $m$ (or fraction of total training data, e.g., $10\%$ to $100\%$).
- **Y-Axis:** Evaluation metric — either a **score** (Accuracy, F1, $R^2$, ROC-AUC: higher is better) or an **error/loss** (RMSE, MAE, Log-Loss: lower is better).

## 5. Key Components & Terminology

- **High Bias (Underfitting):** Model makes overly simplistic assumptions; both curves flatten quickly at poor performance.
- **High Variance (Overfitting):** Model fits training noise; large persistent gap between training and CV curves.
- **Desired Error / Bayes Error ($\sigma^2$):** Theoretical minimum error achievable by any predictor due to inherent noise in the data-generating process.
- **Sample Complexity:** Number of training examples needed for expected error to reach within $\epsilon$ of the model's asymptotic optimum.
- **Power-Law Scaling:** For many ML/DL models, error decays roughly as $E(m) \approx a \cdot m^{-b} + c$.

## 6. Mathematical Formulation

Consider an estimator trained on $m$ i.i.d. samples using $F$-fold cross-validation. For each fold $f \in \{1, \dots, F\}$:

$$\bar{S}_{\text{train}}(m) = \frac{1}{F} \sum_{f=1}^{F} S_{\text{train}}^{(f)}(m), \qquad \sigma_{\text{train}}(m) = \sqrt{\frac{1}{F} \sum_{f=1}^{F} \big(S_{\text{train}}^{(f)}(m) - \bar{S}_{\text{train}}(m)\big)^2}$$

$$\bar{S}_{\text{cv}}(m) = \frac{1}{F} \sum_{f=1}^{F} S_{\text{cv}}^{(f)}(m), \qquad \sigma_{\text{cv}}(m) = \sqrt{\frac{1}{F} \sum_{f=1}^{F} \big(S_{\text{cv}}^{(f)}(m) - \bar{S}_{\text{cv}}(m)\big)^2}$$

Via the **Bias–Variance Decomposition** for squared error at test point $x$:

$$\mathbb{E}_{\mathcal{D}_m}\!\left[(y - \hat{f}_m(x))^2\right] = \text{Bias}^2\!\big(\hat{f}_m(x)\big) + \text{Var}\!\big(\hat{f}_m(x)\big) + \sigma^2$$

Empirically, the **generalization gap** narrows as $m$ grows:

$$\lim_{m \to \infty} \big[\bar{S}_{\text{train}}(m) - \bar{S}_{\text{cv}}(m)\big] \to 0$$

And **asymptotic error** approaches the empirical power law:

$$\text{Error}_{\text{cv}}(m) \approx \text{Error}_\infty + \alpha \, m^{-\beta} \qquad (\beta > 0)$$

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical Perspective:** Learning curves illustrate the **consistency** and **finite-sample efficiency** of an estimator. High variance corresponds to a slow convergence rate in sample size $m$; high bias corresponds to a non-zero asymptotic approximation error.
- **ML Perspective:** Learning curves serve as a **decision matrix** separating data problems from modeling/feature problems.

## 8. Assumptions

1. Training subsets are **representative** (use stratified sampling for classification and `shuffle=True` when data is ordered!).
2. The validation fold remains **fixed in size and distribution** across increasing training sizes $m$.
3. Preprocessing (scaling, encoding, feature selection) is wrapped inside a `Pipeline` so no leakage occurs during CV.
4. For time-series data, use `TimeSeriesSplit` rather than random/shuffled K-fold.

## 9. Advantages & Limitations

### Advantages
- Model-agnostic: works for iterative **and** non-iterative estimators.
- Directly answers whether more data collection is worth the cost.
- Shows fold-level variance via shaded uncertainty bands.
- Cleanly separates underfitting from overfitting.

### Limitations
- **Computationally expensive:** Trains $F \times K$ separate models (e.g., 5 folds × 10 sizes = 50 fits).
- Assumes new data will follow the **same distribution** as existing data (does not capture domain shift gains).
- Uses only a fixed hyperparameter configuration; a poorly tuned model may look bias-limited until tuned via a [Validation Curve](../04_Validation_Curve/README.md).

---

## 🔗 Official Documentation & References

- [Scikit-learn: learning_curve](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html)
- [Scikit-learn User Guide: Plotting Learning Curves](https://scikit-learn.org/stable/modules/learning_curve.html)
- [Scikit-learn: LearningCurveDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LearningCurveDisplay.html)
