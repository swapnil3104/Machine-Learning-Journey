# 📘 Theory: Validation Curve

![Validation Curve](../../assets/30_validation_curve.png)

## 1. Definition

A **Validation Curve** plots a model's **training score** and **cross-validation score** against a sequence of values for a **single hyperparameter**, holding the training dataset size and all other hyperparameters constant.

## 2. Why It Is Important

Hyperparameters control **effective model capacity** (hypothesis space size). Setting them too restrictively induces **high bias**; setting them too loosely induces **high variance**. A validation curve provides an interpretable 1D slice of the hyperparameter landscape so practitioners can tune knowingly rather than blindly copying grid-search winners.

## 3. Information Represented

| Component | Meaning |
|---|---|
| **Left regime** | Typically low complexity (or high complexity for inverse params like `alpha`, `k`). |
| **Right regime** | Opposite complexity extreme. |
| **CV peak / plateau** | Optimal complexity region generalizing best to unseen folds. |
| **Train–CV divergence point** | Exact threshold where additional flexibility starts fitting noise. |
| **Shaded std band** | Cross-fold uncertainty at each hyperparameter value. |

## 4. Axes Definition

- **X-Axis:** Single hyperparameter value $\lambda$ (linear scale for counts like `max_depth`, `n_neighbors`; **logarithmic scale** for multiplicative parameters like `C`, `alpha`, `gamma`, `learning_rate`).
- **Y-Axis:** Cross-validated metric (Accuracy, F1, ROC-AUC, $R^2$, RMSE, Log-Loss).

## 5. Key Components & Terminology

- **Model Complexity:** Effective degrees of freedom available to fit data.
- **Regularization Parameter:** Knob penalizing complexity (note direction: **higher `alpha` = simpler model**, whereas **higher `C` = more complex model**!).
- **One-Standard-Error (1-SE) Rule:** Choosing the simplest model within $1 \cdot \text{SE}$ of the maximum CV score.
- **Bias–Variance Trade-off:** Classic inverted-U shape for CV score vs. monotonic rise for training score.
- **Hyperparameter Interaction:** Changes in one knob (e.g., `gamma`) can shift the optimal value of another (e.g., `C`).

## 6. Mathematical Formulation

Given a fixed training set $\mathcal{D}$ partitioned into $F$ folds, for each hyperparameter value $\lambda \in \Lambda$:

$$\bar{S}_{\text{train}}(\lambda) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{train}}^{(f)}, \; \hat{h}_\lambda^{(f)}\right)$$

$$\bar{S}_{\text{cv}}(\lambda) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{val}}^{(f)}, \; \hat{h}_\lambda^{(f)}\right)$$

Standard error of the CV mean across $F$ folds:

$$\text{SE}(\lambda) = \frac{1}{\sqrt{F}} \sqrt{\frac{1}{F-1} \sum_{f=1}^{F} \big(S_{\text{cv}}^{(f)}(\lambda) - \bar{S}_{\text{cv}}(\lambda)\big)^2}$$

The **1-SE rule** picks the least complex $\lambda$ satisfying:

$$\bar{S}_{\text{cv}}(\lambda) \ge \max_{\lambda' \in \Lambda} \bar{S}_{\text{cv}}(\lambda') - \text{SE}(\lambda^*)$$

For **Ridge Regression**, increasing $\alpha$ directly shrinks coefficient norms:

$$\hat{\beta}(\alpha) = \arg\min_\beta \left\{ \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2 \right\}$$

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical Perspective:** Traces the **regularization path** (model selection curve), trading in-sample goodness-of-fit against effective degrees of freedom (analogous to AIC/BIC/GCV).
- **ML Perspective:** Directly visualizes the **optimal bias–variance balance** for a single architectural or regularization control.

## 8. Assumptions

1. Other hyperparameters are held at **reasonable defaults** (severe misconfiguration elsewhere can flatten the curve).
2. All preprocessing steps sit inside a `Pipeline` so no fold leakage occurs.
3. Metric matches the business objective (e.g., F1 or PR-AUC for imbalanced data).
4. Log-scale spacing is used for multiplicative parameters.

## 9. Advantages & Limitations

### Advantages
- Immediately interpretable inverted-U visualization of bias vs. variance.
- Helps verify whether a search range is wide enough before full grid search.
- Shows stability (plateau width) around the optimum, not just a single point score.

### Limitations
- **Only 1D:** Misses **2-way or higher-order interactions** (e.g., `C` and `gamma` in RBF SVM, or `learning_rate` and `n_estimators` in boosting). Use [Hyperparameter Comparison](../05_Hyperparameter_Comparison/README.md) for multi-parameter tuning.
- Evaluating $M$ values across $F$ folds requires $M \times F$ model fits.
- Optimizing heavily on the same CV folds yields slightly optimistic final performance (use **nested CV** or a holdout test set for unbiased evaluation).

---

## 🔗 Official Documentation & References

- [Scikit-learn: validation_curve](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.validation_curve.html)
- [Scikit-learn: ValidationCurveDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ValidationCurveDisplay.html)
- [Scikit-learn User Guide: Validation Curves](https://scikit-learn.org/stable/modules/learning_curve.html#validation-curve)
