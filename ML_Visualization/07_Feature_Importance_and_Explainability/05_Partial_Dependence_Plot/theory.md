# 🧠 Theory: Partial Dependence Plot (PDP)

![Partial Dependence Plot](../../assets/50_partial_dependence_plot.png)

## 1. Definition

A **Partial Dependence Plot (PDP)** visualizes the **marginal effect** that one or two features $X_S$ have on the predicted outcome of a fitted machine learning model $\hat{f}$. It answers the counterfactual question: *"If every observation in the dataset were forced to take value $X_S = x_S$, what would the model predict on average?"*

## 2. Why It Matters

PDPs bridge the gap between complex black-box ensembles and human-readable functional relationships (linear, logarithmic, saturating, step-wise, or U-shaped). They are widely used in regulated industries (finance, insurance, healthcare) to verify monotonicity and reasonableness.

## 3. Information Represented

- **X-axis (1D):** Grid of values for feature $j$, typically spanned between low/high percentiles (e.g., 2nd to 98th) with decile rug ticks indicating sample density.
- **Y-axis (1D):** Mean predicted response $\hat{f}_S(x_S)$ (target units for regression, probability or log-odds for classification).
- **2D PDP:** X and Y represent two features $(x_1, x_2)$; color/contours represent mean predicted response.

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **Set of Interest ($S$)** | Indices of the 1 or 2 features being plotted. |
| **Complement Set ($C$)** | All remaining features marginalized out during averaging. |
| **Grid Resolution** | Number of evaluation points spaced across the range of $X_S$. |
| **Decile Rug / Ticks** | Short vertical marks along the x-axis marking empirical data percentiles. |
| **Marginal Distribution $\mathbb{P}(X_C)$** | Unconditional distribution used when replacing $X_S$ across all rows. |

## 5. Mathematical Formulas

### Continuous Marginal Expectation

$$\hat{f}_S(x_S) = \mathbb{E}_{X_C}\!\left[ \hat{f}(x_S, X_C) \right] = \int \hat{f}(x_S, x_C) \, d\mathbb{P}(x_C)$$

### Empirical Monte Carlo Estimator

$$\hat{f}_S(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}\!\left(x_S, \, x_{i,C}\right)$$

### Tree-Based Recursion Shortcut (`method="recursion"`)

For decision trees, Scikit-learn can compute the exact PDP in a single weighted tree traversal **without** creating $G \times n$ synthetic rows—dramatically faster for large datasets (available for `GradientBoosting*`, `HistGradientBoosting*`, and `DecisionTree*`).

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Equivalent to **G-computation / marginal standardization** *if and only if* there is no unmeasured confounding and the model is correctly specified. Otherwise strictly non-causal. |
| **Machine Learning** | Evaluates the expected prediction surface of the fitted estimator $\hat{f}$ under independent feature perturbation. |

## 7. Key Assumptions

1. **Independence ($X_S \perp X_C$):** The single most critical assumption. Strong correlations force the estimator into impossible off-manifold regions.
2. **Homogeneous Effect Direction:** Averaging is only fully informative when individual observations move in roughly the same direction (check with ICE curves!).
3. **Dense Data Support:** Flat or jagged curve segments in sparse tail regions should not be over-interpreted.

## 8. Advantages & Limitations

### Advantages
- Very simple, intuitive visual interpretation for any audience.
- Model-agnostic and works for both regression and classification.
- Direct interpretation in target units (or predicted probabilities).
- Fast recursion algorithm available for gradient boosted trees.

### Limitations
- **Feature independence assumption:** Breaks down with highly correlated predictors.
- **Maximum of 2 features** can be displayed simultaneously.
- **Hides heterogeneity:** Positive and negative individual slopes cancel each other out.
- **Silent extrapolation:** Evaluates regions where few or no training examples exist.

---

## 🔗 Official Documentation & References

- [Scikit-learn `PartialDependenceDisplay` API](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.PartialDependenceDisplay.html)
- [Scikit-learn User Guide: Partial Dependence and ICE Plots](https://scikit-learn.org/stable/modules/partial_dependence.html)
- [Interpretable ML Book: Partial Dependence Plot (PDP)](https://christophm.github.io/interpretable-ml-book/pdp.html)
