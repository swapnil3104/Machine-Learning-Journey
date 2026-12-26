# 🧠 Theory: Feature Importance Plot (MDI / Gain)

![Feature Importance Plot](../../assets/46_feature_importance_plot.png)

## 1. Definition

A **Feature Importance Plot** visualizes a scalar score assigned to each input feature representing its relative contribution to a fitted predictive model. In tree-based models, the most common built-in definition is **Mean Decrease in Impurity (MDI)** (also called **Gini importance** in classification or **mean decrease in variance** in regression). In gradient boosted trees (XGBoost, LightGBM, CatBoost), variants include **Gain**, **Split Weight (Frequency)**, and **Cover**.

## 2. Why It Matters

- **Fast structural summary:** Requires zero additional model evaluations after fitting.
- **Pipeline auditing:** Immediately surfaces suspiciously dominant features (often data leakage) or dead features (zero splits).
- **Dimensionality reduction baseline:** Guides initial pruning when working with hundreds or thousands of candidate predictors.

## 3. Information Represented

- **X-axis:** Normalized importance score (unitless, summing to $1.0$ for `sklearn` MDI), or raw total/average gain for boosting frameworks.
- **Y-axis:** Feature names sorted in descending order of importance from top to bottom.
- **Error bars (recommended):** Standard deviation of importance across individual trees in the ensemble, measuring split stability.
- **Color (optional):** Grouping by feature domain, dtype, or importance tier.

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **Impurity $I(t)$** | Measure of target heterogeneity at node $t$ (Gini index, Shannon entropy, or MSE/variance). |
| **Weighted Impurity Decrease $\Delta I(t)$** | Reduction in impurity weighted by the fraction of training samples reaching node $t$. |
| **Weight (Frequency)** | Number of times a feature is used to split a node across all trees. |
| **Gain** | Average (or total) loss reduction contributed by splits on a feature. |
| **Cover** | Number of samples (or Hessian sum in XGBoost) affected by splits on a feature. |
| **Normalization** | Rescaling all feature scores so $\sum_{j=1}^p \widetilde{\text{Imp}}(j) = 1$. |

## 5. Mathematical Formulas

### Node Impurity Measures

- **Gini Index (Classification):**
  $$I_{\text{Gini}}(t) = 1 - \sum_{c=1}^{C} p(c \mid t)^2$$

- **Shannon Entropy (Classification):**
  $$I_{\text{Entropy}}(t) = -\sum_{c=1}^{C} p(c \mid t) \log_2 p(c \mid t)$$

- **Mean Squared Error / Variance (Regression):**
  $$I_{\text{MSE}}(t) = \frac{1}{N_t} \sum_{i \in t} (y_i - \bar{y}_t)^2$$

### Weighted Impurity Decrease at Split $t$

$$\Delta I(t) = \frac{N_t}{N} \left( I(t) - \frac{N_{t_L}}{N_t} I(t_L) - \frac{N_{t_R}}{N_t} I(t_R) \right)$$

### Ensemble MDI Importance for Feature $j$

$$\text{Imp}_{\text{MDI}}(j) = \frac{1}{M} \sum_{m=1}^{M} \sum_{t \in T_m : \, f(t) = j} \Delta I(t)$$

### Boosting Gain (XGBoost Second-Order Approximation)

$$\text{Gain}(t) = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

Where $G$ and $H$ are sums of first- and second-order gradients, $\lambda$ is the $L_2$ regularization term, and $\gamma$ is the minimum loss reduction penalty.

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Measures in-sample variance or deviance reduction attributed to conditioning on $X_j$ in a greedy recursive partitioning scheme. Not a hypothesis test ($p$-value) and not causal. |
| **Machine Learning** | Measures how heavily the fitted tree structure relied on $X_j$ to partition the training data and lower the training objective. |

## 7. Key Assumptions

1. **Additive split attribution:** Credit for a split is attributed exclusively to the splitting feature $f(t)$, ignoring upstream splits that conditioned the node.
2. **Equal split opportunity (violated in practice):** Assumes each feature has a comparable chance of being chosen under the null hypothesis—severely violated when mixing binary, categorical, and continuous features.
3. **Training distribution reflects generalization:** Assumes splits that reduce training impurity also generalize to unseen data (often false for deep, unregularized trees).

## 8. Advantages & Limitations

### Advantages
- Computationally free after training (already stored in fitted trees).
- Works naturally with nonlinearities and interactions present in tree models.
- Always non-negative and sums to $1$, making relative comparisons visually simple.

### Limitations
- **High-cardinality bias:** Favors continuous variables and categorical variables with many unique levels, even pure random noise.
- **Training-set bias:** Overfitted trees inflate importance of noise features used near deep leaves.
- **Collinearity distortion:** Correlated features share credit arbitrarily (in Random Forests) or one masks the other completely (in greedy Boosting).
- **No directionality:** Cannot distinguish positive effects from negative effects.
- **Incomparable across different algorithms:** Gini importance from a Random Forest is not on the same scale as XGBoost split weight.

---

## 🔗 Official Documentation & References

- [Scikit-learn: Feature Importances with a Forest of Trees](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html)
- [XGBoost Feature Importance Types (`weight`, `gain`, `cover`)](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBModel.feature_importances_)
- [LightGBM `feature_importance()` Documentation](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html#lightgbm.Booster.feature_importance)
