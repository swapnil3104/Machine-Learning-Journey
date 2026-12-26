# 📘 Theory: Hyperparameter Comparison

![Hyperparameter Comparison](../../assets/31_hyperparameter_comparison.png)

## 1. Definition

A **Hyperparameter Comparison** visualization (heatmap, grouped/ranked bar chart with error bars, scatter of score vs. compute, or parallel coordinates) displays the cross-validated performance of **multiple hyperparameter configurations** simultaneously across a multi-dimensional search space.

## 2. Why It Is Important

1D [Validation Curves](../04_Validation_Curve/README.md) vary one parameter at a time, implicitly assuming parameters act independently. In reality, machine learning hyperparameters exhibit strong **non-additive interactions**—for example:
- Lowering `learning_rate` in gradient boosting requires *more* `n_estimators`.
- Raising `gamma` in RBF SVM shifts the optimal `C`.
- Increasing `max_depth` in Random Forests pairs with larger `min_samples_leaf`.

Multi-parameter comparison plots expose these interactions, reveal stability regions, and quantify accuracy-vs-compute trade-offs.

## 3. Information Represented

| Element | Meaning |
|---|---|
| **Cell color / bar length** | Mean CV score $\bar{S}(\boldsymbol{\lambda})$ for configuration $\boldsymbol{\lambda}$. |
| **Error bars / std annotations** | Cross-fold variance $s(\boldsymbol{\lambda})$ measuring split stability. |
| **Spatial adjacency (heatmap)** | Sensitivity of performance to small perturbations in hyperparameters. |
| **Boundary clustering** | Signal that the search space is truncated and should be expanded. |
| **Time / size overlay** | Compute cost or model complexity trade-off. |

## 4. Axes Definition

- **2D Heatmap:**
  - **X-Axis:** Hyperparameter 1 (e.g., `gamma`, `min_samples_leaf`, `learning_rate`).
  - **Y-Axis:** Hyperparameter 2 (e.g., `C`, `max_depth`, `n_estimators`).
  - **Color:** Mean CV score (sequential colormap such as `viridis`, `YlGnBu`, `magma`).
- **Ranked Bar Chart:**
  - **X-Axis:** Mean CV score (±1 std error bar).
  - **Y-Axis:** Hyperparameter configuration labels ranked by score.

## 5. Key Components & Terminology

- **Grid Search:** Exhaustive Cartesian product $\Lambda_1 \times \Lambda_2 \times \dots \times \Lambda_d$.
- **Random Search:** Independent random sampling from parameter distributions (superior when effective dimensionality is low).
- **Bayesian / TPE Search (e.g., Optuna):** Sequential surrogate-guided sampling focusing on promising regions.
- **Interaction Ridge:** Diagonal band of high scores where two hyperparameters compensate for each other.
- **Nested Cross-Validation:** Outer CV estimates unbiased generalization; inner CV tunes hyperparameters.

## 6. Mathematical Formulation

We seek the hyperparameter vector $\boldsymbol{\lambda}^* \in \Lambda$ solving the **bilevel optimization problem**:

$$\boldsymbol{\lambda}^* = \arg\max_{\boldsymbol{\lambda} \in \Lambda} \; \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{val}}^{(f)}, \; \hat{h}\big(\mathcal{D}_{\text{train}}^{(f)}; \boldsymbol{\lambda}\big)\right)$$

For each tested configuration $\boldsymbol{\lambda}_i$, the **sample standard deviation** across $F$ folds is:

$$s_i = \sqrt{\frac{1}{F-1} \sum_{f=1}^{F} \big(S_i^{(f)} - \bar{S}_i\big)^2}$$

In multi-objective selection (balancing score vs. latency $T_i$), a configuration $\boldsymbol{\lambda}_a$ **Pareto-dominates** $\boldsymbol{\lambda}_b$ if:

$$\bar{S}_a \ge \bar{S}_b \quad \text{and} \quad T_a \le T_b$$

with at least one strict inequality.

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical Perspective:** Hyperparameter comparison performs **multiple hypothesis testing / model selection** over $|\Lambda|$ candidate models. As $|\Lambda|$ grows, the probability of finding a spurious high score due to fold noise increases (**optimism / winner's curse**).
- **ML Perspective:** Explores the empirical **loss/score surface** over architectural and regularization settings to select a robust, fast, high-performing model.

## 8. Assumptions

1. All configurations are evaluated on the **exact same CV splits** for fair paired comparison.
2. Preprocessing pipelines are fit **inside each fold** (never globally).
3. Scoring metric reflects the real-world task objective.
4. Compute-budgeted search covers plausible orders of magnitude (log-uniform for continuous scales).

## 9. Advantages & Limitations

### Advantages
- Captures **2-way and higher-order hyperparameter interactions**.
- Visually distinguishes **robust plateaus** from **brittle spikes**.
- Facilitates transparent trade-off analysis between score, variance, and runtime.

### Limitations
- Combinatorial explosion (**curse of dimensionality**) for dense grid searches.
- Heatmaps only visualize 2 parameters per slice (other params must be fixed or aggregated).
- Repeatedly inspecting the same CV splits risks **overfitting to validation folds**.

---

## 🔗 Official Documentation & References

- [Scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [Scikit-learn: RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- [Seaborn: heatmap()](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
