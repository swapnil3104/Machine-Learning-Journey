# 🧠 Theory: Permutation Importance

![Permutation Importance](../../assets/47_permutation_importance.png)

## 1. Definition

**Permutation Importance** (also known as **Mean Decrease in Accuracy (MDA)** or **Model Reliance**) quantifies how much a trained model's predictive performance depends on a feature $j$ by measuring the drop in evaluation score after randomly permuting feature $j$'s values across observations, thereby breaking its association with both the target $y$ and all other features $X_{-j}$.

## 2. Why It Matters

Unlike split-based tree importances (MDI), permutation importance:
- Directly measures contribution to **generalization performance** on unseen data.
- Applies uniformly to **any model class** (trees, neural networks, kernel methods, pipelines).
- Supports **arbitrary evaluation metrics** aligned with the business objective.

## 3. Information Represented

- **X-axis:** Score decrease $s - s_{j,r}$ (baseline minus permuted score). Larger positive values indicate stronger reliance.
- **Y-axis:** Features sorted by mean or median importance.
- **Boxplot / Error Bars:** Spread of score drops across $K$ random permutations, representing estimation variance.
- **Reference Line ($x = 0$):** Threshold separating genuinely helpful features (strictly right of zero) from noise (overlapping zero).

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **Baseline Score ($s$)** | Unperturbed model score on evaluation set $(X, y)$. |
| **Permuted Matrix ($\tilde{X}^{(j,r)}$)** | Copy of $X$ with column $j$ randomly shuffled in repeat $r$. |
| **Repeats ($K$)** | Number of independent random shuffles per feature to reduce Monte Carlo noise. |
| **Scoring Function ($S$)** | Higher-is-better metric (e.g., `r2`, `roc_auc`, `neg_mean_squared_error`). |
| **Marginal Permutation** | Shuffling $X_j$ independently of $X_{-j}$ (standard `sklearn` implementation). |

## 5. Mathematical Formulas

Let $f$ be a fixed trained model, $D = \{(x_i, y_i)\}_{i=1}^n$ be the held-out dataset, and $\pi_r$ be a random permutation of indices $\{1, \dots, n\}$.

- **Baseline Score:**
  $$s = S(y, f(X))$$

- **Single-Repeat Drop:**
  $$d_{j,r} = s - S\!\left(y, f\!\left(X_{-j}, \pi_r(X_j)\right)\right)$$

- **Mean Permutation Importance:**
  $$I_j = \frac{1}{K} \sum_{r=1}^{K} d_{j,r}$$

- **Standard Deviation Across Repeats:**
  $$\sigma_j = \sqrt{\frac{1}{K - 1} \sum_{r=1}^{K} (d_{j,r} - I_j)^2}$$

- **Signal-to-Noise Check:** Features are commonly considered reliably useful when $I_j > 2\sigma_j$ (or the full boxplot sits clearly above $0$).

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Approximates conditional loss increase under break of joint dependence between $X_j$ and $(Y, X_{-j})$, without refitting. Equivalent to Fisher–Rudin–Dominici *Model Reliance*. |
| **Machine Learning** | Measures **how much a specific fitted model relies on feature $j$** to produce accurate predictions on the evaluated distribution. |

## 7. Key Assumptions

1. **Feature Independence (for realistic perturbations):** Independent shuffling can synthesize impossible rows (e.g., `height = 195cm, weight = 12kg`, or `pregnant = Yes, biological_sex = Male`).
2. **Fixed Model:** Does not account for how a retrained model would redistribute weight if feature $j$ were permanently removed.
3. **Representative Evaluation Set:** Small or distribution-shifted validation sets produce noisy or misleading rankings.

## 8. Advantages & Limitations

### Advantages
- Model-agnostic and metric-agnostic.
- Unbiased with respect to feature cardinality when evaluated on held-out data.
- Captures feature interactions automatically (shuffling $X_j$ destroys both main effects and all interactions involving $X_j$).
- Does not require retraining the model.

### Limitations
- **Multicollinearity dilution:** Redundant features compensate for each other, shrinking both scores.
- **Off-manifold extrapolation:** Evaluates the model in low-density regions of feature space.
- **Computational cost:** Requires $p \times K$ inference passes over the evaluation set.
- **No directionality or locality:** Returns a single positive/zero global summary per feature.

---

## 🔗 Official Documentation & References

- [Scikit-learn `permutation_importance` API](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html)
- [Scikit-learn User Guide: Permutation Importance vs. Random Forest MDI](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html)
- [Interpretable ML Book: Permutation Feature Importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html)
