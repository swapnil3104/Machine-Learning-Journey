# 🧠 Theory: SHAP Summary Plot (Beeswarm & Bar)

![SHAP Summary Plot](../../assets/48_shap_summary_plot.png)

## 1. Definition

**SHAP (SHapley Additive exPlanations)** adapts **Shapley values** from cooperative game theory to machine learning explainability. Features are treated as "players" cooperating to produce the model's prediction (the "payout") relative to the baseline expected prediction $\mathbb{E}[f(X)]$. A **SHAP Summary Plot** aggregates thousands of local Shapley vectors into a single global beeswarm or bar visualization.

## 2. Why It Matters

Standard global importance plots (MDI, Permutation) collapse a feature's entire behavior into a single unsigned scalar. A SHAP summary plot simultaneously answers:
1. **Which** features matter most globally?
2. **In which direction** do high and low values move predictions?
3. **How consistent** is the effect across instances (tight cluster vs. long tail)?

## 3. Information Represented

- **Y-axis:** Features ordered top-to-bottom by mean absolute SHAP value $\frac{1}{n}\sum_i |\phi_{i,j}|$.
- **X-axis:** Signed Shapley value $\phi_{i,j}$ (in model output units: target units for regression, probability or log-odds for classification).
- **Color:** Normalized raw feature value $x_{i,j}$ (low = blue, high = red; missing = gray).
- **Vertical spread (jitter):** Density of observations sharing similar SHAP values (violin-like packing).

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **Base Value ($\phi_0$)** | Expected model output over the background dataset, $\mathbb{E}[f(X)]$. |
| **Shapley Value ($\phi_{i,j}$)** | Fair marginal contribution of feature $j$ to instance $i$'s prediction relative to $\phi_0$. |
| **Coalition ($S$)** | Subset of features assumed to be "known" when evaluating a value function $f_x(S)$. |
| **Background Dataset** | Reference distribution used to marginalize out absent features. |
| **TreeSHAP** | Exact polynomial-time algorithm for decision trees and ensembles. |
| **KernelSHAP** | Model-agnostic approximation via weighted local linear regression on binary coalition masks. |

## 5. Mathematical Formulas

### Exact Shapley Value

$$\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|! \, (|F| - |S| - 1)!}{|F|!} \left[ f_x(S \cup \{j\}) - f_x(S) \right]$$

### Four Cooperative Game Theory Axioms

1. **Efficiency (Local Accuracy):** $\sum_{j=1}^{|F|} \phi_j = f(x) - \mathbb{E}[f(X)]$
2. **Symmetry:** If $f_x(S \cup \{i\}) = f_x(S \cup \{j\})$ for all $S$, then $\phi_i = \phi_j$.
3. **Dummy (Null Player):** If $f_x(S \cup \{j\}) = f_x(S)$ for all $S$, then $\phi_j = 0$.
4. **Additivity:** For $f = f_1 + f_2$, $\phi_j(f) = \phi_j(f_1) + \phi_j(f_2)$.

### KernelSHAP Weighting Kernel

$$\pi_x(z') = \frac{M - 1}{\binom{M}{|z'|} \, |z'| \, (M - |z'|)}$$

Where $M = |F|$ is the total number of features and $|z'|$ is the number of active features in coalition mask $z'$.

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Conditional/interventional expectation decomposition of $f(x) - \mathbb{E}[f(X)]$ across all feature subsets. Satisfies exact additive decomposition. |
| **Machine Learning** | Explains **the model's learned function** $f$, not the underlying causal data-generating process. |

## 7. Key Assumptions

1. **Additive feature attribution model:** $g(z') = \phi_0 + \sum_{j=1}^{M} \phi_j z'_j$ exactly matches $f(x)$ when all features are present.
2. **Value function definition:** Interventional SHAP assumes independence when replacing missing features; conditional/path-dependent SHAP follows the empirical/tree-split joint distribution.
3. **Background representativeness:** $\phi_0$ and marginal contributions depend heavily on the chosen background sample.

## 8. Advantages & Limitations

### Advantages
- Only local attribution method backed by the uniqueness theorem of Shapley axioms.
- Unified view of global importance, directionality, skewness, and outliers.
- Exact and fast for tree ensembles via `TreeExplainer`.
- Works in regression, binary, and multi-class settings.

### Limitations
- **Slow for non-tree models:** `KernelExplainer` scales poorly with many features and samples.
- **Correlated feature ambiguity:** Interventional SHAP can evaluate unrealistic feature combinations; conditional SHAP can assign credit to unused correlated features.
- **Not causal:** High SHAP values reflect correlation learned by the model, not causal intervention effects.
- **Susceptible to adversarial manipulation** if background distribution is poorly chosen.

---

## 🔗 Official Documentation & References

- [SHAP Documentation — Beeswarm Plot](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/beeswarm.html)
- [Lundberg & Lee (2017): A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [Lundberg et al. (2020): From Local Explanations to Global Understanding (TreeSHAP)](https://www.nature.com/articles/s42256-019-0138-9)
