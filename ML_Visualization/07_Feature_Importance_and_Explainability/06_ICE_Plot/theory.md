# 🧠 Theory: ICE Plot (Individual Conditional Expectation)

![ICE Plot](../../assets/51_ice_plot.png)

## 1. Definition

An **Individual Conditional Expectation (ICE)** plot disaggregates the global Partial Dependence Plot (PDP) by displaying **one functional curve per individual observation** $i$. Each curve traces how the model's prediction for instance $i$ changes when feature subset $S$ is varied across its grid while all other features $x_{i,C}$ remain fixed.

## 2. Why It Matters

PDPs summarize the *mean* effect across the entire population. When interactions are strong—especially opposing interactions—the average can completely misrepresent individual behavior. ICE plots restore instance-level resolution so practitioners can spot **heterogeneity**, **subpopulations**, and **non-additive interactions** immediately.

## 3. Information Represented

- **X-axis:** Grid of values for feature $j$.
- **Y-axis (ICE):** Predicted outcome $\hat{f}(x_j, x_{i,C})$ for each observation $i$.
- **Y-axis (c-ICE):** Change in predicted outcome relative to an anchor value $x^*$, i.e., $\hat{f}(x_j, x_{i,C}) - \hat{f}(x^*, x_{i,C})$.
- **Thick overlay line:** The global PDP average.

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **ICE Curve ($\hat{f}_S^{(i)}$)** | Individual response trajectory for row $i$. |
| **Anchor Point ($x^*$)** | Reference x-value where all c-ICE curves are pinned to `0` (usually minimum observed value). |
| **Parallelism** | Curves move up/down together by the same amount → pure additive effect. |
| **Heterogeneity / Crossing** | Curves diverge or reverse slope across instances → interaction effect. |
| **d-ICE (Derivative ICE)** | Plot of $\frac{\partial \hat{f}_S^{(i)}}{\partial x_j}$ to detect interaction inflection points precisely. |

## 5. Mathematical Formulas

### Individual Conditional Expectation

$$\hat{f}_S^{(i)}(x_S) = \hat{f}\!\left(x_S, \, x_{i,C}\right), \quad i = 1, \dots, n$$

### Relationship to PDP

$$\hat{f}_S^{\text{PDP}}(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}_S^{(i)}(x_S)$$

### Centered ICE (c-ICE)

$$\hat{f}_{\text{c-ICE}}^{(i)}(x_S) = \hat{f}\!\left(x_S, \, x_{i,C}\right) - \hat{f}\!\left(x^*, \, x_{i,C}\right)$$

### Derivative ICE (d-ICE)

$$\hat{g}_S^{(i)}(x_S) = \frac{\partial \hat{f}(x_S, x_{i,C})}{\partial x_S}$$

If $\hat{g}_S^{(i)}(x_S)$ varies across $i$ at a fixed $x_S$, the model contains an interaction involving $X_S$.

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Visualizes **heterogeneous conditional response curves** (effect modification / interaction) across baseline covariate profiles $x_{i,C}$. |
| **Machine Learning** | Evaluates the learned function $\hat{f}$ along 1D slices parallel to axis $X_S$, passing through observed data points. |

## 7. Key Assumptions

1. **Feature Independence (off-manifold risk):** Moving row $i$ horizontally along $x_j$ while keeping $x_{i,C}$ fixed can enter unrealistic regions of feature space.
2. **Readable Subsample:** Plotting a random subsample preserves distributional shape while avoiding visual overplotting.

## 8. Advantages & Limitations

### Advantages
- Exposes **opposing subgroups** and **interactions** invisible to PDP.
- Very intuitive once explained ("each line is one customer/house/patient").
- Model-agnostic and works for both classification and regression.
- Directly links global behavior (PDP) to individual behavior (ICE).

### Limitations
- **Visual clutter** on large datasets without subsampling and transparency.
- **Does not automatically label** *which* other feature causes lines to diverge (unlike SHAP Dependence Plot coloring).
- Shares PDP's **off-manifold extrapolation** limitation under strong feature correlation.

---

## 🔗 Official Documentation & References

- [Scikit-learn `PartialDependenceDisplay` (`kind="both"`, `centered=True`)](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.PartialDependenceDisplay.html)
- [Interpretable ML Book: Individual Conditional Expectation (ICE)](https://christophm.github.io/interpretable-ml-book/ice.html)
