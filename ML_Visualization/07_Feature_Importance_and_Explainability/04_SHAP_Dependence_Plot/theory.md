# 🧠 Theory: SHAP Dependence Plot

![SHAP Dependence Plot](../../assets/49_shap_dependence_plot.png)

## 1. Definition

A **SHAP Dependence Plot** plots the relationship between a single input feature's raw value $x_j$ and its corresponding Shapley attribution $\phi_j$ across a dataset. Coloring points by a second feature $x_k$ exposes **two-way feature interactions** directly in the vertical dispersion.

## 2. Why It Matters

A SHAP summary plot shows *which* features matter and rough polarity, while a dependence plot reveals the **exact geometry** of the relationship: linear, step-function, saturating plateau, U-shape, threshold cliff, or context-dependent interaction.

## 3. Information Represented

- **X-axis:** Raw value of feature $j$ ($x_{i,j}$), often paired with a subtle histogram showing sample density.
- **Y-axis:** SHAP value $\phi_{i,j}$ (contribution to prediction relative to baseline).
- **Color:** Raw value of a second feature $x_{i,k}$ (auto-selected via maximum correlation/interaction heuristic, or manually chosen).
- **Vertical dispersion at fixed $x_j$:** Magnitude of interactions between $j$ and all other features.

## 4. Components & Terminology

| Term | Meaning |
|---|---|
| **Main Effect ($\Phi_{i,j,j}$)** | Contribution of feature $j$ alone, excluding interactions. |
| **Interaction Effect ($\Phi_{i,j,k}$)** | Joint contribution of features $j$ and $k$ beyond their additive effects. |
| **Zero Line ($\phi_j = 0$)** | Value where feature $j$ neither raises nor lowers the prediction relative to average. |
| **Inflection / Threshold** | Value of $x_j$ where the slope sharply changes (very common in tree models). |
| **Color Stratification** | Clean vertical separation of red and blue dots at a fixed $x_j$. |

## 5. Mathematical Formulas

### Exact SHAP Interaction Decomposition (TreeSHAP)

For any tree ensemble, the Shapley interaction index between features $j$ and $k$ ($j \ne k$) is:

$$\Phi_{j,k}(f, x) = \sum_{S \subseteq F \setminus \{j, k\}} \frac{|S|! \, (|F| - |S| - 2)!}{2 (|F| - 1)!} \, \nabla_{j,k}(S)$$

Where the discrete second-order difference is:

$$\nabla_{j,k}(S) = f_x(S \cup \{j, k\}) - f_x(S \cup \{j\}) - f_x(S \cup \{k\}) + f_x(S)$$

The diagonal **main effect** guarantees the row sums recover exact Shapley values:

$$\Phi_{j,j} = \phi_j - \sum_{k \ne j} \Phi_{j,k}$$

Thus, the vertical coordinate $\phi_{i,j}$ plotted on the dependence chart equals $\Phi_{i,j,j} + \sum_{k \ne j} \Phi_{i,j,k}$.

## 6. Statistical vs. Machine Learning Interpretation

| Perspective | Interpretation |
|---|---|
| **Statistical** | Analogous to a **partial residual / additive component plot** in a GAM, but automatically capturing arbitrary tree-learned interactions without parametric basis assumptions. |
| **Machine Learning** | Shows how the model maps specific values of $x_j$ into additive output adjustments across the empirical distribution. |

## 7. Key Assumptions

1. **Additive baseline:** Contributions are evaluated relative to the background expected output $\phi_0$.
2. **Representative sampling:** Plotting a tiny or biased subsample can miss important interaction regions.
3. **Interaction attribution splitting:** Because $\Phi_{j,k}$ is symmetric, interaction credit is split equally (50/50) between features $j$ and $k$.

## 8. Advantages & Limitations

### Advantages
- Captures arbitrary **nonlinearity** and **sharp thresholds** clearly.
- Automatically detects and visualizes **interaction effects** without guessing pairs in advance.
- Shows **data density** (unlike PDP, which extrapolates silently into empty corners).

### Limitations
- **Only 2 features colored at once:** Three-way interactions still appear as residual vertical noise.
- **Scale & outliers:** Extreme values of $x_j$ can compress the visually interesting core region (use axis limits to zoom in).
- **Still correlational:** Does not imply a causal intervention curve.

---

## 🔗 Official Documentation & References

- [SHAP Documentation — Scatter / Dependence Plot](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/scatter.html)
- [SHAP Interaction Values Guide](https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/tree_based_models/NHANES%20I%20Survival%20Model.html)
