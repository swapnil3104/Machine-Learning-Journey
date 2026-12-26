# 📘 Theory: Scree Plot

![Scree Plot](../../assets/41_scree_plot.png)

## 1. Definition
A **Scree Plot** is a line chart of ordered eigenvalues ($\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$) extracted from a covariance or correlation matrix via PCA or Factor Analysis. It visualizes the magnitude of variance contributed by each successive orthogonal component so that analysts can distinguish structural **signal** from residual **noise**.

## 2. Why It Is Important
- **Subjective + Objective Cutoff**: Provides immediate visual intuition for the intrinsic rank of a dataset.
- **Avoids Over-Retaining Noise**: Keeping components from the flat "scree" tail introduces noise and unnecessary degrees of freedom.
- **Supports Statistical Stopping Rules**: Easily overlays Kaiser ($\lambda = 1$), Broken-Stick, and Horn's Parallel Analysis thresholds.

## 3. Information Represented
- **Absolute Eigenvalue Spectrum**: The variance along each principal axis.
- **Slope Changes**: Sharp drops indicate meaningful factor boundaries; flat slopes indicate isotropic noise.
- **Signal-to-Noise Gap**: The vertical separation between the leading eigenvalues and the baseline noise floor.

## 4. Axes & Visual Encoding
| Element | Encoding | Description |
|---|---|---|
| **X-Axis** | Ordinal index $j \in \{1, \dots, d\}$ | Component rank (descending variance) |
| **Y-Axis** | Eigenvalue $\lambda_j$ (or EVR) | Variance captured by component $j$ |
| **Markers & Line** | Connected downward curve | Visualizes slope changes and the elbow bend |
| **Horizontal Line ($\lambda=1$)** | Dashed reference | Kaiser-Guttman threshold (standardized data only) |
| **Baseline Curve** | Dashed curve | Parallel analysis or Broken-Stick noise expectation |

## 5. Key Components & Terminology
- **Cliff**: The steep left portion of the curve corresponding to dominant signal components.
- **Elbow / Inflection Point**: The bend where the slope sharply flattens.
- **Scree (Rubble)**: The flat right tail of small eigenvalues typically attributed to random noise.
- **Kaiser-Guttman Criterion**: Retains components with $\lambda_j > 1$ (on standardized variables).
- **Broken-Stick Model**: Expected eigenvalue share if total variance were randomly partitioned: $b_j = \frac{1}{d} \sum_{i=j}^d \frac{1}{i}$.
- **Horn's Parallel Analysis**: Monte Carlo comparison against eigenvalues of random uncorrelated matrices with identical $(n, d)$.

## 6. Mathematical Formulation
For standardized data $Z \in \mathbb{R}^{n \times d}$, the sample correlation matrix is:

$$R = \frac{1}{n - 1} Z^\top Z$$

Its eigen-decomposition yields $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$ with $\sum_{j=1}^d \lambda_j = d$.

The **average eigenvalue** is $\bar{\lambda} = 1$, which motivates the Kaiser rule ($\lambda_j > 1$). For unstandardized covariance matrices, the analogous average-variance rule (Jolliffe's rule) compares against $\bar{\lambda} = \frac{1}{d}\text{tr}(\Sigma)$.

The **Broken-Stick expectation** for component $j$ is:

$$\text{EVR}_j^{\text{BS}} = \frac{1}{d} \sum_{i=j}^{d} \frac{1}{i}$$

Components whose observed $\text{EVR}_j > \text{EVR}_j^{\text{BS}}$ are retained.

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Statistical (Psychometrics / EFA)** | Tests the number of latent common factors generating observed correlations beyond sampling error (noise floor). |
| **Machine Learning** | Identifies the effective rank of the feature matrix to guide dimensionality reduction, denoising, or low-rank approximation. |

## 8. Assumptions
1. **Linear Subspace Structure**: Variance decays sharply only when true latent factors combine linearly.
2. **Standardized Variables (for Kaiser)**: $\lambda = 1$ is meaningless if columns have different units.
3. **Sufficient Sample Size ($n \gg d$)**: When $n \approx d$, random matrix theory (Marchenko-Pastur law) shows even pure noise eigenvalues spread far above 1.

## 9. Advantages & Limitations
**Advantages**
- Instant visual clarity of factor structure and noise floor.
- Works naturally with objective baselines like Parallel Analysis and Broken-Stick.
- Lightweight to compute alongside any PCA run.

**Limitations**
- The "elbow" can be ambiguous or nonexistent (smooth exponential decay).
- Can hide multiple elbows (requiring judgment about coarse vs. fine structure).
- Does not directly show cumulative variance lost—pair it with the [PCA Explained Variance Plot](../01_PCA_Explained_Variance/README.md).

---

## 🔗 Official Documentation & References

- [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [Wikipedia: Scree Plot](https://en.wikipedia.org/wiki/Scree_plot)
