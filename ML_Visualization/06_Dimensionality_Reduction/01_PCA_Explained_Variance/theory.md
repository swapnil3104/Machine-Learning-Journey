# 📘 Theory: PCA Explained Variance Plot

![PCA Explained Variance](../../assets/40_pca_explained_variance.png)

## 1. Definition
The **PCA Explained Variance Plot** is a diagnostic visualization that reports the proportion of total dataset variance captured by each orthogonal principal component (individually) and cumulatively across the first $k$ components. It turns the eigenvalue spectrum of the covariance (or correlation) matrix into an intuitive visual budget for information retention.

## 2. Why It Is Important
- **Principled Component Selection**: Replaces arbitrary guesses like "always pick 2 or 10 components" with measurable variance retention.
- **Multicollinearity Check**: Rapidly reveals how redundant the original feature space is.
- **Noise Reduction Guidance**: Separates high-signal structural components from low-variance noise tails.
- **Stakeholder Communication**: Clearly quantifies the compression-versus-fidelity tradeoff (e.g., "reducing 50 features to 8 retains 92% of the variance").

## 3. Information Represented
- **Variance Concentration**: Whether variance is dominated by a few latent axes or spread uniformly across many features.
- **Marginal Gain**: How much additional information adding component $k+1$ buys.
- **Cumulative Coverage**: Total percentage of the dataset's total variance (trace of the covariance matrix) preserved by keeping $k$ components.
- **Reconstruction Error Complement**: The remaining uncaptured variance equals the normalized Mean Squared Error (MSE) of rank-$k$ PCA reconstruction.

## 4. Axes & Visual Encoding
| Element | Encoding | Description |
|---|---|---|
| **X-Axis** | Discrete integer index $1, 2, \dots, d$ | Principal components ordered by descending eigenvalue |
| **Y-Axis** | Continuous ratio $[0, 1]$ or $[0\%, 100\%]$ | Fraction of total variance explained |
| **Bars** | Vertical bar height | Individual explained variance ratio $\text{EVR}_j$ |
| **Line / Step Curve** | Connected markers | Cumulative explained variance ratio $\text{CEVR}(k)$ |
| **Reference Lines** | Horizontal dashed lines | Target retention thresholds (commonly 80%, 90%, 95%, 99%) |

## 5. Key Components & Terminology
- **Principal Component ($v_j$)**: Unit-length eigenvector of the covariance matrix defining an orthogonal direction of maximum remaining variance.
- **Eigenvalue ($\lambda_j$)**: Scalar variance of the data projected onto $v_j$.
- **Total Variance ($\text{tr}(\Sigma)$)**: Sum of all eigenvalues $\sum_{i=1}^d \lambda_i$; for $d$ standardized features, this equals $d$.
- **Reconstruction Error**: The variance discarded when truncating at $k$, equal to $1 - \text{CEVR}(k)$ (normalized).
- **Effective Rank / Intrinsic Dimensionality**: The approximate number of components capturing meaningful structure.

## 6. Mathematical Formulation
Let $X \in \mathbb{R}^{n \times d}$ be centered (each column has mean 0). Via Singular Value Decomposition (SVD):

$$X = U S V^\top$$

where $S = \text{diag}(s_1, s_2, \dots, s_r)$ contains singular values in descending order. The eigenvalues of the sample covariance matrix $\Sigma = \frac{1}{n-1} X^\top X$ are:

$$\lambda_j = \frac{s_j^2}{n - 1}$$

The individual and cumulative explained variance ratios are:

$$\text{EVR}_j = \frac{\lambda_j}{\sum_{i=1}^d \lambda_i} = \frac{s_j^2}{\sum_{i=1}^d s_i^2}, \qquad \text{CEVR}(k) = \sum_{j=1}^k \text{EVR}_j$$

By the **Eckart–Young–Mirsky theorem**, the rank-$k$ PCA projection $X_k$ minimizes Frobenius reconstruction error:

$$\frac{\|X - X_k\|_F^2}{\|X\|_F^2} = 1 - \text{CEVR}(k)$$

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Statistical** | Measures how well a lower-rank multivariate subspace approximates the sample covariance structure (orthogonal factor representation). |
| **Machine Learning** | Evaluates feature compression efficiency: maximizing retained variance while reducing dimensionality, storage, latency, and risk of overfitting/collinearity in downstream estimators. |

## 8. Assumptions
1. **Linearity**: Structure lies on or near a linear subspace.
2. **Variance = Signal**: Directions with larger variance contain more useful information than low-variance directions.
3. **Comparable Feature Scales**: Features must be standardized if units differ; otherwise scale dominates variance.
4. **Mean-Centered Data**: PCA centers columns before SVD.
5. **Sensitivity to Outliers**: Because variance is squared, extreme outliers inflate eigenvalues and distort explained variance ratios.

## 9. Advantages & Limitations
**Advantages**
- Exact, deterministic, and mathematically optimal for linear reconstruction error.
- Fast to compute via SVD.
- Scale-free percentage interpretation (`0–100%`) easy to compare across datasets.

**Limitations**
- Unsupervised: high variance does not always equal high class separability or target relevance.
- Blind to nonlinear manifolds (e.g., Swiss roll, concentric rings).
- Does not reveal *which* features contribute to each component (must inspect loadings separately).
- Thresholds like 90% or 95% are heuristics, not universal laws.

---

## 🔗 Official Documentation & References

- [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [scikit-learn PCA User Guide](https://scikit-learn.org/stable/modules/decomposition.html#pca)
