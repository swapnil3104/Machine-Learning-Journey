# 📘 Theory: PCA 2D Visualization

![PCA 2D Visualization](../../assets/42_pca_2d_visualization.png)

## 1. Definition
**PCA 2D Visualization** is a linear dimensionality reduction scatter plot obtained by projecting centered (and typically standardized) $d$-dimensional data orthogonally onto the 2D subspace spanned by the first two principal components (`PC1`, `PC2`).

## 2. Why It Is Important
- **Human Visual Inspection**: Humans perceive 2D scatter plots effortlessly; PCA compresses 10–10,000+ features into an exact, linear 2D view.
- **Global Geometry Preservation**: Unlike nonlinear embeddings (t-SNE), distances and variance directions remain globally faithful to the linear input space.
- **Zero Hyperparameter Tuning**: Only requires deciding on scaling/preprocessing—no perplexity, learning rate, or random initialization.

## 3. Information Represented
- **Sample Similarity**: Points close together share similar linear combinations of original features.
- **Dominant Spread Directions**: Horizontal width shows `PC1` spread; vertical height shows `PC2` spread.
- **Outliers**: Extreme observations appear far from the central cloud.
- **Feature Contributions (Biplot)**: Vectors projected from the origin show feature directions and relative correlation with `PC1`/`PC2`.

## 4. Axes & Visual Encoding
| Element | Encoding | Interpretation |
|---|---|---|
| **X-Axis (`PC1`)** | Linear projection $z^\top v_1$ | Direction of maximum overall variance |
| **Y-Axis (`PC2`)** | Linear projection $z^\top v_2$ | Direction of second-largest variance orthogonal to `PC1` |
| **Point Color / Marker** | Categorical class or continuous target | Reveals whether variance aligns with label structure |
| **Loading Arrows** | Vectors $(v_{k,1}, v_{k,2})$ | Angle between arrows approximates feature correlation |

## 5. Key Components & Terminology
- **Score ($t_{ij}$)**: Transformed coordinate of sample $i$ along component $j$.
- **Loading ($v_{kj}$)**: Weight (eigenvector coefficient) of original feature $k$ in component $j$.
- **Biplot**: Joint display of sample **scores** (points) and variable **loadings** (arrows).
- **Orthogonality**: $v_1^\top v_2 = 0$, guaranteeing zero linear correlation between `PC1` and `PC2`.
- **Sign Indeterminacy**: Both $v_j$ and $-v_j$ are equally valid eigenvectors.

## 6. Mathematical Formulation
Given standardized matrix $Z \in \mathbb{R}^{n \times d}$ with SVD $Z = U S V^\top$:

$$T_2 = Z V_{:, 1:2} = U_{:, 1:2} S_{1:2, 1:2}$$

The reconstruction error incurred by projecting to 2D is:

$$\|Z - T_2 V_{:, 1:2}^\top\|_F^2 = \sum_{j=3}^{d} s_j^2$$

Thus, PCA 2D is the **unique optimal linear 2D projection** in the least-squares (Frobenius norm) sense.

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Statistical** | Best rank-2 approximation of the centered data matrix and sample covariance structure. |
| **Machine Learning** | Quick linear separability diagnostic and anomaly detection view; informs whether linear classifiers will succeed or nonlinear features are needed. |

## 8. Assumptions
1. Features are continuous (or meaningfully numeric) and scaled appropriately.
2. Euclidean distance in feature space is meaningful.
3. Linear combinations capture interesting structure.
4. No severe unaddressed outliers dominating the covariance matrix.

## 9. Advantages & Limitations
**Advantages**
- Fast, deterministic, exact, and interpretable via loadings.
- Supports out-of-sample projection via `.transform(X_new)`.
- Safe for comparing relative inter-cluster distances.

**Limitations**
- Often loses substantial variance when intrinsic dimensionality $> 2$.
- Cannot unroll curved manifolds (nonlinear shapes collapse onto each other).
- Maximizes total variance, **not** class separation (unlike LDA).

---

## 🔗 Official Documentation & References

- [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
