# Theory: PCA Cluster Visualization

![PCA Cluster Visualization](../../assets/39_pca_cluster_visualization.png)

## 1. Definition
**PCA Cluster Visualization** is a linear 2D projection plot that maps observations from a high-dimensional space $\mathbb{R}^p$ ($p > 2$) onto the first two **Principal Components** (PC1, PC2) found by **Principal Component Analysis**, coloring each point by its assigned cluster ID from an unsupervised model.

## 2. Importance
Human vision is limited to 2D/3D. PCA provides a mathematically principled, deterministic, and interpretable "camera angle" that maximizes preserved global variance, allowing analysts to visually inspect cluster separation, outliers, and dominant feature drivers (via biplot loadings).

## 3. Information Represented
- Relative global positions of observations in the maximum-variance 2D plane.
- Cluster membership (color) and projected cluster prototypes (`pca.transform(centroids)`).
- Explained variance ratio captured along each axis ($\text{EVR}_1, \text{EVR}_2$).
- Optional **feature loadings** (arrows showing how original variables contribute to PC1 and PC2).

## 4. X / Y Axes
- **X-axis**: First Principal Component (PC1) — direction of maximum total variance (orthogonal to all others).
- **Y-axis**: Second Principal Component (PC2) — orthogonal direction capturing the next largest variance.
- Both axes are unitless linear combinations of standardized input features.

## 5. Components & Terminology
| Term | Definition |
|---|---|
| **Principal Component (PC$j$)** | Orthogonal unit eigenvector $v_j$ of the covariance matrix $\Sigma$ |
| **Eigenvalue ($\lambda_j$)** | Variance of the data along PC$j$ |
| **Explained Variance Ratio (EVR)** | Fraction of total variance captured: $\lambda_j / \sum_m \lambda_m$ |
| **Loading ($w_{ij}$)** | Weight of original feature $i$ in constructing PC$j$ |
| **Biplot** | Overlay of sample scores (dots) and feature loading vectors (arrows) |
| **Sign Arbitrariness** | Flipping a PC axis ($-v_j$) leaves PCA completely unchanged |

## 6. Mathematical Formulas

**Standardization & Covariance Matrix:**
$$
X_{\text{std}} = \frac{X - \mu}{\sigma}, \qquad \Sigma = \frac{1}{n - 1} X_{\text{std}}^\top X_{\text{std}}
$$

**Singular Value Decomposition (SVD) Form (used by `scikit-learn`):**
$$
X_{\text{std}} = U S V^\top, \qquad Z_2 = X_{\text{std}} V_{:, 1:2} = U_{:, 1:2} S_{1:2}
$$

**Cumulative Explained Variance Ratio (first 2 components):**
$$
\text{CEVR}_2 = \frac{\lambda_1 + \lambda_2}{\sum_{j=1}^{p} \lambda_j}
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: An orthogonal linear transformation finding uncorrelated axes that sequentially maximize sample variance (equivalently minimizing squared orthogonal projection error).
- **ML view**: Unsupervised linear dimensionality reduction enabling visual auditing of $p$-dimensional clusters and optional noise reduction prior to modeling.

## 8. Key Assumptions
1. **Standardized features**: PCA maximizes variance, so unscaled high-magnitude variables hijack PC1.
2. **Linearity**: Principal components capture only linear correlations and cannot unroll curved manifolds.
3. **Variance = Information**: Assumes directions of highest variance are the most useful for distinguishing clusters (not always true!).
4. **Outlier sensitivity**: Squared variance makes PCA sensitive to extreme outliers.

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| Fast, deterministic, zero perplexity/neighbor tuning | Linear only — cannot separate curved/non-linear manifolds |
| Preserves global geometry & relative distances faithfully | Overlapping clusters in 2D may be cleanly separated in PC3+ |
| Interpretable axes via feature loadings / biplots | High-variance noise features can dominate PC1 and PC2 |
| Can transform *new* points and centroids via `pca.transform()` | Loses information whenever cumulative EVR is low |

---

## 🔗 Official Documentation & References

- [scikit-learn `PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [scikit-learn Decomposition Guide](https://scikit-learn.org/stable/modules/decomposition.html#pca)
