# 📘 Theory: PCA 3D Visualization

![PCA 3D Visualization](../../assets/43_pca_3d_visualization.png)

## 1. Definition
**PCA 3D Visualization** extends linear PCA projection from a 2D plane to a 3D orthogonal subspace spanned by the first three eigenvectors (`PC1`, `PC2`, `PC3`) of the sample covariance/correlation matrix.

## 2. Why It Is Important
- **Captures an Extra Orthogonal Dimension**: Resolves clusters that project directly onto one another in 2D (`PC1–PC2`).
- **Higher Fidelity Without Losing Linearity**: Increases cumulative explained variance while preserving global Euclidean structure and interpretability.
- **Natural Human Spatial Intuition**: 3D is the highest-dimensional direct Euclidean scatter space humans can inspect directly (especially interactively).

## 3. Information Represented
- All three leading orthogonal variance directions simultaneously.
- Volumetric cluster shapes (spheres, pancakes, rods, planes).
- 3D outliers that hide inside the center of a 2D projection along the `PC3` axis.

## 4. Axes & Visual Encoding
| Element | Encoding | Description |
|---|---|---|
| **X-Axis (`PC1`)** | $z^\top v_1$ | Highest variance direction |
| **Y-Axis (`PC2`)** | $z^\top v_2$ | Second-highest orthogonal variance direction |
| **Z-Axis (`PC3`)** | $z^\top v_3$ | Third-highest orthogonal variance direction |
| **Color / Shape** | Class or cluster label | Highlights separability across the 3D volume |
| **Transparency (`alpha`)** | Overlap cue | Helps distinguish dense interior cores from outer shells |

## 5. Key Components & Terminology
- **Elevation (`elev`)**: Vertical camera tilt angle (degrees above the `PC1–PC2` plane).
- **Azimuth (`azim`)**: Horizontal rotation angle around the `PC3` axis.
- **Depth Ambiguity / Perspective Distortion**: The illusion where a distant large-coordinate point overlaps a nearer point in a 2D screen render.
- **Rank-3 Subspace**: The optimal 3D linear hyperplane minimizing squared orthogonal projection residuals.

## 6. Mathematical Formulation
For standardized data $Z \in \mathbb{R}^{n \times d}$ with SVD $Z = U S V^\top$:

$$T_3 = Z V_{:, 1:3} = U_{:, 1:3} S_{1:3, 1:3} \in \mathbb{R}^{n \times 3}$$

Normalized residual variance omitted by the 3D projection:

$$\frac{\|Z - T_3 V_{:, 1:3}^\top\|_F^2}{\|Z\|_F^2} = 1 - \sum_{j=1}^{3} \text{EVR}_j$$

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Statistical** | Best rank-3 least-squares approximation of the multivariate covariance structure. |
| **Machine Learning** | Evaluates whether three linear latent factors suffice to separate classes, reveal manifold geometry (e.g., planes/cylinders), or expose anomalies hidden from 2D views. |

## 8. Assumptions
Same core assumptions as 2D PCA: linearity, numeric continuous features, appropriate scaling, variance as signal, and outlier sensitivity.

## 9. Advantages & Limitations
**Advantages**
- Captures more variance than 2D while remaining strictly linear and deterministic.
- Reveals 3D surfaces, slabs, and stacked clusters hidden in 2D.
- Interactive rotation provides rich exploratory intuition.

**Limitations**
- Static 2D screenshots suffer from occlusion and depth ambiguity.
- Harder for audiences to read quickly than a clean 2D plot.
- Still cannot unfold complex high-dimensional nonlinear manifolds.

---

## 🔗 Official Documentation & References

- [Matplotlib mplot3d](https://matplotlib.org/stable/tutorials/toolkits/mplot3d.html)
- [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
