# 📘 Theory: t-SNE Visualization

![t-SNE Visualization](../../assets/44_tsne_visualization.png)

## 1. Definition
**t-Distributed Stochastic Neighbor Embedding (t-SNE)** (van der Maaten & Hinton, 2008) is a nonlinear manifold learning method that maps high-dimensional observations into 2D or 3D by converting pairwise Euclidean distances into joint probability distributions and matching them via Kullback–Leibler (KL) divergence.

## 2. Why It Is Important
- **Captures Nonlinear Structure**: Unfolds curved manifolds, concentric shells, and intricate class islands that linear PCA collapses.
- **Solves the Crowding Problem**: Improves upon classical SNE by replacing the low-dimensional Gaussian with a heavy-tailed Student-t kernel.
- **Human-Readable Cluster Inspection**: Separates fine-grained semantic or biological groups dramatically well in 2D.

## 3. Information Represented
- **Local Neighborhood Fidelity**: Points close in t-SNE are almost always close neighbors in high-dimensional space.
- **Cluster Existence (Qualitative)**: Suggests discrete subgroups exist—subject to verification across perplexities.
- **What Is NOT Represented**: Axis scales, cluster area/diameter, relative spacing between disconnected clusters, and global orientation.

## 4. Axes & Visual Encoding
| Element | Encoding | Note |
|---|---|---|
| **X / Y Axes** | Arbitrary nonlinear embedding coordinates | Dimensionless; rotation/flip invariant |
| **Point Proximity** | Local high-dimensional similarity | Meaningful **within** local neighborhoods |
| **Color** | Known label / cluster ID / metadata | Evaluates semantic coherence of local neighborhoods |

## 5. Key Components & Terminology
- **Perplexity**: Effective number of neighbors around each point, defined via Shannon entropy: $\text{Perp}(P_i) = 2^{H(P_i)}$.
- **Crowding Problem**: In 2D, there is far less volume at moderate distances than in $d$-D, causing moderate neighbors to crowd onto the center.
- **KL Divergence ($\text{KL}(P\|Q)$)**: Asymmetric loss that heavily penalizes placing true high-dimensional *neighbors* far apart, while barely penalizing placing distant points close together.
- **Early Exaggeration**: Temporarily multiplies $p_{ij}$ by a constant (default `12.0`) during early iterations so tight clusters form cleanly with room to move.
- **Barnes–Hut Approximation**: Tree-based acceleration reducing complexity from $O(n^2)$ to $O(n \log n)$ for 2D/3D embeddings.

## 6. Mathematical Formulation
For point $x_i$, conditional similarity to $x_j$ uses a Gaussian kernel whose bandwidth $\sigma_i$ is solved via binary search so that:

$$\text{Perp}(P_i) = 2^{-\sum_{j \ne i} p_{j|i} \log_2 p_{j|i}}$$

Symmetrized joint probability:

$$p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$$

In the low-dimensional map $\{y_i\}$, Student-t ($df=1$) affinity is:

$$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \ne l}(1 + \|y_k - y_l\|^2)^{-1}}$$

Gradient of $\text{KL}(P\|Q)$ with respect to $y_i$:

$$\frac{\partial C}{\partial y_i} = 4 \sum_{j \ne i} (p_{ij} - q_{ij})(y_i - y_j)(1 + \|y_i - y_j\|^2)^{-1}$$

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Statistical** | Minimizes forward KL divergence between a local Gaussian neighborhood model and a heavy-tailed Cauchy embedding model. |
| **Machine Learning** | Qualitative visual audit tool for representation learning, neural embeddings, and nonlinear cluster discovery. |

## 8. Assumptions
1. Local Euclidean distance is meaningful in the scaled input space.
2. High-dimensional data lies on or near lower-dimensional manifolds.
3. `perplexity` is substantially smaller than sample size $n$ (typically $5 \le \text{perplexity} \le 50$).

## 9. Advantages & Limitations
**Advantages**
- Exceptional local cluster separation on complex real-world datasets (images, text, genomics).
- Eliminates the crowding problem that plagued SNE.

**Limitations**
- Non-convex objective (depends on seed and initialization).
- Distorts global distances, cluster sizes, and densities.
- Slow on large datasets ($n > 50,000$) compared to [UMAP](../06_UMAP_Visualization/README.md).
- No native out-of-sample `.transform()` method in scikit-learn.

---

## 🔗 Official Documentation & References

- [sklearn.manifold.TSNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [How to Use t-SNE Effectively (Distill.pub)](https://distill.pub/2016/misread-tsne/)
