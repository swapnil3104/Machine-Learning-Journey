# 📘 Theory: UMAP Visualization

![UMAP Visualization](../../assets/45_umap_visualization.png)

## 1. Definition
**Uniform Manifold Approximation and Projection (UMAP)** (McInnes, Healy, & Melville, 2018) is a nonlinear manifold learning technique rooted in **Riemannian geometry** and **algebraic topology**. It constructs a weighted fuzzy topological graph (fuzzy simplicial set) in high dimensions and optimizes a low-dimensional layout whose fuzzy graph minimizes cross-entropy divergence from the original.

## 2. Why It Is Important
- **Scalability**: Runs drastically faster than classic t-SNE, handling hundreds of thousands to millions of points.
- **Local + Global Balance**: Preserves tight local clusters while retaining more coherent macro-level layout than t-SNE.
- **Generalizable Projection**: Provides `.transform()` for mapping new, unseen data into an existing embedding.
- **Flexible Distance Metrics**: Supports Euclidean, cosine, Manhattan, Hamming, Jaccard, and custom metrics.

## 3. Information Represented
- **Local Neighborhood Connectivity**: Points connected strongly in the k-NN fuzzy graph stay together.
- **Relative Global Topology**: Large-scale cluster positioning is generally more faithful than t-SNE (though still approximate).
- **Cluster Separation**: Tunable packing via `min_dist`.

## 4. Axes & Visual Encoding
| Element | Encoding | Note |
|---|---|---|
| **X / Y Axes** | Nonlinear manifold coordinates | Dimensionless; arbitrary global rotation/reflection |
| **Point Proximity** | Fuzzy topological similarity | High fidelity locally; moderate globally |
| **Color** | Label, cluster ID, or continuous metadata | Reveals manifold structure and transitions |

## 5. Key Components & Terminology
- **Fuzzy Simplicial Set**: A probabilistic graph where each edge has a membership strength $p_{ij} \in [0, 1]$.
- **Local Connectivity ($\rho_i$)**: Distance to the nearest neighbor; guarantees every point connects to at least one other point.
- **Smooth Normalization ($\sigma_i$)**: Per-point scale ensuring consistent neighborhood entropy matching `n_neighbors`.
- **`n_neighbors`**: Controls how big a local patch UMAP inspects to estimate manifold geometry.
- **`min_dist`**: Minimum Euclidean separation allowed between embedded points.
- **Spectral Initialization**: Initializes 2D coordinates from graph Laplacian eigenvectors for stable global layout.

## 6. Mathematical Formulation
For each point $x_i$, directed fuzzy edge weight to neighbor $x_j$ is:

$$w_{j|i} = \exp\!\left(-\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i}\right)$$

where $\sigma_i$ satisfies:

$$\sum_{j=1}^{k} \exp\!\left(-\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i}\right) = \log_2(k), \qquad k = \text{n\_neighbors}$$

Symmetrization via the probabilistic t-conorm (fuzzy union):

$$p_{ij} = w_{j|i} + w_{i|j} - w_{j|i} w_{i|j}$$

Low-dimensional membership kernel (with $a, b$ fitted to `min_dist` and `spread`):

$$q_{ij} = \left(1 + a \|y_i - y_j\|^{2b}\right)^{-1}$$

Minimized **fuzzy set cross-entropy** via stochastic gradient descent (with negative sampling):

$$C(P, Q) = \sum_{i \ne j} \left[ p_{ij}\log\frac{p_{ij}}{q_{ij}} + (1 - p_{ij})\log\frac{1 - p_{ij}}{1 - q_{ij}} \right]$$

## 7. Statistical vs. Machine Learning Interpretation
| Perspective | Interpretation |
|---|---|
| **Topological / Mathematical** | Approximates a low-dimensional Riemannian manifold assumed to be uniformly distributed under a locally varying metric. |
| **Machine Learning** | Fast, flexible nonlinear representation learner for visualization, embedding drift monitoring, and optional pre-clustering feature reduction (e.g., before HDBSCAN). |

## 8. Assumptions
1. Data lies on a locally connected Riemannian manifold.
2. Data is approximately uniformly distributed on the manifold (enforced by local metric scaling $\sigma_i$).
3. The chosen distance metric (`euclidean`, `cosine`, etc.) reflects true semantic similarity.

## 9. Advantages & Limitations
**Advantages**
- Very fast and memory-efficient compared to t-SNE.
- Preserves both local and substantial global structure.
- Supports out-of-sample `.transform()`, inverse transforms (approx.), and even **supervised/semi-supervised UMAP**.

**Limitations**
- Still non-deterministic across seeds/versions (slightly varies without fixed `random_state`).
- Exact inter-cluster distances and cluster densities are **not** strictly metric-preserving.
- Sensitive to `n_neighbors` and `min_dist` choices.
- Requires optional `umap-learn` dependency (not bundled inside core `scikit-learn`).

---

## 🔗 Official Documentation & References

- [UMAP-Learn Documentation](https://umap-learn.readthedocs.io/)
- [McInnes et al. (2018) UMAP Paper](https://arxiv.org/abs/1802.03426)
