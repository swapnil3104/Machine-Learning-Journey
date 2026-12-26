# Theory: K-Means Cluster Plot

![K-Means Cluster Plot](../../assets/34_kmeans_cluster_plot.png)

## 1. Definition
A **K-Means Cluster Plot** is a two-dimensional geometric representation of a hard-partitioning clustering solution produced by the K-Means (Lloyd's) algorithm. Every observation $x_i \in \mathbb{R}^2$ is assigned to exactly one cluster $C_k \in \{C_1, \dots, C_K\}$ based on proximity to cluster centroids $\{\mu_1, \dots, \mu_K\}$.

## 2. Importance
Because clustering operates without target labels, visual inspection in feature space is the most direct sanity check against degenerate solutions—such as split natural groups, merged distinct groups, or centroids dragged away by outliers.

## 3. Information Represented
- **Cluster membership** via point color or marker shape.
- **Centroid location** ($\mu_k$) marking each cluster's center of mass.
- **Decision boundaries (Voronoi cells)** dividing the plane into regions nearest to each centroid.
- **Intra-cluster spread (compactness)** and **inter-cluster gaps (separation)**.
- **Boundary ambiguity** where points sit close to Voronoi edges.

## 4. X / Y Axes
- **X-axis**: First numeric feature (typically standardized to mean 0, variance 1).
- **Y-axis**: Second numeric feature (standardized on the same scale).
- For datasets with $p > 2$ features, plot either the two most informative domain features or project with PCA (see [06 PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)).

## 5. Components & Terminology
| Term | Meaning |
|---|---|
| **Centroid ($\mu_k$)** | Arithmetic mean vector of all points assigned to cluster $k$ |
| **Inertia / WCSS** | Sum of squared Euclidean distances from each point to its assigned centroid |
| **Voronoi Cell** | Convex polygon of points closer to $\mu_k$ than to any other centroid |
| **Lloyd's Algorithm** | Iterative two-step alternation: assignment, then centroid update |
| **`k-means++`** | Distance-weighted probabilistic centroid seeding reducing poor local optima |
| **Hard Assignment** | Each sample belongs to strictly one cluster (unlike GMM soft probabilities) |

## 6. Mathematical Formulas

**Optimization Objective (WCSS / Inertia):**
$$
\underset{C_1, \dots, C_K}{\arg\min} \; J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \left\| x_i - \mu_k \right\|_2^2
$$

**Assignment Step (iteration $t$):**
$$
C_k^{(t)} = \left\{ x_i : \left\| x_i - \mu_k^{(t)} \right\|_2^2 \le \left\| x_i - \mu_j^{(t)} \right\|_2^2 \;\;\forall j = 1, \dots, K \right\}
$$

**Update Step:**
$$
\mu_k^{(t+1)} = \frac{1}{|C_k^{(t)}|} \sum_{x_i \in C_k^{(t)}} x_i
$$

**Equivalent Variance Decomposition (Law of Total Variance):**
$$
\underbrace{\sum_{i=1}^{n} \|x_i - \bar{x}\|_2^2}_{\text{TSS (Total Sum of Squares)}} = \underbrace{\sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2}_{\text{WCSS (Within)}} + \underbrace{\sum_{k=1}^{K} |C_k| \, \|\mu_k - \bar{x}\|_2^2}_{\text{BCSS (Between)}}
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: K-Means corresponds to hard-assignment Maximum Likelihood Estimation (MLE) of an isotropic Gaussian Mixture Model with shared identity covariance $\Sigma_k = \sigma^2 I$ and equal mixing priors $\pi_k = 1/K$.
- **ML view**: It is a vector quantization and fast unsupervised partitioning heuristic that minimizes reconstruction error when each sample is represented by its nearest prototype $\mu_k$.

## 8. Key Assumptions
1. **Spherical (isotropic) clusters**: Variance is roughly equal in all directions.
2. **Comparable cluster sizes and densities**: Very large clusters can otherwise absorb edges of smaller neighbors.
3. **Convexity / linear separability**: Non-convex manifolds (moons, rings) cannot be captured by Voronoi cells.
4. **Equal feature scales**: Euclidean distance assumes unit parity across axes.
5. **Known $K$**: The number of clusters must be chosen in advance.
6. **Outlier sensitivity**: Squared distances pull centroids heavily toward extreme points.

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| Fast, scalable ($O(nKdt)$) and easy to interpret | Requires specifying $K$ beforehand |
| Guaranteed monotone decrease of WCSS to a local minimum | Sensitive to initialization, scaling, and outliers |
| Centroids provide intuitive cluster prototypes | Fails on elongated, non-convex, or variable-density clusters |
| Works naturally with downstream Voronoi prediction | Hard assignments ignore boundary uncertainty |

---

## 🔗 Official Documentation & References

- [scikit-learn `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [scikit-learn Clustering User Guide](https://scikit-learn.org/stable/modules/clustering.html#k-means)
