# Theory: Silhouette Plot

![Silhouette Plot](../../assets/36_silhouette_plot.png)

## 1. Definition
A **Silhouette Plot** (introduced by Peter Rousseeuw, 1987) is a per-observation diagnostic chart that plots each sample's **silhouette coefficient** $s(i) \in [-1, 1]$, sorted descending within each assigned cluster and stacked horizontally into contiguous colored bands.

## 2. Importance
Mean metrics conceal structural failure modes. A Silhouette Plot exposes *which specific clusters* are weak, overlapping, or imbalanced—directly answering whether a clustering partition is trustworthy before downstream business or modeling decisions.

## 3. Information Represented
- **Individual fit ($s(i)$)** for every observation in the dataset.
- **Cluster cohesion vs. separation** relative to its nearest neighboring cluster.
- **Cluster size distribution** via the vertical thickness of each band.
- **Misclassification / ambiguity** via tails extending below $0$.
- **Global benchmark** via the vertical mean line $\bar{s}$.

## 4. X / Y Axes
- **X-axis**: Silhouette coefficient $s(i)$ bounded in $[-1, 1]$ (typically zoomed to $[-0.2, 1.0]$ for readability).
- **Y-axis**: Arbitrary stacked sample index grouped by cluster ID, with blank gaps separating clusters.

## 5. Components & Terminology
| Term | Definition |
|---|---|
| **$a(i)$ (Cohesion)** | Average distance from $i$ to all other points in its own cluster |
| **$b(i)$ (Separation)** | Minimum average distance from $i$ to points in any other cluster |
| **$s(i)$** | Normalized contrast between separation and cohesion in $[-1, 1]$ |
| **$\bar{s}$ (Mean Silhouette)** | Global average of $s(i)$ across all $n$ samples |
| **Knife-blade band** | Sorted bar profile for a single cluster; smooth, wide blades indicate strong cohesion |
| **Negative tail** | Points with $s(i) < 0$, closer to a neighboring cluster than their own |

## 6. Mathematical Formulas

$$
a(i) = \frac{1}{|C_I| - 1} \sum_{\substack{j \in C_I \\ j \neq i}} d(i, j)
$$

$$
b(i) = \min_{J \neq I} \frac{1}{|C_J|} \sum_{j \in C_J} d(i, j)
$$

$$
s(i) = \begin{cases}
\dfrac{b(i) - a(i)}{\max\big(a(i), b(i)\big)} & \text{if } |C_I| > 1 \\[10pt]
0 & \text{if } |C_I| = 1
\end{cases}
$$

**Global Mean Silhouette Score:**
$$
\bar{s} = \frac{1}{n} \sum_{i=1}^{n} s(i)
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: A non-parametric, distribution-free internal validity index based purely on pairwise dissimilarity ratios. It requires no distributional assumptions on residuals or likelihoods.
- **ML view**: An unsupervised margin score measuring how strongly each point sits inside its assigned decision region relative to the closest competing region—usable across *any* distance metric (`euclidean`, `cosine`, `manhattan`, precomputed).

## 8. Key Assumptions
1. Valid distance metric $d(i, j)$ that reflects meaningful similarity between points.
2. Clusters are compact and roughly convex (silhouette penalizes elongated or concentric clusters even when perfectly separated).
3. At least $2$ clusters and at most $n - 1$ clusters ($2 \le k \le n - 1$).
4. Features are appropriately scaled when using Euclidean distance.

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| Algorithm-agnostic (works for K-Means, Hierarchical, GMM, DBSCAN) | $O(n^2)$ memory/compute cost on full distance matrix |
| Exposes per-cluster defects and individual outliers | Biased toward spherical/convex clusters over rings or moons |
| Bounded, interpretable scale $[-1, 1]$ | Undefined for $k = 1$ or $k = n$ |
| Supports arbitrary distance metrics (`cosine`, `manhattan`) | Sensitive to noise points if not filtered (e.g., DBSCAN label `-1`) |

---

## 🔗 Official Documentation & References

- [`sklearn.metrics.silhouette_samples`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_samples.html)
- [scikit-learn Silhouette Analysis Example](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html)
