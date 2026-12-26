# Theory: Silhouette Score Comparison

![Silhouette Score Comparison](../../assets/37_silhouette_score_comparison.png)

## 1. Definition
A **Silhouette Score Comparison** chart aggregates the per-sample silhouette coefficients into a single global mean $\bar{s}$ for each candidate model or hyperparameter setting—typically plotted as a **line chart** over $k \in [2, K_{\max}]$ or a **bar chart** across clustering algorithms, linkages, or feature sets.

## 2. Importance
While the [Elbow Method](../02_Elbow_Method/README.md) measures *only* internal compactness (WCSS), Silhouette Score balances **both compactness ($a(i)$) and separation ($b(i)$)** simultaneously. Comparing $\bar{s}$ across candidates provides a quantitative, reproducible selection criterion.

## 3. Information Represented
- Global clustering quality $\bar{s}$ at each $k$ or algorithm configuration.
- Location and sharpness of the global optimum ($\arg\max \bar{s}$).
- Sensitivity/stability plateau around the peak (flat plateau vs. sharp spike).
- Reference thresholds distinguishing strong, reasonable, and weak structure.

## 4. X / Y Axes
- **Line mode**: X-axis = cluster count $k$ ($k \ge 2$); Y-axis = mean silhouette score $\bar{s}$.
- **Bar mode**: X/Y categorical axis = algorithm/linkage/metric name; numeric axis = mean silhouette score $\bar{s}$.

## 5. Components & Terminology
| Term | Meaning |
|---|---|
| **$\bar{s}(k)$** | Mean silhouette score across all $n$ samples for a $k$-cluster partition |
| **Peak / Argmax ($k^*$)** | Candidate maximizing $\bar{s}$ |
| **Local Maximum** | Secondary peak reflecting meaningful sub-cluster granularity |
| **Calinski-Harabasz (CH)** | Variance Ratio Criterion (BCSS/WCSS scaled by degrees of freedom) |
| **Davies-Bouldin (DB)** | Mean worst-case similarity ratio between clusters (lower is better) |
| **Noise Masking** | Excluding label `-1` (DBSCAN/HDBSCAN outliers) before scoring |

## 6. Mathematical Formulas

**Mean Silhouette Score:**
$$
\bar{s}(k) = \frac{1}{n} \sum_{i=1}^{n} s(i) = \frac{1}{n} \sum_{i=1}^{n} \frac{b(i) - a(i)}{\max\big(a(i),\, b(i)\big)}
$$

**Comparison with Complementary Internal Indices:**
$$
\text{CH}(k) = \frac{\text{Tr}(B_k)}{\text{Tr}(W_k)} \cdot \frac{n - k}{k - 1}, \qquad \text{DB}(k) = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(\mu_i, \mu_j)} \right)
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: A normalized internal cluster validity index (ICVI) comparing within-group dispersion to nearest-neighbor between-group separation without requiring ground-truth labels.
- **ML view**: An unsupervised validation curve used for hyperparameter tuning ($k$, linkage, distance metric) and algorithm benchmarking—analogous to plotting cross-validation F1/AUC across models in supervised learning.

## 8. Key Assumptions
1. All compared models are evaluated on the **same feature space, scaling, and distance metric** (otherwise scores are not directly comparable).
2. At least two non-empty clusters exist ($2 \le k \le n - 1$).
3. Underlying clusters are roughly convex/globular when using Euclidean distance.

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| Clear objective peak (less subjective than Elbow) | Favors low $k$ when macro-clusters contain nested sub-clusters |
| Balances cohesion AND separation | Cannot compare scores fairly across different feature transforms/scalers |
| Algorithm-agnostic (K-Means, Ward, GMM, Spectral, DBSCAN*) | Biased against non-convex shapes (rings/moons) and varying densities |
| Easy to pair with CH and DB indices for consensus | Requires $O(n^2)$ pairwise distance unless subsampled |

---

## 🔗 Official Documentation & References

- [`sklearn.metrics.silhouette_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [`sklearn.metrics.calinski_harabasz_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html)
- [`sklearn.metrics.davies_bouldin_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html)
