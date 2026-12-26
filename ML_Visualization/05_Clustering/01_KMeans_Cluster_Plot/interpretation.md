# Interpretation: K-Means Cluster Plot

## 1. Step-by-Step Reading Guide
1. **Verify axis scales and units**: Confirm features are standardized (or intentionally plotted in meaningful equal-magnitude units).
2. **Locate centroids ($\mu_k$)**: Each centroid should sit comfortably inside the dense core of its assigned color group—not in empty space between groups.
3. **Check cluster compactness**: Inspect whether points tightly surround their centroid with minimal radial tailing.
4. **Inspect Voronoi boundaries**: Look for straight boundaries slicing straight through dense clouds (a strong sign of wrong $K$ or non-spherical geometry).
5. **Check cluster balance**: Note whether one cluster holds 90% of points or if a tiny 1–3 point cluster exists solely to isolate outliers.
6. **Cross-check with metrics**: Confirm visual impressions with [Elbow Method](../02_Elbow_Method/README.md) and [Silhouette Plot](../03_Silhouette_Plot/README.md).

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Recommended Action |
|---|---|---|
| Tight, well-separated circular blobs with centered markers | Ideal K-Means fit | Lock $K$, profile centroids in original units |
| One dense cloud split cleanly down the middle by a straight line | $K$ is too large (over-clustering) | Decrease $K$; verify with Silhouette score |
| Two visually distinct clouds sharing one color with centroid in empty gap | $K$ is too small (under-clustering) | Increase $K$ |
| Crescent/ring shapes sliced awkwardly into pie wedges | Non-convex geometry violates K-Means assumption | Switch to DBSCAN, Spectral, or HDBSCAN |
| Elongated diagonal ellipses cut horizontally/vertically | Anisotropic covariance | Use Gaussian Mixture Models (`covariance_type="full"`) |
| Single-point or tiny cluster far from bulk | Outlier hijacked a centroid | Remove/cap outliers, use `RobustScaler`, or switch to K-Medoids/DBSCAN |

## 3. Good vs. Bad Patterns
- **Good Fit**: High inter-cluster whitespace, low intra-cluster radius, centroids positioned at visual density peaks, stable across random seeds.
- **Bad Fit**: Overlapping color halos, Voronoi edges cutting across high-density regions, centroids floating in voids, drastically different partitions when `random_state` changes.

## 4. When to Use / When NOT to Use
- **Use when**: Data has roughly spherical/globular groups, features are continuous and scaled, $n$ is large, and stakeholders want clear centroid prototypes.
- **Do NOT use when**: Clusters are arbitrary shapes (rings, spirals), densities vary dramatically, heavy outliers cannot be cleaned, features are mostly categorical, or $p \gg 2$ without dimensionality reduction first.

## 5. Common Mistakes & Debugging Tips
- **Unscaled features**: If clusters form strictly horizontal or vertical stripes, one axis has a much larger numeric range. Fix with `StandardScaler()`.
- **Interpreting standardized centroids directly**: Always call `scaler.inverse_transform(kmeans.cluster_centers_)` before presenting cluster means to business stakeholders.
- **Single random initialization**: Always use `init="k-means++"` and `n_init=10` (or `"auto"`).
- **Forgetting non-linearity**: Test `make_moons` or pair plots first to verify convexity.

## 6. Interview Q&A
**Q: If a K-Means plot shows a centroid sitting in empty space between two groups, what happened?**  
A: Either $K$ is too small (merging two distinct clusters so their average falls in the gap) or an outlier pulled the centroid away from the main dense mass.

**Q: Why might two runs of K-Means produce identical inertia yet swapped cluster colors?**  
A: Cluster label numbering (`0, 1, 2`) is arbitrary (label permutation invariance). Always compare partitions using `Adjusted Rand Index (ARI)` or centroid matching rather than raw label equality.

## 7. Cross-References
- Determine $K$: [Elbow Method](../02_Elbow_Method/README.md) · [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md)
- Audit per-point assignments: [Silhouette Plot](../03_Silhouette_Plot/README.md)
- Visualize $p > 2$ features: [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
