# Theory: Dendrogram

![Dendrogram](../../assets/38_dendrogram.png)

## 1. Definition
A **Dendrogram** (from Greek *dendron* = tree, *gramma* = drawing) is a rooted binary tree visualizing the nested sequence of merges performed by **agglomerative hierarchical clustering**. Each leaf represents an observation (or truncated cluster); each internal node represents the fusion of two child clusters at a height equal to their inter-cluster dissimilarity.

## 2. Importance
Unlike K-Means, hierarchical clustering produces an entire family of partitions simultaneously for every $k \in \{1, \dots, n\}$. The dendrogram exposes multi-scale structure—showing both coarse super-clusters and fine-grained sub-clusters in a single diagram.

## 3. Information Represented
- **Merge order** (bottom-to-top greedy sequence).
- **Dissimilarity magnitude** (vertical height of each U-shaped merge bridge).
- **Nested taxonomy** (which clusters live inside broader parent clusters).
- **Potential outliers** (singleton leaves joining only near the root).

## 4. X / Y Axes
- **X-axis**: Observations (or leaf cluster counts when truncated), ordered purely to prevent branch crossings.
- **Y-axis**: Distance / dissimilarity metric at merge time (depends on chosen linkage method).

## 5. Components & Terminology
| Term | Definition |
|---|---|
| **Leaf** | Bottom terminal node representing 1 sample (or $p$ grouped samples when truncated) |
| **Clade / Branch** | Sub-tree representing a cluster at a given height |
| **Bridge Height** | Y-coordinate where two clades merge (cophenetic distance) |
| **Cut Line (`t`)** | Horizontal threshold slicing the tree into flat clusters |
| **Linkage Criterion** | Rule defining distance between two multi-point clusters |
| **Chaining Effect** | Single linkage forming long stringy clusters by bridging noise points |
| **Cophenetic Distance ($c_{ij}$)** | Height of the lowest common ancestor joining points $i$ and $j$ |

## 6. Mathematical Formulas

**Linkage Criteria:**
- Single: $D(A, B) = \min_{a \in A, b \in B} d(a, b)$
- Complete: $D(A, B) = \max_{a \in A, b \in B} d(a, b)$
- Average: $D(A, B) = \frac{1}{|A||B|} \sum_{a \in A} \sum_{b \in B} d(a, b)$
- Ward: $\Delta \text{SSE}(A, B) = \frac{|A||B|}{|A| + |B|} \|\mu_A - \mu_B\|_2^2$

**Cophenetic Correlation Coefficient:**
$$
\text{CPCC} = \frac{\sum_{i < j}(d_{ij} - \bar{d})(c_{ij} - \bar{c})}{\sqrt{\sum_{i < j}(d_{ij} - \bar{d})^2 \sum_{i < j}(c_{ij} - \bar{c})^2}}
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: Converts a symmetric pairwise distance matrix into an **ultrametric tree** satisfying the strong triangle inequality $c_{ik} \le \max(c_{ij}, c_{jk})$.
- **ML view**: A deterministic (zero random initialization), non-parametric clustering hierarchy producing interpretable nested groups without requiring $k$ up front.

## 8. Key Assumptions
1. Valid pairwise distance metric (`euclidean` required for Ward linkage).
2. Features scaled when combining heterogeneous units.
3. Dataset size is small-to-medium ($n$ typically $< 10{,}000$) due to $O(n^2)$ distance matrix storage.
4. Greedy merges are final (earlier suboptimal merges cannot be undone).

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| No need to pre-specify $k$; reveals full nested hierarchy | $O(n^2)$ memory and $O(n^2)$–$O(n^3)$ compute cost |
| Deterministic (no random seed variance) | Greedy merges are irreversible |
| Supports custom distance matrices (Jaccard, cosine, DTW) | Visual clutter for $n > 100$ without truncation |
| Outliers stand out clearly as late-merging singletons | Sensitive to choice of linkage criterion |

---

## 🔗 Official Documentation & References

- [SciPy `hierarchy.dendrogram`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html)
- [SciPy `hierarchy.linkage`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)
- [scikit-learn Hierarchical Clustering](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering)
