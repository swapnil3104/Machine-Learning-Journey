# Interpretation: Dendrogram

## 1. Step-by-Step Reading Guide
1. **Ignore horizontal adjacency**: Two leaves placed next to each other are NOT necessarily similar.
2. **Trace upward to their common bridge**: Similarity is encoded strictly by the **height** of the U-shaped bar connecting two branches.
3. **Find the longest vertical jump**: Scan vertically for the tallest band where no horizontal merges occur.
4. **Draw the cut line** across that tall gap and count the number of vertical stems intersected → that is $k$.
5. **Check for late-joining singletons**: A lone branch climbing almost to the top before merging signals an outlier.
6. **Check cophenetic correlation**: Values $c > 0.75$ indicate the tree preserves pairwise distances faithfully.

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Action |
|---|---|---|
| Tall clean vertical gap separating $k$ compact sub-trees | Strong, natural $k$-cluster hierarchy | Cut across gap with `fcluster()` |
| Staircase-like cascading single merges ("ladder") | Single-linkage **chaining effect** | Switch to `ward`, `complete`, or `average` linkage |
| Single leaf merging near the very top | Isolated extreme outlier | Inspect/clean record before re-fitting |
| All merges packed evenly from bottom to top with no tall gap | Weak hierarchical structure / uniform noise | Check Silhouette Score; verify whether clusters exist |
| Two distinct horizontal cut gaps at different heights | Multi-scale taxonomy (e.g., 2 macro, 5 micro) | Choose cut height matching business granularity |

## 3. Good vs. Bad Patterns
- **Good Dendrogram**: Compact low-height sub-trees separated by tall vertical trunks, high cophenetic correlation ($>0.75$), balanced branches.
- **Bad Dendrogram**: Unreadable dense forest of overlapping leaves (untruncated large $n$), staircase chaining, or nearly equal merge heights throughout.

## 4. When to Use / When NOT to Use
- **Use when**: Small-to-medium datasets ($n \le 5{,}000$), exploratory taxonomy discovery, bioinformatics/phylogenetics, or when stakeholders need nested groups.
- **Do NOT use when**: Massive datasets ($n > 50{,}000$) where $O(n^2)$ memory explodes—use MiniBatchKMeans or BIRCH instead.

## 5. Common Mistakes & Debugging Tips
- **Reading X-axis distance as similarity**: Always look up to the lowest common merge height.
- **Using Ward with non-Euclidean metrics**: Ward's variance formula is mathematically defined only for Euclidean distances.
- **Plotting 1,000 raw leaves**: Always use `truncate_mode="lastp", p=20` or `p=30` so merge structure stays legible.

## 6. Interview Q&A
**Q: Why is Ward linkage usually the default choice for tabular numeric data?**  
A: It minimizes total within-cluster variance increase at each merge (mirroring K-Means' objective), producing balanced, compact clusters that avoid single-linkage chaining.

**Q: Can you flip left/right branches of a dendrogram without changing the clustering?**  
A: Yes. At every internal node, swapping the left and right child sub-trees produces an identically valid dendrogram representing the exact same hierarchy.

## 7. Cross-References
- Quantify flat cut quality: [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [Silhouette Plot](../03_Silhouette_Plot/README.md)
- Visualize extracted clusters in 2D: [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
