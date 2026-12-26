# 🌳 Dendrogram

![Dendrogram](../../assets/38_dendrogram.png)

## 📑 Table of Contents
1. [Overview](#-overview)
2. [How the Dendrogram Fits into Clustering Workflows](#-how-the-dendrogram-fits-into-clustering-workflows)
3. [Key Concepts & Mathematical Formulation](#-key-concepts--mathematical-formulation)
4. [Quick Reference Table](#-quick-reference-table)
5. [Executable Python Example](#-executable-python-example)
6. [Practical ML Example: Truncated Dendrogram & Flat Cluster Extraction](#-practical-ml-example-truncated-dendrogram--flat-cluster-extraction)
7. [Real-World Use Cases](#-real-world-use-cases)
8. [Interview Q&A](#-interview-qa)
9. [Quick Revision](#-quick-revision)
10. [Cross-References & Official Documentation](#-cross-references--official-documentation)

---

## 📌 Overview

A **Dendrogram** is a branching tree diagram that records every merge step of **agglomerative (bottom-up) hierarchical clustering**. Leaves at the bottom represent individual observations (or truncated sub-clusters), and the height of each horizontal U-shaped connector equals the **inter-cluster dissimilarity (distance)** at which two branches merged. Drawing a horizontal cut line across the tree yields a flat partition with $k$ clusters—without having to guess $k$ before running the algorithm.

Read [theory.md](theory.md) for linkage formulas and cophenetic correlation, and [interpretation.md](interpretation.md) for choosing the optimal cut height.

---

## 🔄 How the Dendrogram Fits into Clustering Workflows

```mermaid
flowchart LR
    A["Scaled Data Matrix X"] --> B["Compute Pairwise Distances"]
    B --> C["Hierarchical Linkage<br/>(ward / complete / average / single)"]
    C --> D["Plot Dendrogram Tree<br/>(Inspect Merge Heights)"]
    D --> E["Draw Horizontal Cut Line<br/>at Largest Vertical Gap"]
    E --> F["Extract Flat Clusters via fcluster()"]
    F --> G["Validate with Silhouette Score<br/>& Profile Groups"]
```

---

## 🧮 Key Concepts & Mathematical Formulation

Common **linkage criteria** define the distance $D(A, B)$ between two clusters $A$ and $B$:

- **Single Linkage (nearest neighbor)**:
$$
D_{\text{single}}(A, B) = \min_{a \in A,\; b \in B} d(a, b)
$$

- **Complete Linkage (farthest neighbor)**:
$$
D_{\text{complete}}(A, B) = \max_{a \in A,\; b \in B} d(a, b)
$$

- **Average Linkage (UPGMA)**:
$$
D_{\text{average}}(A, B) = \frac{1}{|A|\,|B|} \sum_{a \in A} \sum_{b \in B} d(a, b)
$$

- **Ward's Linkage (minimum variance increase)**:
$$
D_{\text{ward}}(A, B) = \sqrt{\frac{2\,|A|\,|B|}{|A| + |B|}} \; \left\| \mu_A - \mu_B \right\|_2
$$

**Cophenetic Correlation Coefficient (CPCC)** measures how faithfully the dendrogram preserves original pairwise distances $d_{ij}$ via tree merge heights $c_{ij}$:

$$
c = \frac{\sum_{i < j} (d_{ij} - \bar{d})(c_{ij} - \bar{c})}{\sqrt{\sum_{i < j}(d_{ij} - \bar{d})^2 \sum_{i < j}(c_{ij} - \bar{c})^2}}
$$

---

## 📋 Quick Reference Table

| Property | Details |
|---|---|
| **Chart Type** | Hierarchical merge tree (U-shaped connectors) |
| **X-axis** | Observation indices / leaf labels (or truncated leaf counts) |
| **Y-axis** | Linkage / cophenetic merge distance |
| **Core API** | `scipy.cluster.hierarchy.linkage`, `dendrogram`, `fcluster`, `cophenet` |
| **Optimal Cut Rule** | Largest vertical distance with no horizontal crossing |
| **Complexity** | $O(n^2)$ memory, $O(n^2)$–$O(n^3)$ time |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import pdist

# 1. Load & standardize Iris (sample 60 rows for crisp readability)
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
rng = np.random.default_rng(42)
idx = rng.choice(len(X), size=60, replace=False)
X_sub = X[idx]
y_sub = [iris.target_names[t][:3] for t in iris.target[idx]]

# 2. Compute Ward linkage & cophenetic correlation
Z = linkage(X_sub, method="ward")
coph_corr, _ = cophenet(Z, pdist(X_sub))

# 3. Plot Dendrogram with horizontal cut line
fig, ax = plt.subplots(figsize=(12, 5.5))
dendrogram(
    Z,
    labels=y_sub,
    leaf_rotation=90,
    leaf_font_size=8,
    color_threshold=10.0,
    ax=ax,
)
ax.axhline(10.0, color="#d62728", linestyle="--", linewidth=1.8, label="Cut Line (k=3)")
ax.set_title(f"Ward Hierarchical Clustering Dendrogram (Cophenetic r = {coph_corr:.3f})", fontsize=14, fontweight="bold")
ax.set_xlabel("Sample (Species Prefix)")
ax.set_ylabel("Ward Linkage Distance")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🛒 Practical ML Example: Truncated Dendrogram & Flat Cluster Extraction

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

X = StandardScaler().fit_transform(load_wine().data)
Z = linkage(X, method="ward")

# Truncate to last 20 merged clusters so large datasets stay readable
fig, ax = plt.subplots(figsize=(10, 5))
dendrogram(Z, truncate_mode="lastp", p=20, show_leaf_counts=True, color_threshold=18, ax=ax)
ax.axhline(18, color="crimson", linestyle="--", linewidth=1.8, label="Cut Height = 18")
ax.set_title("Truncated Dendrogram — Wine Dataset (Last 20 Merges)")
ax.set_xlabel("Cluster Size (Leaves in Parentheses)")
ax.set_ylabel("Ward Distance")
ax.legend()
plt.tight_layout()
plt.show()

clusters = fcluster(Z, t=18, criterion="distance")
unique, counts = np.unique(clusters, return_counts=True)
print("Extracted Clusters:", dict(zip(unique.tolist(), counts.tolist())))
```

---

## 🌍 Real-World Use Cases

- **Bioinformatics & Genomics**: Clustering genes or patient samples by expression profiles (often paired with a heatmap).
- **Phylogenetics**: Reconstructing evolutionary trees from genetic or morphological distances.
- **Customer & Product Taxonomies**: Building multi-level segment hierarchies (e.g., macro-segment → persona → micro-tier).
- **Anomaly Detection**: Identifying isolated observations that remain unmerged until the very top of the tree.

---

## 🎤 Interview Q&A

**Q1: How do you decide where to cut a dendrogram?**  
A: Look for the **largest vertical gap** (longest unbroken vertical stem) that no horizontal merge line crosses. Cutting across that gap yields clusters with the highest ratio of inter-cluster separation to intra-cluster distance.

**Q2: What is the difference between `single` and `ward` linkage?**  
A: `single` merges clusters using their *closest pair* of points, which handles elongated chains well but suffers from the **chaining effect**. `ward` merges clusters that minimize the *increase in total within-cluster variance*, producing compact, balanced, spherical clusters.

**Q3: Does horizontal proximity of two leaves on the X-axis mean they are close?**  
A: **No!** Two adjacent leaves belonging to different high-level branches can be very far apart. Only the **height of their lowest common ancestor (horizontal bridge)** measures true dissimilarity.

---

## ⚡ Quick Revision

- Merge height = dissimilarity between joined clusters (read vertically, **not** horizontally!).
- Cut across the **longest uninterrupted vertical jump** for flat clusters.
- Use `truncate_mode="lastp"` for datasets with more than ~80 samples.
- Check `cophenet(Z, pdist(X))` to quantify how faithfully the tree reflects true distances.

---

## 🔗 Cross-References & Official Documentation

- **Related Graphs**: [Elbow Method](../02_Elbow_Method/README.md) · [Silhouette Score Comparison](../04_Silhouette_Score_Comparison/README.md) · [PCA Cluster Visualization](../06_PCA_Cluster_Visualization/README.md)
- **Official Docs**: [SciPy `hierarchy.dendrogram`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html) · [SciPy `hierarchy.linkage`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html) · [scikit-learn Hierarchical Clustering](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering)
