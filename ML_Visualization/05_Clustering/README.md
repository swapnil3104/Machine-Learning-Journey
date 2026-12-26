# 🧩 Category 05: Clustering Visualizations

Welcome to **Category 05: Clustering** of the Machine Learning Visualization Guide. Unsupervised clustering discovers natural groupings inside unlabeled datasets—whether segmenting customers, grouping genes, compressing images, or uncovering anomalies. Because there are no ground-truth labels during training, **visual diagnostics are essential** for choosing the number of clusters $k$, assessing separation and cohesion, comparing linkage strategies, and interpreting high-dimensional assignments in 2D space.

---

## 🗺️ Category Navigation & Graph Index

| # | Visualization | Primary Question Answered | Key Metric / Concept | Docs & Notebook |
|---|---|---|---|---|
| 01 | **K-Means Cluster Plot** | *How are observations partitioned around centroids in 2D?* | Voronoi regions, centroids $\mu_k$, inertia | [README](01_KMeans_Cluster_Plot/README.md) · [Theory](01_KMeans_Cluster_Plot/theory.md) · [Interpretation](01_KMeans_Cluster_Plot/interpretation.md) · [Notebook](01_KMeans_Cluster_Plot/kmeans_cluster_plot.ipynb) |
| 02 | **Elbow Method** | *Where does adding another cluster yield diminishing returns?* | WCSS / Inertia vs. $k$ inflection point | [README](02_Elbow_Method/README.md) · [Theory](02_Elbow_Method/theory.md) · [Interpretation](02_Elbow_Method/interpretation.md) · [Notebook](02_Elbow_Method/elbow_method.ipynb) |
| 03 | **Silhouette Plot** | *How well-matched is every single point to its own cluster?* | Per-sample silhouette coefficient $s(i)$ | [README](03_Silhouette_Plot/README.md) · [Theory](03_Silhouette_Plot/theory.md) · [Interpretation](03_Silhouette_Plot/interpretation.md) · [Notebook](03_Silhouette_Plot/silhouette_plot.ipynb) |
| 04 | **Silhouette Score Comparison** | *Which value of $k$ or algorithm gives the best global separation?* | Mean silhouette score $\bar{s}$ across $k$ / models | [README](04_Silhouette_Score_Comparison/README.md) · [Theory](04_Silhouette_Score_Comparison/theory.md) · [Interpretation](04_Silhouette_Score_Comparison/interpretation.md) · [Notebook](04_Silhouette_Score_Comparison/silhouette_score_comparison.ipynb) |
| 05 | **Dendrogram** | *What is the nested hierarchical merge structure of the data?* | Linkage distance, cophenetic correlation | [README](05_Dendrogram/README.md) · [Theory](05_Dendrogram/theory.md) · [Interpretation](05_Dendrogram/interpretation.md) · [Notebook](05_Dendrogram/dendrogram.ipynb) |
| 06 | **PCA Cluster Visualization** | *How do clusters from $p > 2$ features project into 2D?* | Principal components PC1/PC2, explained variance | [README](06_PCA_Cluster_Visualization/README.md) · [Theory](06_PCA_Cluster_Visualization/theory.md) · [Interpretation](06_PCA_Cluster_Visualization/interpretation.md) · [Notebook](06_PCA_Cluster_Visualization/pca_cluster_visualization.ipynb) |

---

## 🔄 Recommended Clustering Diagnostic Workflow

```mermaid
flowchart TD
    A["Raw Unlabeled Dataset (X)"] --> B["Preprocess & Scale Features<br/>(StandardScaler / RobustScaler)"]
    B --> C{"Hierarchical or<br/>Partitional Exploration?"}
    C -->|Hierarchical| D["05 Dendrogram<br/>(Inspect Merge Heights & Cut Level)"]
    C -->|Partitional / K-Means| E["02 Elbow Method<br/>(WCSS vs. k)"]
    E --> F["04 Silhouette Score Comparison<br/>(Validate Optimal k & Algorithm)"]
    D --> F
    F --> G["03 Silhouette Plot<br/>(Check Per-Cluster Width & Negatives)"]
    G --> H{"Feature Count p = 2?"}
    H -->|Yes| I["01 K-Means Cluster Plot<br/>(Direct Feature Space + Centroids)"]
    H -->|No (p > 2)| J["06 PCA Cluster Visualization<br/>(PC1 vs. PC2 + Explained Variance)"]
    I --> K["Profile Clusters & Deploy Segments"]
    J --> K
```

---

## 📚 Summary of All 6 Graphs

### 01. [K-Means Cluster Plot](01_KMeans_Cluster_Plot/README.md)
Maps each observation to a color-coded cluster alongside its learned centroid marker ($\mu_k$) and optional Voronoi decision boundaries. Best for inspecting cluster geometry, compactness, overlap, and outlier pull in two features.

### 02. [Elbow Method](02_Elbow_Method/README.md)
Plots Within-Cluster Sum of Squares (WCSS / inertia) against candidate cluster counts $k = 1, 2, \dots, K_{\max}$. Identifies the "elbow" where the rate of variance reduction drops sharply, balancing simplicity against reconstruction fidelity.

### 03. [Silhouette Plot](03_Silhouette_Plot/README.md)
Displays sorted horizontal silhouette coefficient bars $s(i) \in [-1, 1]$ grouped by cluster, with a vertical reference line for the global mean $\bar{s}$. Reveals unevenly sized clusters, thin/weak groups, and misassigned samples with negative scores.

### 04. [Silhouette Score Comparison](04_Silhouette_Score_Comparison/README.md)
Summarizes the mean silhouette score $\bar{s}$ across multiple values of $k$ or competing algorithms (e.g., K-Means vs. Agglomerative vs. Gaussian Mixture vs. DBSCAN). Turns per-sample geometry into a crisp model-selection curve or bar chart.

### 05. [Dendrogram](05_Dendrogram/README.md)
Renders a tree diagram of agglomerative (bottom-up) hierarchical clustering merges, where branch height equals inter-cluster dissimilarity under the chosen linkage criterion (`ward`, `complete`, `average`, `single`). Cutting horizontally at a chosen height yields flat clusters without pre-specifying $k$.

### 06. [PCA Cluster Visualization](06_PCA_Cluster_Visualization/README.md)
Projects high-dimensional clustered data onto its first two orthogonal Principal Components (PC1 and PC2) using PCA. Essential for visually auditing clustering quality when $p > 2$, provided you report the cumulative explained variance ratio.

---

## 🧭 Quick Selection Guide

| Scenario | Go To |
|---|---|
| You have 2 numeric features and want to see centroids and cluster boundaries | [01 K-Means Cluster Plot](01_KMeans_Cluster_Plot/README.md) |
| You need a fast first guess for $k$ in K-Means | [02 Elbow Method](02_Elbow_Method/README.md) |
| Elbow curve is smooth/ambiguous and you want a sharper quantitative peak | [04 Silhouette Score Comparison](04_Silhouette_Score_Comparison/README.md) |
| You want to detect misassigned points or unequal cluster thicknesses | [03 Silhouette Plot](03_Silhouette_Plot/README.md) |
| You want nested sub-groups or don't know $k$ ahead of time (small/medium $n$) | [05 Dendrogram](05_Dendrogram/README.md) |
| Your model uses 4, 10, or 100+ features and you need a 2D sanity check | [06 PCA Cluster Visualization](06_PCA_Cluster_Visualization/README.md) |

---

## 🔗 Related Repository Guides

- [Graph Selection Guide](../GRAPH_SELECTION_GUIDE.md)
- [ML Visualization Cheatsheet](../ML_VISUALIZATION_CHEATSHEET.md)
- [Master Index](../INDEX.md)
- [Main ML Visualization README](../README.md)
