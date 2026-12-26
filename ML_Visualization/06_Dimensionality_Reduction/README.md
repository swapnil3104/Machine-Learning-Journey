# 📉 Category 06: Dimensionality Reduction

Welcome to **Category 06: Dimensionality Reduction** of the Machine Learning Visualization Library. This module covers the essential diagnostic and exploratory plots used to compress high-dimensional data, diagnose intrinsic dimensionality, inspect linear vs. nonlinear manifold structure, and visualize feature embeddings before modeling or reporting.

---

## 🗺️ Dimensionality Reduction Workflow

```mermaid
flowchart TD
    A["High-Dimensional Dataset\n(n samples x d features)"] --> B["Standardize / Scale Features\n(StandardScaler)"]
    B --> C{"What is your goal?"}
    C -->|Choose number of components k| D["PCA Explained Variance\n& Scree Plot"]
    D --> E["Select k via 90-95% threshold\nor Elbow / Kaiser rule"]
    E --> F["Linear 2D / 3D Projection\n(PCA 2D / PCA 3D)"]
    C -->|Explore nonlinear clusters| G["t-SNE Visualization\n(local neighborhoods)"]
    C -->|Explore global + local manifold| H["UMAP Visualization\n(fast scalable embedding)"]
    F --> I["Interpret loadings, variance,\nclusters & outliers"]
    G --> I
    H --> I
```

---

## 🧭 Navigation Table

| # | Visualization | Folder | Best For | Method Type | Image Preview |
|---|---|---|---|---|---|
| 01 | **PCA Explained Variance** | [`01_PCA_Explained_Variance/`](./01_PCA_Explained_Variance/README.md) | Choosing `k` using individual & cumulative variance thresholds (e.g., 90%, 95%) | Linear (Diagnostic) | `40_pca_explained_variance.png` |
| 02 | **Scree Plot** | [`02_Scree_Plot/`](./02_Scree_Plot/README.md) | Detecting the elbow point, Kaiser criterion, and parallel analysis cutoff | Linear (Diagnostic) | `41_scree_plot.png` |
| 03 | **PCA 2D Visualization** | [`03_PCA_2D_Visualization/`](./03_PCA_2D_Visualization/README.md) | Fast, interpretable linear 2D projection with variance axes & feature loadings | Linear (Projection) | `42_pca_2d_visualization.png` |
| 04 | **PCA 3D Visualization** | [`04_PCA_3D_Visualization/`](./04_PCA_3D_Visualization/README.md) | Capturing an extra principal component when 2D misses class separability | Linear (Projection) | `43_pca_3d_visualization.png` |
| 05 | **t-SNE Visualization** | [`05_tSNE_Visualization/`](./05_tSNE_Visualization/README.md) | Discovering fine-grained local clusters in nonlinear high-dimensional data | Nonlinear (Manifold) | `44_tsne_visualization.png` |
| 06 | **UMAP Visualization** | [`06_UMAP_Visualization/`](./06_UMAP_Visualization/README.md) | Fast, scalable nonlinear embedding preserving both local and global structure | Nonlinear (Manifold) | `45_umap_visualization.png` |

---

## 📚 Summary of All 6 Graphs

### 1. [PCA Explained Variance](./01_PCA_Explained_Variance/README.md)
Combines a bar chart of individual explained variance ratios with a cumulative variance step/line curve. Helps practitioners rigorously trade off dimensionality compression against information loss.
- **Files**: [`README.md`](./01_PCA_Explained_Variance/README.md) | [`theory.md`](./01_PCA_Explained_Variance/theory.md) | [`interpretation.md`](./01_PCA_Explained_Variance/interpretation.md) | [`pca_explained_variance.ipynb`](./01_PCA_Explained_Variance/pca_explained_variance.ipynb)

### 2. [Scree Plot](./02_Scree_Plot/README.md)
Plots principal component eigenvalues (or explained variance ratios) in descending order to pinpoint the "elbow" where signal gives way to noise. Commonly paired with the Kaiser criterion ($\lambda > 1$) for standardized data.
- **Files**: [`README.md`](./02_Scree_Plot/README.md) | [`theory.md`](./02_Scree_Plot/theory.md) | [`interpretation.md`](./02_Scree_Plot/interpretation.md) | [`scree_plot.ipynb`](./02_Scree_Plot/scree_plot.ipynb)

### 3. [PCA 2D Visualization](./03_PCA_2D_Visualization/README.md)
Projects high-dimensional samples onto the top two orthogonal principal components (`PC1`, `PC2`). Supports biplot loading arrows to reveal which original features drive variance and cluster separation.
- **Files**: [`README.md`](./03_PCA_2D_Visualization/README.md) | [`theory.md`](./03_PCA_2D_Visualization/theory.md) | [`interpretation.md`](./03_PCA_2D_Visualization/interpretation.md) | [`pca_2d_visualization.ipynb`](./03_PCA_2D_Visualization/pca_2d_visualization.ipynb)

### 4. [PCA 3D Visualization](./04_PCA_3D_Visualization/README.md)
Extends linear projection to three orthogonal axes (`PC1`, `PC2`, `PC3`) to resolve overlapping clusters that collide in a 2D plane. Useful when the third component captures a meaningful fraction of total variance.
- **Files**: [`README.md`](./04_PCA_3D_Visualization/README.md) | [`theory.md`](./04_PCA_3D_Visualization/theory.md) | [`interpretation.md`](./04_PCA_3D_Visualization/interpretation.md) | [`pca_3d_visualization.ipynb`](./04_PCA_3D_Visualization/pca_3d_visualization.ipynb)

### 5. [t-SNE Visualization](./05_tSNE_Visualization/README.md)
Non-linear manifold method that converts Euclidean distances into conditional probabilities and minimizes Kullback-Leibler divergence between high- and low-dimensional neighborhoods. Ideal for exploring local cluster structure—never for measuring global distances or cluster sizes.
- **Files**: [`README.md`](./05_tSNE_Visualization/README.md) | [`theory.md`](./05_tSNE_Visualization/theory.md) | [`interpretation.md`](./05_tSNE_Visualization/interpretation.md) | [`tsne_visualization.ipynb`](./05_tSNE_Visualization/tsne_visualization.ipynb)

### 6. [UMAP Visualization](./06_UMAP_Visualization/README.md)
Uniform Manifold Approximation and Projection builds a fuzzy topological graph and optimizes a low-dimensional layout using cross-entropy loss. Much faster than t-SNE, supports `.transform()` on new data, and better preserves global structure.
- **Files**: [`README.md`](./06_UMAP_Visualization/README.md) | [`theory.md`](./06_UMAP_Visualization/theory.md) | [`interpretation.md`](./06_UMAP_Visualization/interpretation.md) | [`umap_visualization.ipynb`](./06_UMAP_Visualization/umap_visualization.ipynb)

---

## ⚖️ Quick Method Comparison

| Criterion | PCA (2D/3D) | t-SNE | UMAP |
|---|---|---|---|
| **Transformation** | Linear, orthogonal | Nonlinear, probabilistic | Nonlinear, topological |
| **Preserves Global Structure** | High (exact variance) | Low (distorted) | Moderate to High |
| **Preserves Local Structure** | Moderate | Very High | High |
| **Deterministic** | Yes (up to sign flip) | No (seed & init sensitive) | Nearly (seed sensitive) |
| **Out-of-Sample `.transform()`** | Yes | No (standard sklearn) | Yes |
| **Typical Runtime** | Very Fast $O(nd^2)$ | Slow $O(n^2)$ / $O(n \log n)$ | Fast $O(n^{1.14})$ |
| **Supervised Feature Input** | Yes (with leak-free fit) | Visualization only | Visualization / preprocessing |

---

## 🔗 Related Library Resources
- [Main Visualization Library README](../README.md)
- [Graph Selection Guide](../GRAPH_SELECTION_GUIDE.md)
- [Visualization Cheatsheet](../ML_VISUALIZATION_CHEATSHEET.md)
- [Complete Index](../INDEX.md)
