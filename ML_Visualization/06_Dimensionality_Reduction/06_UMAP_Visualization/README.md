# 🗺️ UMAP Visualization

![UMAP Visualization](../../assets/45_umap_visualization.png)

> **Environment Note**: `umap-learn` is an optional third-party package and may not be installed in every environment. Install it with:
> ```bash
> pip install umap-learn
> ```
> When `umap-learn` is not installed in the build environment, the bundled illustrative PNG (`45_umap_visualization.png`) uses a **2D spectral manifold embedding** (`sklearn.manifold.SpectralEmbedding`) as a visual stand-in. The full official `umap.UMAP(...)` workflow is provided below and in [`umap_visualization.ipynb`](./umap_visualization.ipynb).

## 📑 Table of Contents
- [🎯 Overview](#-overview)
- [🗺️ Workflow Diagram](#-workflow-diagram)
- [📐 Mathematical Formulas](#-mathematical-formulas)
- [💻 Complete Python Implementation](#-complete-python-implementation)
- [🧪 Practical ML Example](#-practical-ml-example)
- [🌍 Real-World Use Cases](#-real-world-use-cases)
- [🎤 Interview Q&A](#-interview-qa)
- [⚡ Quick Revision](#-quick-revision)
- [🔗 Cross-References & Official Docs](#-cross-references--official-docs)

---

## 🎯 Overview
**UMAP** (*Uniform Manifold Approximation and Projection*) is a fast, scalable **nonlinear** dimensionality reduction algorithm grounded in Riemannian geometry and algebraic topology. Compared to [t-SNE](../05_tSNE_Visualization/README.md), UMAP is significantly faster on large datasets, better preserves **global structure** alongside local neighborhoods, and supports **out-of-sample `.transform()`** for unseen test data.

| Property | Detail |
|---|---|
| **Method Type** | Nonlinear, topological fuzzy-graph manifold embedding |
| **Package** | `umap-learn` (`import umap`) |
| **Key Hyperparameters** | `n_neighbors` (local vs. global scale), `min_dist` (cluster tightness), `metric` |
| **Out-of-Sample Support** | Yes (`reducer.transform(X_new)`) |
| **Runtime** | Much faster than t-SNE; scales comfortably to 100k+ samples |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["High-Dim Data X\n(n x d)"] --> B["StandardScaler"]
    B --> C["Build Fuzzy k-NN\nTopological Graph\n(n_neighbors)"]
    C --> D["Optimize 2D Layout\nvia Cross-Entropy Loss\n(min_dist)"]
    D --> E["2D UMAP Embedding\n(Local + Global Structure)"]
    E --> F["Optional: transform(X_test)\nfor Out-of-Sample Mapping"]
```

---

## 📐 Mathematical Formulas

**1. Local fuzzy simplicial set membership** (directed edge weight from $x_i$ to neighbor $x_j$):

$$w(x_i, x_j) = \exp\!\left( -\frac{\max(0, d(x_i, x_j) - \rho_i)}{\sigma_i} \right)$$

where $\rho_i$ is the distance to the nearest neighbor (ensuring local connectivity) and $\sigma_i$ is calibrated so that $\sum_j w(x_i, x_j) = \log_2(\text{n\_neighbors})$.

**2. Symmetrized fuzzy union** (undirected graph weights $p_{ij}$):

$$p_{ij} = w_{i|j} + w_{j|i} - w_{i|j} w_{j|i}$$

**3. Low-dimensional similarity** (smooth curve shaped by `a` and `b`, derived from `min_dist`):

$$q_{ij} = \left(1 + a \|y_i - y_j\|^{2b}\right)^{-1}$$

**4. Fuzzy Cross-Entropy Objective**:

$$C_{\text{UMAP}} = \sum_{i \ne j} \left[ p_{ij} \log \frac{p_{ij}}{q_{ij}} + (1 - p_{ij}) \log \frac{1 - p_{ij}}{1 - q_{ij}} \right]$$

Notice the **second term** $(1 - p_{ij}) \log \frac{1 - p_{ij}}{1 - q_{ij}}$! That repulsive term forces *dissimilar* points apart, which is why UMAP preserves global structure much better than t-SNE's KL divergence.

---

## 💻 Complete Python Implementation

```python
# Install if missing:
# pip install umap-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

# 1. Load & standardize dataset
digits = load_digits()
X_scaled = StandardScaler().fit_transform(digits.data)
y = digits.target

# 2. Fit official UMAP (with graceful fallback explanation if not installed)
try:
    import umap

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
    )
    X_emb = reducer.fit_transform(X_scaled)
    method_label = "UMAP (n_neighbors=15, min_dist=0.1)"
except ImportError:
    from sklearn.manifold import SpectralEmbedding

    print("umap-learn not installed. Run: pip install umap-learn")
    print("Falling back to 2D SpectralEmbedding for illustration.")
    reducer = SpectralEmbedding(n_components=2, n_neighbors=15, random_state=42)
    X_emb = reducer.fit_transform(X_scaled)
    method_label = "Spectral Embedding Fallback (install umap-learn for UMAP)"

# 3. Plot embedding
df = pd.DataFrame({"Dim 1": X_emb[:, 0], "Dim 2": X_emb[:, 1], "Digit": y})

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9.5, 7))
sns.scatterplot(
    data=df, x="Dim 1", y="Dim 2", hue="Digit",
    palette="tab10", s=26, alpha=0.82, legend="full", ax=ax
)
ax.set_title(f"{method_label} — Handwritten Digits", fontsize=13, fontweight="bold")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(title="Digit", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Projecting **unseen test samples** using UMAP's `.transform()` — a major practical advantage over standard scikit-learn `TSNE`:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# With umap-learn installed:
# import umap
# reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
# emb_train = reducer.fit_transform(X_train_s)
# emb_test = reducer.transform(X_test_s)  # Fast out-of-sample projection!
```

---

## 🌍 Real-World Use Cases
1. **Single-Cell Genomics (Scanpy / Seurat)**: Standard tool for mapping millions of cells into interactive 2D atlases.
2. **Large-Scale Vector Embedding Exploration**: Inspecting RAG document chunks, image embeddings, or user vectors in 2D.
3. **Interactive ML Debugging**: Projecting new production inference samples onto a frozen training UMAP map to spot data drift.
4. **Preprocessing for Density-Based Clustering**: Reducing high-dimensional text embeddings before `HDBSCAN`.

---

## 🎤 Interview Q&A

**Q1. Why does UMAP typically preserve global structure better than t-SNE?**
UMAP uses a **binary cross-entropy** loss with an explicit repulsive term for non-neighbors, and initializes via a **spectral embedding** (Laplacian Eigenmaps), preserving broader macro-relationships.

**Q2. What do `n_neighbors` and `min_dist` control?**
- `n_neighbors`: Controls the local-to-global tradeoff. Low values (5–10) emphasize tight local details; high values (50–100) preserve broader global structure.
- `min_dist`: Minimum spacing allowed between embedded points. Low values (`0.0–0.1`) pack clusters tightly; high values (`0.5–0.99`) spread points out more loosely.

**Q3. Can UMAP be run with cosine distance for text/NLP embeddings?**
Yes! Setting `metric="cosine"` is standard for L2-unnormalized sentence/document embeddings.

---

## ⚡ Quick Revision
- Install via `pip install umap-learn`.
- Faster than t-SNE, better global structure, supports `.transform()` for new data.
- `n_neighbors` = local vs. global balance; `min_dist` = cluster packing tightness.
- Cross-entropy loss includes **both** attractive (neighbor) and repulsive (non-neighbor) terms.
- Still a nonlinear embedding — always treat global distances as *qualitative* rather than exact Euclidean truth.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [t-SNE Visualization](../05_tSNE_Visualization/README.md) · [PCA 2D Visualization](../03_PCA_2D_Visualization/README.md) · [PCA 3D Visualization](../04_PCA_3D_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [UMAP-Learn Documentation](https://umap-learn.readthedocs.io/) · [McInnes et al. (2018) UMAP Paper](https://arxiv.org/abs/1802.03426)
