# 🌀 t-SNE Visualization

![t-SNE Visualization](../../assets/44_tsne_visualization.png)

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
**t-SNE** (*t-Distributed Stochastic Neighbor Embedding*) is a **nonlinear** dimensionality reduction algorithm designed specifically to visualize high-dimensional data in 2D or 3D. It preserves **local neighborhood structure** — keeping similar points close together — by minimizing the Kullback–Leibler (KL) divergence between similarity distributions in high- and low-dimensional space.

> **Golden Rule**: Use t-SNE to inspect **local clusters**, NEVER to interpret cluster *sizes*, cluster *densities*, or *global distances* between separated clusters!

| Property | Detail |
|---|---|
| **Method Type** | Nonlinear, probabilistic manifold embedding |
| **Key Hyperparameter** | `perplexity` (typical range: `5` to `50`; effective # of neighbors) |
| **Initialization** | `init="pca"` (recommended for better global stability) |
| **Output Purpose** | Exploratory visualization **only** (no `.transform()` for new data) |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["High-Dim Data X\n(e.g., 64+ features)"] --> B["StandardScaler"]
    B --> C["Optional PCA Pre-Reduction\n(to 30-50 PCs if d > 50)"]
    C --> D["TSNE(perplexity=30,\ninit='pca', random_state=42)"]
    D --> E["2D Embedding\n(Local Clusters Preserved)"]
    E --> F["Sanity Check Across\nMultiple Perplexities"]
```

---

## 📐 Mathematical Formulas

**1. High-dimensional similarities** (Gaussian kernel centered at point $x_i$, variance $\sigma_i^2$ matched to target `perplexity`):

$$p_{j|i} = \frac{\exp\!\left(-\|x_i - x_j\|^2 / 2\sigma_i^2\right)}{\sum_{k \ne i}\exp\!\left(-\|x_i - x_k\|^2 / 2\sigma_i^2\right)}, \qquad p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$$

**2. Low-dimensional similarities** (heavy-tailed **Student-t** distribution with 1 degree of freedom / Cauchy kernel to solve the **crowding problem**):

$$q_{ij} = \frac{\left(1 + \|y_i - y_j\|^2\right)^{-1}}{\sum_{k \ne l}\left(1 + \|y_k - y_l\|^2\right)^{-1}}$$

**3. Objective Function** (Kullback–Leibler divergence minimized via gradient descent):

$$C = \text{KL}(P \| Q) = \sum_{i \ne j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# 1. Load handwritten digits dataset (1797 samples x 64 pixels)
digits = load_digits()
X_scaled = StandardScaler().fit_transform(digits.data)
y = digits.target

# 2. Fit t-SNE (use init='pca' and learning_rate='auto')
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=42,
)
X_tsne = tsne.fit_transform(X_scaled)
print(f"Final KL divergence: {tsne.kl_divergence_:.4f}")

# 3. Visualize 2D embedding
df = pd.DataFrame({"t-SNE 1": X_tsne[:, 0], "t-SNE 2": X_tsne[:, 1], "Digit": y})

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9.5, 7))
sns.scatterplot(
    data=df, x="t-SNE 1", y="t-SNE 2", hue="Digit",
    palette="tab10", s=26, alpha=0.82, legend="full", ax=ax
)
ax.set_title("t-SNE Visualization — Handwritten Digits (perplexity=30)", fontsize=13, fontweight="bold")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(title="Digit", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Comparing **PCA vs. t-SNE** on nonlinear handwritten digits (`load_digits`) and checking sensitivity across `perplexity = [5, 30, 50]`:

```python
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X_s = StandardScaler().fit_transform(digits.data[:600])

for p in [5, 30, 50]:
    emb = TSNE(n_components=2, perplexity=p, init="pca", learning_rate="auto", random_state=42)
    emb.fit_transform(X_s)
    print(f"perplexity={p:2d} -> KL divergence: {emb.kl_divergence_:.4f}")
```

Notice that `perplexity=5` shatters global coherence into tiny micro-islands, whereas `perplexity=30` cleanly resolves the 10 digit clusters.

---

## 🌍 Real-World Use Cases
1. **Single-Cell RNA-seq Analysis**: Discovering rare cell subpopulations from thousands of gene expression counts.
2. **Deep Learning Embedding Inspection**: Visualizing penultimate-layer CNN/Transformer embeddings to spot mislabeled samples or class confusion.
3. **NLP Document / Word Clusters**: Checking whether semantic embeddings group related topics together.
4. **Anomaly & Label-Noise Auditing**: Finding points whose true label disagrees with every neighbor in the t-SNE cluster.

---

## 🎤 Interview Q&A

**Q1. Why does t-SNE use a Student-t distribution in low dimensions instead of a Gaussian?**
To solve the **crowding problem**. A heavy-tailed Student-t kernel lets moderately dissimilar high-dimensional points sit farther apart in 2D without crushing neighbors together at the origin.

**Q2. Can you feed t-SNE output into a K-Means or Random Forest model for production?**
Strongly discouraged. t-SNE is non-parametric (no `.transform()` for new samples), distorts global distances and cluster densities, and changes between runs. Use PCA or UMAP for downstream pipelines.

**Q3. What does `perplexity` intuitively represent?**
A smooth measure of the effective number of nearest neighbors considered around each point. It must be strictly smaller than `n_samples` (typically `5–50`).

---

## ⚡ Quick Revision
- Preserves **local** neighborhoods, **NOT** global distances or cluster sizes.
- Student-t kernel in 2D solves the **crowding problem**.
- Always test multiple `perplexity` values (e.g., `5, 30, 50`) before trusting a cluster!
- Pre-reduce very high-dimensional data ($d > 50$) with PCA first to denoise and speed up t-SNE.
- Prefer `init="pca"` and `learning_rate="auto"` in modern scikit-learn.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [PCA 2D Visualization](../03_PCA_2D_Visualization/README.md) · [UMAP Visualization](../06_UMAP_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [sklearn.manifold.TSNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html) · [How to Use t-SNE Effectively (Distill.pub)](https://distill.pub/2016/misread-tsne/)
