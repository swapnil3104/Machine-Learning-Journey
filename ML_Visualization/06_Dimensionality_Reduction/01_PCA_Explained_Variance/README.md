# 📊 PCA Explained Variance Plot

![PCA Explained Variance](../../assets/40_pca_explained_variance.png)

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
The **PCA Explained Variance Plot** displays how much total variance in a standardized dataset is captured by each principal component (**individual variance**, bars) and by the first $k$ components combined (**cumulative variance**, line/step curve). It is the primary quantitative tool for choosing the optimal number of principal components $k$ before downstream modeling, clustering, or compression.

| Property | Detail |
|---|---|
| **Chart Type** | Dual bar chart + cumulative line plot (Pareto-style) |
| **X-Axis** | Principal Component index (`PC1`, `PC2`, ..., `PCd`) |
| **Y-Axis** | Explained Variance Ratio (0 to 1, or 0% to 100%) |
| **Key Decision** | Smallest $k$ where cumulative variance $\ge \tau$ (commonly 0.90 or 0.95) |
| **Prerequisites** | Feature scaling via `StandardScaler` when features have differing units |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["Raw Feature Matrix X"] --> B["StandardScaler\n(mean=0, std=1)"]
    B --> C["Fit Full PCA\n(n_components=None)"]
    C --> D["Extract explained_variance_ratio_"]
    D --> E["Compute np.cumsum(...)"]
    E --> F["Plot Bars + Cumulative Curve\nwith 90% & 95% Thresholds"]
    F --> G["Select Optimal k\nfor Downstream Pipeline"]
```

---

## 📐 Mathematical Formulas

Given centered (and usually standardized) data matrix $X \in \mathbb{R}^{n \times d}$ with covariance matrix $\Sigma = \frac{1}{n-1} X^\top X$:

$$\Sigma v_j = \lambda_j v_j, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$$

The **individual explained variance ratio** of component $j$ is:

$$\text{EVR}_j = \frac{\lambda_j}{\sum_{i=1}^{d} \lambda_i}$$

The **cumulative explained variance ratio** for the first $k$ components is:

$$\text{CEVR}(k) = \sum_{j=1}^{k} \text{EVR}_j = \frac{\sum_{j=1}^{k} \lambda_j}{\sum_{i=1}^{d} \lambda_i}$$

The optimal component count at threshold $\tau \in (0, 1)$ is:

$$k^* = \min \left\{ k \in \{1,\dots,d\} \mid \text{CEVR}(k) \ge \tau \right\}$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load and standardize data
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
X_scaled = StandardScaler().fit_transform(X)

# 2. Fit full PCA
pca = PCA()
pca.fit(X_scaled)

evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
components = np.arange(1, len(evr) + 1)

# 3. Determine k for 90% and 95% thresholds
k_90 = int(np.argmax(cum_evr >= 0.90) + 1)
k_95 = int(np.argmax(cum_evr >= 0.95) + 1)
print(f"Components for 90% variance: {k_90} ({cum_evr[k_90 - 1]:.2%})")
print(f"Components for 95% variance: {k_95} ({cum_evr[k_95 - 1]:.2%})")

# 4. Plot Individual & Cumulative Explained Variance
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(10, 5.5))

bars = ax.bar(components, evr * 100, alpha=0.75, color="#4C72B0", label="Individual Variance (%)")
ax.plot(components, cum_evr * 100, color="#DD8452", marker="o", linewidth=2.2, label="Cumulative Variance (%)")

ax.axhline(90, color="#55A868", linestyle="--", linewidth=1.3, label="90% Threshold")
ax.axhline(95, color="#C44E52", linestyle="--", linewidth=1.3, label="95% Threshold")
ax.axvline(k_95, color="#C44E52", linestyle=":", linewidth=1.3, alpha=0.8)

ax.scatter([k_95], [cum_evr[k_95 - 1] * 100], color="#C44E52", zorder=5, s=80)
ax.annotate(
    f"k={k_95} ({cum_evr[k_95 - 1]:.1%})",
    xy=(k_95, cum_evr[k_95 - 1] * 100),
    xytext=(k_95 - 2.2, cum_evr[k_95 - 1] * 100 - 12),
    arrowprops=dict(arrowstyle="->", color="#C44E52"),
    fontsize=10,
    fontweight="bold",
    color="#C44E52",
)

ax.set_xticks(components)
ax.set_ylim(0, 108)
ax.set_xlabel("Principal Component", fontsize=11)
ax.set_ylabel("Explained Variance (%)", fontsize=11)
ax.set_title("PCA Explained Variance — Wine Dataset (13 Features)", fontsize=13, fontweight="bold")
ax.legend(loc="center right")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Using the explained variance cutoff inside a leak-free `Pipeline` on the **Breast Cancer Wisconsin** dataset (30 correlated features):

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X, y = load_breast_cancer(return_X_y=True)

for setting in [None, 0.90, 0.95, 0.99]:
    steps = [("scaler", StandardScaler())]
    if setting is not None:
        steps.append(("pca", PCA(n_components=setting)))
    steps.append(("clf", LogisticRegression(max_iter=1000)))
    pipe = Pipeline(steps)
    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    label = "All 30 features" if setting is None else f"PCA ({int(setting*100)}% var)"
    print(f"{label:18s} -> CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

**Typical Insight**: Keeping 95% of variance compresses 30 features down to ~10 orthogonal components while preserving nearly identical classification accuracy.

---

## 🌍 Real-World Use Cases
1. **Genomics & Bioinformatics**: Reducing 20,000+ gene expression measurements to 20–50 PCs capturing biological variation before clustering or survival analysis.
2. **Computer Vision (Eigenfaces / Compression)**: Determining how many eigencomponents preserve recognizable facial detail with minimal MSE reconstruction error.
3. **Financial Risk Factors**: Identifying how many orthogonal factors (market, value, momentum) explain 90%+ of portfolio return variance.
4. **Sensor & IoT Telemetry**: Removing collinear sensor channels prior to anomaly detection or real-time edge deployment.

---

## 🎤 Interview Q&A

**Q1. What is the difference between `explained_variance_` and `explained_variance_ratio_` in scikit-learn?**
`explained_variance_` contains the raw eigenvalues $\lambda_j$ (amount of variance along each PC in squared feature units). `explained_variance_ratio_` normalizes them by $\sum \lambda_i$ so all ratios sum to 1.

**Q2. If 95% of variance is retained, does that guarantee 95% of predictive accuracy?**
No. PCA is unsupervised—it maximizes total variance, not target correlation. A tiny low-variance component (e.g., 1%) can occasionally carry the exact signal separating two classes.

**Q3. Why must you standardize features before reading an Explained Variance plot?**
Without standardization, a feature measured in thousands (e.g., salary) dominates the covariance matrix over a feature in decimals (e.g., interest rate), making `PC1` artificially explain 99%+ of variance purely due to units.

---

## ⚡ Quick Revision
- Individual EVR: $\lambda_j / \sum \lambda_i$
- Cumulative EVR: $\sum_{j=1}^{k} \text{EVR}_j$
- Always fit `StandardScaler` + `PCA` **inside** CV folds to avoid data leakage.
- High early cumulative variance = strong feature correlation = high compression benefit.
- Near-diagonal straight line in cumulative curve = features are mostly uncorrelated = PCA adds little compression.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [Scree Plot](../02_Scree_Plot/README.md) · [PCA 2D Visualization](../03_PCA_2D_Visualization/README.md) · [PCA 3D Visualization](../04_PCA_3D_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [scikit-learn PCA User Guide](https://scikit-learn.org/stable/modules/decomposition.html#pca)
