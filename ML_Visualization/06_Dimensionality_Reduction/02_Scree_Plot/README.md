# 📉 Scree Plot

![Scree Plot](../../assets/41_scree_plot.png)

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
A **Scree Plot** (named by Raymond Cattell in 1966 after the loose rock debris — *scree* — at the base of a cliff) plots the **eigenvalues** (or explained variance ratios) of principal components in descending order. Analysts look for the **elbow** where the steep drop (signal) transitions into a flat tail (noise).

| Property | Detail |
|---|---|
| **Chart Type** | Ordered line plot with circular markers |
| **X-Axis** | Principal Component Number (`1, 2, ..., d`) |
| **Y-Axis** | Eigenvalue $\lambda_j$ (or Explained Variance Ratio) |
| **Key Rules** | Cattell's Elbow Rule, Kaiser Criterion ($\lambda > 1$), Parallel Analysis |
| **Companion Plot** | [PCA Explained Variance Plot](../01_PCA_Explained_Variance/README.md) |

---

## 🗺️ Workflow Diagram

```mermaid
flowchart LR
    A["Standardized Matrix X"] --> B["Compute PCA Eigenvalues\n(pca.explained_variance_)"]
    B --> C["Plot λ_j vs Component Index j"]
    C --> D["Apply Stopping Rules"]
    D --> E["Elbow Point\n(Cattell)"]
    D --> F["Kaiser Line\n(λ = 1.0)"]
    D --> G["Parallel Analysis\n(Random Baseline)"]
```

---

## 📐 Mathematical Formulas

For standardized features (correlation matrix $R = \frac{1}{n-1} Z^\top Z$, where $\text{tr}(R) = d$):

$$\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0, \qquad \sum_{j=1}^d \lambda_j = d$$

**Kaiser Criterion** retains component $j$ if it explains more variance than a single standardized original variable:

$$\lambda_j > 1$$

**First-order marginal drop (slope)** between consecutive components:

$$\Delta_j = \lambda_j - \lambda_{j+1}$$

**Second-order discrete curvature** (helps quantify an elbow programmatically):

$$\kappa_j = \lambda_{j-1} - 2\lambda_j + \lambda_{j+1}$$

---

## 💻 Complete Python Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load & standardize Wine dataset
wine = load_wine()
X_scaled = StandardScaler().fit_transform(wine.data)

# 2. Fit PCA and extract eigenvalues
pca = PCA().fit(X_scaled)
eigenvalues = pca.explained_variance_
pcs = np.arange(1, len(eigenvalues) + 1)

# 3. Horn's Parallel Analysis baseline (random Gaussian data of same shape)
rng = np.random.default_rng(42)
random_eigs = []
for _ in range(50):
    X_rand = rng.standard_normal(X_scaled.shape)
    random_eigs.append(PCA().fit(X_rand).explained_variance_)
parallel_threshold = np.percentile(random_eigs, 95, axis=0)

k_kaiser = int(np.sum(eigenvalues > 1.0))
k_parallel = int(np.sum(eigenvalues > parallel_threshold))
print(f"Kaiser criterion (λ > 1): {k_kaiser} components")
print(f"Parallel analysis (95th pct): {k_parallel} components")

# 4. Plot Scree Plot
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9.5, 5.2))

ax.plot(pcs, eigenvalues, "o-", color="#2E6F95", linewidth=2.2, markersize=7, label="Observed Eigenvalues")
ax.plot(pcs, parallel_threshold, "--s", color="#55A868", linewidth=1.6, markersize=5, label="Parallel Analysis (95th pct)")
ax.axhline(1.0, color="#C44E52", linestyle=":", linewidth=1.6, label="Kaiser Criterion (λ = 1.0)")

ax.annotate("Elbow (k ≈ 3)", xy=(3, eigenvalues[2]), xytext=(4.3, eigenvalues[2] + 0.8),
            arrowprops=dict(arrowstyle="->", color="#2E6F95"), fontweight="bold", color="#2E6F95")

ax.set_xticks(pcs)
ax.set_xlabel("Principal Component Number", fontsize=11)
ax.set_ylabel("Eigenvalue (λ)", fontsize=11)
ax.set_title("Scree Plot with Kaiser Criterion & Parallel Analysis", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example

Comparing the **Elbow** rule on synthetic data with 4 true latent factors buried inside 20 noisy observed features:

```python
from sklearn.datasets import make_low_rank_matrix
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
signal = make_low_rank_matrix(n_samples=300, n_features=20, effective_rank=4, tail_strength=0.0, random_state=0)
X_noisy = signal + rng.normal(scale=0.05, size=signal.shape)
X_std = StandardScaler().fit_transform(X_noisy)

eigs = PCA().fit(X_std).explained_variance_
print("Top 8 eigenvalues:", np.round(eigs[:8], 2))
```

In this setup, the first 4 eigenvalues stand well above the flat noise shelf (`λ ≈ 0.5–1.0`), demonstrating why the Scree Plot cleanly separates signal rank from measurement noise.

---

## 🌍 Real-World Use Cases
1. **Psychometrics & Survey Factor Analysis**: Determining the number of latent personality traits (e.g., Big Five) in a questionnaire.
2. **Spectroscopy & Chemometrics**: Finding how many pure chemical compounds mix together to form observed spectral data.
3. **Signal Processing & Audio Denoising**: Separating dominant harmonic modes from white background noise.
4. **High-Dimensional Tabular EDA**: Quickly checking whether a dataset has a sharp low-rank structure before investing in factor models or autoencoders.

---

## 🎤 Interview Q&A

**Q1. What is the difference between a Scree Plot and a Cumulative Explained Variance Plot?**
A Scree Plot shows *individual* eigenvalues/variance in descending order to spot a sudden drop ("elbow"). A Cumulative Explained Variance Plot tracks the *running sum* to hit a target retention percentage (e.g., 95%).

**Q2. When does the Kaiser criterion ($\lambda > 1$) fail?**
It only applies to **standardized** (correlation-matrix) PCA. It also tends to *over-retain* components when $d$ is large (>30) or when features contain random sampling fluctuations slightly above 1.0.

**Q3. How does Parallel Analysis improve on visual elbow spotting?**
Parallel Analysis generates synthetic uncorrelated data of identical shape $(n \times d)$, computes its eigenvalues across many trials, and retains only real components exceeding the 95th percentile of random noise.

---

## ⚡ Quick Revision
- Look for the **cliff vs. rubble (scree)** transition.
- **Kaiser rule ($\lambda > 1$)**: valid ONLY for standardized data.
- **Parallel Analysis**: gold-standard objective replacement for subjective elbow guessing.
- Never include the elbow point itself *blindly*—always verify both the elbow and `k ± 1` on downstream validation metrics.

---

## 🔗 Cross-References & Official Docs
- **Related Graphs**: [PCA Explained Variance](../01_PCA_Explained_Variance/README.md) · [PCA 2D Visualization](../03_PCA_2D_Visualization/README.md)
- **Category Overview**: [06_Dimensionality_Reduction](../README.md)
- **Official Documentation**: [sklearn.decomposition.PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [Wikipedia: Scree Plot](https://en.wikipedia.org/wiki/Scree_plot)
