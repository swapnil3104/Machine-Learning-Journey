# 🧊 ICE Plot (Individual Conditional Expectation)

> **Unpack the PDP average into one curve per observation to expose heterogeneous subgroups and hidden interactions.**

![ICE Plot](../../assets/51_ice_plot.png)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [Uncentered ICE vs. Centered ICE (c-ICE)](#-uncentered-ice-vs-centered-ice-c-ice)
- [Executable Python & Scikit-learn Code](#-executable-python--scikit-learn-code)
- [Practical ML Example: Detecting Opposing Subgroups](#-practical-ml-example-detecting-opposing-subgroups)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

An **Individual Conditional Expectation (ICE)** plot (Goldstein et al., 2015) plots one curve **for each individual observation** $i$, showing how that specific instance's predicted outcome changes as feature $j$ varies across its range—while holding that instance's other features fixed at $x_{i,C}$.

In fact, the **Partial Dependence Plot (PDP)** is simply the pointwise vertical **average** of all ICE curves! Overlaying both (`kind="both"`) reveals whether the average tells the whole story—or masks wildly diverging individual behaviors.

| Property | Detail |
|---|---|
| **Scope** | Local curves + Global PDP average |
| **Model Type** | Model-agnostic (`sklearn.inspection`) |
| **Key Superpower** | Reveals **crossing curves** & **hidden subgroups** |
| **Variant** | **Centered ICE (c-ICE)** pins all curves at $x^* = 0$ |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Fitted Model f + Sample Rows {x_1 ... x_n}"] --> B["Vary Target Feature x_j Across Grid"]
    B --> C["Keep Each Row's Other Features x_{i,C} Fixed"]
    C --> D["Plot One Curve f̂_S^(i)(x_j) per Instance i"]
    D --> E["Overlay Pointwise Mean Curve (PDP)"]
    E --> F["Optionally Subtract Baseline f̂_S^(i)(x*) → c-ICE"]

    style A fill:#1e293b,color:#fff
    style D fill:#e0e7ff,color:#312e81
    style E fill:#fef3c7,color:#78350f
    style F fill:#dcfce7,color:#14532d
```

---

## 🧮 Mathematical Formulation

### Standard (Uncentered) ICE Curve

For observation $i \in \{1, \dots, n\}$ and feature subset $S$:

$$\hat{f}_S^{(i)}(x_S) = \hat{f}\!\left(x_S, \, x_{i,C}\right)$$

The PDP is the exact arithmetic average of all $n$ ICE curves:

$$\hat{f}_S^{\text{PDP}}(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}_S^{(i)}(x_S)$$

### Centered ICE (c-ICE)

Because individual curves start at different baseline heights (due to $x_{i,C}$), **centering** every curve at an anchor point $x^*$ (typically the minimum or leftmost grid value) isolates **slope differences**:

$$\hat{f}_{\text{c-ICE}}^{(i)}(x_S) = \hat{f}\!\left(x_S, \, x_{i,C}\right) - \hat{f}\!\left(x^*, \, x_{i,C}\right)$$

At $x_S = x^*$, every c-ICE curve equals exactly **$0$**.

---

## 🔀 Uncentered ICE vs. Centered ICE (c-ICE)

| Criterion | Uncentered ICE | Centered ICE (`centered=True`) |
|---|---|---|
| **Y-axis Units** | Actual predicted value / probability | Change relative to anchor $x^*$ |
| **Visual Clarity** | Shows absolute level differences | Removes vertical offset clutter |
| **Best For** | Seeing baseline risk spread + curve shapes | Detecting **diverging slopes / interactions** |

---

## 💻 Executable Python & Scikit-learn Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = HistGradientBoostingRegressor(max_iter=200, random_state=42)
model.fit(X_train, y_train)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: Uncentered ICE + PDP average
PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=["MedInc"],
    kind="both",
    subsample=120,
    random_state=42,
    ax=axes[0],
    ice_lines_kw={"color": "#6366f1", "alpha": 0.25, "linewidth": 0.9},
    pd_line_kw={"color": "#dc2626", "linewidth": 2.8, "label": "PDP Average"},
)
axes[0].set_title("Uncentered ICE + PDP (MedInc)", fontweight="bold")

# Right: Centered ICE (c-ICE) pinning left edge at 0
PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=["MedInc"],
    kind="both",
    centered=True,
    subsample=120,
    random_state=42,
    ax=axes[1],
    ice_lines_kw={"color": "#0d9488", "alpha": 0.25, "linewidth": 0.9},
    pd_line_kw={"color": "#dc2626", "linewidth": 2.8, "label": "Centered PDP"},
)
axes[1].set_title("Centered ICE (c-ICE) + PDP (MedInc)", fontweight="bold")

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Detecting Opposing Subgroups

Synthetic example showing why a flat PDP can hide a massive interaction—and how ICE exposes it immediately:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay

rng = np.random.default_rng(42)
n = 600
x1 = rng.uniform(-2, 2, size=n)
x2 = rng.choice([-1, 1], size=n)          # Binary subgroup indicator
y = 3.0 * x1 * x2 + rng.normal(0, 0.2, n) # Exact opposite slopes!

X_syn = pd.DataFrame({"x1": x1, "x2": x2})
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_syn, y)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
PartialDependenceDisplay.from_estimator(
    rf,
    X_syn,
    features=["x1"],
    kind="both",
    subsample=80,
    random_state=42,
    ax=ax,
    ice_lines_kw={"color": "#3b82f6", "alpha": 0.35},
    pd_line_kw={"color": "#dc2626", "linewidth": 3, "label": "PDP (looks flat!)"},
)
ax.set_title("ICE Reveals Two Opposing Subgroups Hidden by Flat PDP", fontweight="bold")
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **Clinical Treatment Heterogeneity:** Checking whether a treatment helps one patient cohort while harming another.
- **Fairness & Subgroup Audits:** Checking whether credit score changes affect different demographic or regional cohorts uniformly.
- **Interaction Validation:** Confirming whether a PDP curve truly reflects a universal rule before deploying it as a business policy.
- **Model Debugging:** Identifying individual outliers whose predicted response jumps erratically across a feature range.

---

## ⚠️ Key Pitfalls & Best Practices

- **Subsample aggressively (`subsample=50`–`150`)** with low opacity (`alpha=0.2`–`0.35`): plotting 5,000 opaque lines creates an unreadable solid blob.
- **Always check `centered=True`:** Vertical baseline offsets can trick the eye into missing diverging slopes.
- **Same independence caveat as PDP:** Varying $x_j$ independently of correlated $x_{i,C}$ can still trace curves through unrealistic feature combinations.

---

## 🎤 Interview Q&A

**Q1: What is the exact mathematical relationship between an ICE plot and a PDP?**
> The PDP curve at any value $x_S$ is simply the **pointwise arithmetic mean** of all individual ICE curves evaluated at $x_S$.

**Q2: Why do we use Centered ICE (c-ICE)?**
> In an uncentered ICE plot, curves start at very different vertical heights because of differing baseline attributes $x_{i,C}$, making it hard to see whether their *slopes* differ. Pinning all curves to `0` at anchor $x^*$ immediately exposes diverging fan-out (interaction effects).

---

## ⚡ Quick Revision

- **ICE Formula:** $\hat{f}_S^{(i)}(x_S) = \hat{f}(x_S, x_{i,C})$.
- **c-ICE Formula:** $\hat{f}_{\text{c-ICE}}^{(i)}(x_S) = \hat{f}(x_S, x_{i,C}) - \hat{f}(x^*, x_{i,C})$.
- **Parallel curves** → Additive, no interaction.
- **Crossing / fanning curves** → Strong interaction / subgroup heterogeneity!

---

## 🔗 Related Visualizations

- [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md) — The global average line inside every ICE plot.
- [04. SHAP Dependence Plot](../04_SHAP_Dependence_Plot/README.md) — Shows interaction partners explicitly by color.
- [07. LIME Explanation Visualization](../07_LIME_Explanation_Visualization/README.md) — Local explanation for one chosen row.

---

## 📚 Official Documentation

- [Scikit-learn `PartialDependenceDisplay` (`kind="both"`, `centered=True`)](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.PartialDependenceDisplay.html)
- [Interpretable ML Book: Individual Conditional Expectation (ICE)](https://christophm.github.io/interpretable-ml-book/ice.html)
