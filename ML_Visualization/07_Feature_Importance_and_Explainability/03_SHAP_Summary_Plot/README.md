# 🐝 SHAP Summary Plot (Beeswarm & Bar)

> **Unify global feature importance with local impact direction using Shapley values from cooperative game theory.**

![SHAP Summary Plot](../../assets/48_shap_summary_plot.png)

> **Note:** The bundled PNG above is an **illustrative concept visualization** showing the canonical structure of a SHAP beeswarm summary plot. To generate exact SHAP plots from your own trained models, install `shap` (`pip install shap`) and run the official code below.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [Installation](#-installation)
- [Official SHAP Python & Scikit-learn Code](#-official-shap-python--scikit-learn-code)
- [Practical ML Example: Global Bar vs. Beeswarm](#-practical-ml-example-global-bar-vs-beeswarm)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

A **SHAP (SHapley Additive exPlanations) Summary Plot** (specifically the **beeswarm** variant) is one of the most information-dense charts in Explainable AI. Every dot represents a single sample's **Shapley value** ($\phi_{i,j}$) for feature $j$, plotting:

- **Feature ranking** (vertical axis, sorted by mean $|\phi_j|$).
- **Direction & magnitude of impact** (horizontal axis: left lowers prediction, right raises prediction).
- **Raw feature value** (color: typically blue = low, red/pink = high).
- **Distribution & density** (vertical jitter shows where observations cluster).

| Property | Detail |
|---|---|
| **Scope** | Global summary built from exact Local attributions |
| **Model Type** | Model-agnostic (`KernelExplainer`) & exact fast (`TreeExplainer`) |
| **Shows Direction?** | Yes (signed $\phi_{i,j}$) |
| **Theoretical Guarantee** | Efficiency, Symmetry, Dummy, Additivity |
| **Primary Output** | Beeswarm plot & Mean $|\text{SHAP}|$ bar plot |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Trained Model f(x)"] --> B["Choose Explainer (Tree / Linear / Kernel)"]
    B --> C["Compute Shapley Value φ_{i,j} for Each Row i & Feature j"]
    C --> D["Rank Features by Mean(|φ_j|)"]
    D --> E["Plot Each Sample Dot at x = φ_{i,j}"]
    E --> F["Color Dot by Normalized Feature Value x_{i,j}"]

    style A fill:#1e293b,color:#fff
    style C fill:#fef3c7,color:#78350f
    style E fill:#dbeafe,color:#1e3a8a
    style F fill:#fee2e2,color:#7f1d1d
```

---

## 🧮 Mathematical Formulation

The **Shapley value** for feature $j$ on instance $x$ averages its marginal contribution across all possible subsets (coalitions) $S$ of the remaining features $F \setminus \{j\}$:

$$\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|! \, (|F| - |S| - 1)!}{|F|!} \left[ f_x(S \cup \{j\}) - f_x(S) \right]$$

SHAP guarantees **local accuracy (efficiency)**: the sum of all feature attributions plus the expected baseline prediction $\phi_0 = \mathbb{E}[f(X)]$ equals the model's exact prediction:

$$f(x) = \phi_0 + \sum_{j=1}^{|F|} \phi_j(f, x)$$

For the global feature ranking displayed on the vertical axis:

$$I_j^{\text{SHAP}} = \frac{1}{n} \sum_{i=1}^{n} \left| \phi_{i,j} \right|$$

---

## 📦 Installation

`shap` is an optional dependency and may not be pre-installed in all environments:

```bash
pip install shap
```

For tree ensembles (`RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`), `shap.TreeExplainer` runs in polynomial time via the **TreeSHAP** algorithm.

---

## 💻 Official SHAP Python & Scikit-learn Code

```python
import matplotlib.pyplot as plt
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# 1. Load data and train a model
housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 2. Sample test rows for fast plotting
X_sample = X_test.sample(n=500, random_state=42)

# 3. Compute exact TreeSHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# 4. Beeswarm Summary Plot (magnitude + direction + distribution)
shap.plots.beeswarm(shap_values, max_display=10, show=False)
plt.title("SHAP Summary Plot (Beeswarm) — California Housing", fontweight="bold", pad=12)
plt.tight_layout()
plt.show()

# 5. Global Bar Plot (mean absolute SHAP value)
shap.plots.bar(shap_values, max_display=10, show=False)
plt.title("Global Feature Importance (Mean |SHAP|)", fontweight="bold", pad=12)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Global Bar vs. Beeswarm

If you run a binary classifier (e.g., `load_breast_cancer`), modern `shap.Explanation` objects for multiclass/binary outputs may have shape `(n_samples, n_features, n_classes)`. Slice the positive class before plotting:

```python
import shap
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=42
)

clf = HistGradientBoostingClassifier(random_state=42).fit(X_train, y_train)
explainer = shap.TreeExplainer(clf)
sv = explainer(X_test)

# For 3D output (samples, features, classes), select positive class index 1
sv_pos = sv[:, :, 1] if sv.values.ndim == 3 else sv
shap.plots.beeswarm(sv_pos, max_display=10)
```

---

## 🌍 Real-World Use Cases

- **Credit Risk & Lending:** Explaining which applicant attributes raise or lower default probability across a portfolio.
- **Healthcare Diagnostics:** Surfacing biomarkers where high *or* extreme-low values increase patient risk.
- **Churn Modeling:** Distinguishing protective factors (long tenure, low support tickets) from churn drivers.
- **Model Auditing & Fairness:** Spotting sensitive proxy features pushing predictions systematically in one direction.

---

## ⚠️ Key Pitfalls & Best Practices

- **Color scale is per-feature:** Red always means high *relative to that feature's own distribution*, not across features.
- **Watch for heavy outliers:** A single extreme outlier in $X_j$ can compress the color gradient so normal values look uniformly purple/blue.
- **Correlated features:** With `feature_perturbation="interventional"`, SHAP evaluates off-manifold combinations; with `"tree_path_dependent"` (default), correlated features split credit based on tree paths.
- **Binary classification units:** For boosting models, TreeSHAP outputs are often in **log-odds** space, not probability space—always check the x-axis units!

---

## 🎤 Interview Q&A

**Q1: What 4 properties uniquely define Shapley values?**
> **Efficiency** (attributions sum to $f(x) - \mathbb{E}[f(X)]$), **Symmetry** (identical contributors get identical values), **Dummy** (non-contributors get $0$), and **Additivity** (values add across summed models).

**Q2: What is the difference between a SHAP bar plot and a SHAP beeswarm plot?**
> The bar plot shows only the **mean absolute magnitude** ($\text{mean}|\phi_j|$) per feature. The beeswarm plot preserves **every sample's signed value**, revealing direction (+ / -), skewness, nonlinearity, and outlier tails.

**Q3: Why is `TreeExplainer` so much faster than `KernelExplainer`?**
> Exact Shapley computation is exponential ($O(2^{|F|})$). `TreeExplainer` exploits tree structure via dynamic programming to compute exact values in polynomial time, whereas `KernelExplainer` uses weighted linear regression over sampled coalitions.

---

## ⚡ Quick Revision

- **Core Property:** $f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j$ (Local Accuracy / Efficiency).
- **Beeswarm Reading:** Y = ranked importance; X = signed impact; Color = raw feature value; Thickness = sample density.
- **Strength:** Unifies global ranking + direction + distribution with axiomatic fairness.
- **Install:** `pip install shap`.

---

## 🔗 Related Visualizations

- [04. SHAP Dependence Plot](../04_SHAP_Dependence_Plot/README.md) — Zoom into one feature's exact curve & interaction.
- [02. Permutation Importance](../02_Permutation_Importance/README.md) — Complements SHAP with direct validation-loss drops.
- [07. LIME Explanation Visualization](../07_LIME_Explanation_Visualization/README.md) — Alternative local surrogate approach.

---

## 📚 Official Documentation

- [SHAP Documentation — Beeswarm Plot](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/beeswarm.html)
- [Lundberg & Lee (2017): A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [Lundberg et al. (2020): From Local Explanations to Global Understanding (TreeSHAP)](https://www.nature.com/articles/s42256-019-0138-9)
