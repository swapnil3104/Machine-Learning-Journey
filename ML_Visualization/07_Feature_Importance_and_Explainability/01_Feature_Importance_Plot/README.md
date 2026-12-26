# 📊 Feature Importance Plot (MDI / Gain)

> **Rank features by how heavily a tree-based or linear model relies on them to reduce impurity or explain variance during training.**

![Feature Importance Plot](../../assets/46_feature_importance_plot.png)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [Quick Comparison: Tree vs. Linear Importance](#-quick-comparison-tree-vs-linear-importance)
- [Executable Python & Scikit-learn Code](#-executable-python--scikit-learn-code)
- [Practical ML Example: Diagnosing High-Cardinality Bias](#-practical-ml-example-diagnosing-high-cardinality-bias)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

A **Feature Importance Plot** is typically rendered as a sorted **horizontal bar chart** where each bar represents a single input feature and its length represents a normalized importance score (usually summing to $1.0$ or $100\%$).

In Scikit-learn's tree ensembles (`RandomForestClassifier`, `GradientBoostingRegressor`, `ExtraTreesClassifier`), the default `.feature_importances_` attribute implements **Mean Decrease in Impurity (MDI)**, also known as **Gini importance** for classification or **variance reduction importance** for regression.

| Property | Detail |
|---|---|
| **Scope** | Global (entire training dataset) |
| **Model Type** | Model-specific (Trees, Ensembles, Linear models) |
| **Default Metric** | Gini / Entropy / Variance reduction (MDI) or Gain |
| **Scale** | Normalized to sum to $1.0$ (in `sklearn`) |
| **Primary Strength** | Instant computation ($O(1)$ after training) |
| **Primary Weakness** | Biased toward high-cardinality & continuous features |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Train Tree Ensemble"] --> B["Inspect Every Split Node t"]
    B --> C["Compute Weighted Impurity Drop ΔI(t)"]
    C --> D["Sum ΔI(t) for Each Feature j Across All Trees"]
    D --> E["Normalize Scores So Σ Imp(j) = 1"]
    E --> F["Sort Descending & Plot Horizontal Bar Chart"]

    style A fill:#1e293b,color:#fff
    style C fill:#dbeafe,color:#1e3a8a
    style E fill:#dcfce7,color:#14532d
    style F fill:#fef3c7,color:#78350f
```

---

## 🧮 Mathematical Formulation

For a single split node $t$ that splits on feature $j$, the **weighted impurity decrease** is:

$$\Delta I(t) = \frac{N_t}{N} \left( I(t) - \frac{N_{t_L}}{N_t} I(t_L) - \frac{N_{t_R}}{N_t} I(t_R) \right)$$

Where:
- $N$ is the total number of samples in the training set (or bootstrap sample).
- $N_t, N_{t_L}, N_{t_R}$ are the sample counts at parent node $t$, left child $t_L$, and right child $t_R$.
- $I(t)$ is the impurity function (Gini, Entropy, or MSE).

The **Mean Decrease in Impurity (MDI)** importance of feature $j$ across an ensemble of $M$ trees is:

$$\text{Imp}_{\text{MDI}}(j) = \frac{1}{M} \sum_{m=1}^{M} \sum_{t \in T_m : \, f(t) = j} \Delta I(t)$$

Finally, scores are normalized so they sum to $1$:

$$\widetilde{\text{Imp}}(j) = \frac{\text{Imp}_{\text{MDI}}(j)}{\sum_{k=1}^{p} \text{Imp}_{\text{MDI}}(k)}$$

---

## 🔍 Quick Comparison: Tree vs. Linear Importance

| Feature Aspect | Tree MDI (`feature_importances_`) | Gradient Boosting Gain | Linear Model (`coef_`) |
|---|---|---|---|
| **Requires Scaling?** | No | No | Yes (StandardScaler / RobustScaler) |
| **Shows Direction (+ / -)?** | No (always $\ge 0$) | No (always $\ge 0$) | Yes (signed weights) |
| **Captures Nonlinearity?** | Yes | Yes | No (linear only) |
| **Sensitivity to Correlated Features** | Splits credit arbitrarily | First chosen feature dominates | Unstable signs / inflated variance |
| **Reflects Test Generalization?** | No (training impurity) | No (training loss reduction) | No (unless validated) |

---

## 💻 Executable Python & Scikit-learn Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Compute MDI importance and per-tree standard deviation
importances = rf.feature_importances_
tree_stds = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)

imp_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importances,
    "std": tree_stds,
}).sort_values("importance", ascending=True)

# Plot horizontal bar chart with tree-level variability
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.barh(
    imp_df["feature"],
    imp_df["importance"],
    xerr=imp_df["std"],
    color=sns.color_palette("viridis", len(imp_df)),
    edgecolor="#1e293b",
    capsize=3,
    alpha=0.9,
)

for bar, val in zip(bars, imp_df["importance"]):
    ax.text(
        val + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#1e293b",
    )

ax.set_title("Random Forest Feature Importance (MDI) — California Housing", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Mean Decrease in Impurity (Normalized)")
ax.set_ylabel("Feature")
ax.set_xlim(0, imp_df["importance"].max() * 1.25)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Diagnosing High-Cardinality Bias

Adding pure random noise columns demonstrates why MDI can mislead practitioners:

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X = data.data.iloc[:, :6].copy()
y = data.target

rng = np.random.default_rng(42)
X["noise_binary"] = rng.integers(0, 2, size=len(X))          # Low cardinality noise
X["noise_continuous"] = rng.standard_normal(size=len(X))     # High cardinality noise

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

results = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("MDI Feature Importances (notice noise_continuous ranks artificially high!):")
print(results.round(4))
```

> **Key Takeaway:** `noise_continuous` often receives a noticeably higher MDI score than `noise_binary`—and sometimes higher than weak real features—simply because continuous features offer hundreds of candidate split thresholds to memorize training noise.

---

## 🌍 Real-World Use Cases

- **Rapid Feature Triage:** Quickly pruning the bottom 50% of zero-importance columns from wide tabular datasets (e.g., 500+ engineered features).
- **Sanity-Checking Pipelines:** Confirming no target leakage column unexpectedly captures 95%+ of total impurity drop.
- **Executive Communication:** High-level bar chart for non-technical stakeholders summarizing *which* inputs matter most (paired with direction charts like SHAP).
- **Embedded Tree Diagnostics:** Monitoring feature drift across model retraining cycles by comparing importance ranks over time.

---

## ⚠️ Key Pitfalls & Best Practices

- **Never rely solely on MDI for feature selection** when features differ in cardinality or scale. Cross-check with [Permutation Importance](../02_Permutation_Importance/README.md).
- **Remember MDI is unsigned:** A high bar tells you the feature is influential, *not* whether higher values increase or decrease the prediction.
- **Watch for correlated features:** When two features carry identical information, a Random Forest shares credit between them (~50/50), making both look half as important as they truly are.
- **Always add error bars** (std across trees) or compare against a synthetic random noise benchmark.

---

## 🎤 Interview Q&A

**Q1: Why is Gini / MDI importance biased toward high-cardinality features?**
> Because a feature with many unique values (like continuous variables, IDs, or ZIP codes) has far more candidate split points. Even if it is pure random noise, trees can pick splits that happen to reduce training impurity by chance.

**Q2: Does `feature_importances_` in Scikit-learn tell you whether a model generalizes well with that feature?**
> No. MDI is computed on **in-sample training data** splits. A feature can have high MDI while hurting or contributing nothing to validation performance.

**Q3: What happens to MDI scores when you add an exact duplicate of the most important feature?**
> In a Random Forest, both copies are selected roughly equally at random splits, so their individual MDI scores drop by roughly **50%** even though their combined importance stays the same.

---

## ⚡ Quick Revision

- **Formula:** $\text{Imp}_{\text{MDI}}(j) = \frac{1}{M}\sum_{m=1}^{M}\sum_{t: f(t)=j} \frac{N_t}{N}\left(I(t) - \frac{N_{t_L}}{N_t}I(t_L) - \frac{N_{t_R}}{N_t}I(t_R)\right)$
- **Normalized:** $\sum_{j=1}^{p} \widetilde{\text{Imp}}(j) = 1$
- **Pros:** Instant, intuitive, handles nonlinear splits automatically.
- **Cons:** Training-set bias, high-cardinality bias, unsigned, unstable under collinearity.
- **Next Step:** Always validate top MDI features using **Permutation Importance** or **SHAP**.

---

## 🔗 Related Visualizations

- [02. Permutation Importance](../02_Permutation_Importance/README.md) — Unbiased validation-set alternative.
- [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md) — Adds direction (+ / -) and local sample distribution.
- [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md) — Visualizes the functional shape of top features.

---

## 📚 Official Documentation

- [Scikit-learn: Feature Importances with a Forest of Trees](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html)
- [XGBoost Feature Importance Types (`weight`, `gain`, `cover`)](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBModel.feature_importances_)
- [LightGBM `feature_importance()` Documentation](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html#lightgbm.Booster.feature_importance)
