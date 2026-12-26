# 🔀 Permutation Importance

> **Measure true out-of-sample feature utility by randomly shuffling each column and observing how much the model's validation score drops.**

![Permutation Importance](../../assets/47_permutation_importance.png)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [MDI vs. Permutation Importance](#-mdi-vs-permutation-importance)
- [Executable Python & Scikit-learn Code](#-executable-python--scikit-learn-code)
- [Practical ML Example: Side-by-Side Comparison with Noise](#-practical-ml-example-side-by-side-comparison-with-noise)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

**Permutation Importance** (introduced by Breiman, 2001, and generalized by Fisher, Rudin, & Dominici, 2019 as *Model Reliance*) is a **model-agnostic**, **validation-aware** technique for quantifying feature importance.

Instead of inspecting internal tree splits, it breaks the statistical relationship between feature $j$ and the target $y$ by randomly permuting the values of column $j$ across rows in a held-out dataset. A large drop in score indicates the model relies heavily on that feature; a drop near zero (or negative) indicates the feature adds no generalization value.

| Property | Detail |
|---|---|
| **Scope** | Global (evaluated on validation/test set) |
| **Model Type** | Model-agnostic (works on any estimator) |
| **Metric** | Any scoring function ($R^2$, RMSE, ROC-AUC, Log-Loss, F1) |
| **High-Cardinality Bias** | Low / eliminated on held-out data |
| **Retraining Required?** | No (uses the already-fitted model) |

---

## ⚙️ How It Works

```mermaid
flowchart TD
    A["Fitted Model f + Held-Out Set (X_val, y_val)"] --> B["Compute Baseline Score s"]
    B --> C["For Each Feature j = 1 ... p"]
    C --> D["For Repeat r = 1 ... K"]
    D --> E["Randomly Shuffle Column j → X_val^(j,r)"]
    E --> F["Evaluate Permuted Score s_{j,r}"]
    F --> G["Drop: d_{j,r} = s - s_{j,r}"]
    G --> H["Aggregate Mean & Std of d_{j,r}"]
    H --> I["Plot Sorted Boxplot / Barplot with Zero Line"]

    style A fill:#1e293b,color:#fff
    style B fill:#dbeafe,color:#1e3a8a
    style E fill:#fef3c7,color:#78350f
    style I fill:#dcfce7,color:#14532d
```

---

## 🧮 Mathematical Formulation

Given a fitted model $f$, held-out dataset $D = \{(x_i, y_i)\}_{i=1}^{n}$, and scoring metric $S$ (where higher is better, e.g., $R^2$, accuracy, or negative MSE):

$$s = S(y, f(X))$$

For each feature $j \in \{1, \dots, p\}$ and repeat $r \in \{1, \dots, K\}$, let $\tilde{X}^{(j,r)}$ be a copy of $X$ where column $j$ has been randomly permuted. The permutation importance is:

$$I_j = s - \frac{1}{K} \sum_{r=1}^{K} S\!\left(y, f\!\left(\tilde{X}^{(j,r)}\right)\right)$$

And its sample standard deviation across repeats is:

$$\sigma_j = \sqrt{\frac{1}{K - 1} \sum_{r=1}^{K} \left( \left(s - S\!\left(y, f\!\left(\tilde{X}^{(j,r)}\right)\right)\right) - I_j \right)^2}$$

> **Note:** A **negative** $I_j$ does *not* mean the feature is anti-correlated—it means shuffling that noisy feature accidentally improved the score on the finite evaluation sample.

---

## ⚖️ MDI vs. Permutation Importance

| Criterion | MDI (01) | Permutation Importance (02) |
|---|---|---|
| **Evaluated On** | Training set splits | Held-out validation / test set |
| **Model-Agnostic** | No (Trees only) | Yes (Any model: MLP, SVM, RF, XGBoost) |
| **High-Cardinality Noise** | Strongly biased upward | Correctly scores near $0$ |
| **Custom Metrics** | Fixed to training loss | Any metric (ROC-AUC, F1, business cost) |
| **Correlated Features** | Shares credit arbitrarily | Dilutes *both* features toward $0$ |

---

## 💻 Executable Python & Scikit-learn Code

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

perm = permutation_importance(
    rf,
    X_test,
    y_test,
    scoring="r2",
    n_repeats=15,
    random_state=42,
    n_jobs=-1,
)

order = perm.importances_mean.argsort()

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9, 5.5))

ax.boxplot(
    perm.importances[order].T,
    vert=False,
    tick_labels=X.columns[order],
    patch_artist=True,
    boxprops=dict(facecolor="#93c5fd", edgecolor="#1e3a8a"),
    medianprops=dict(color="#dc2626", linewidth=2),
)
ax.axvline(0, color="#334155", linestyle="--", linewidth=1.2, label="No Impact (0)")
ax.set_title("Permutation Importance (Validation R² Drop, 15 Repeats)", fontsize=13, fontweight="bold")
ax.set_xlabel("Decrease in R² Score")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Side-by-Side Comparison with Noise

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

cancer = load_breast_cancer(as_frame=True)
X = cancer.data.iloc[:, :6].copy()
y = cancer.target

rng = np.random.default_rng(42)
X["noise_continuous"] = rng.standard_normal(len(X))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
clf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)

perm = permutation_importance(clf, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1)

comp = pd.DataFrame({
    "MDI_train": clf.feature_importances_,
    "Perm_val_mean": perm.importances_mean,
    "Perm_val_std": perm.importances_std,
}, index=X.columns).sort_values("Perm_val_mean", ascending=False)

print(comp.round(4))
```

Notice how `noise_continuous` gets a noticeable MDI score on training data, yet sits right around **0.000** on validation permutation importance!

---

## 🌍 Real-World Use Cases

- **Principled Feature Selection:** Dropping features whose permutation boxplot overlaps $0$ without losing validation AUC/RMSE.
- **Model-Agnostic Audits:** Explaining SVMs, k-NNs, Neural Networks, or stacked ensembles using a single unified framework.
- **Domain Metric Alignment:** Evaluating importance directly against business metrics (e.g., `scoring="average_precision"` on imbalanced fraud datasets).
- **Overfitting Detection:** Comparing `perm(X_train)` vs. `perm(X_test)` — features with huge train importance but zero test importance are being memorized.

---

## ⚠️ Key Pitfalls & Best Practices

- **Always run on held-out data** (validation or test set) to avoid overfitting artifacts.
- **Watch for multicollinearity:** Shuffling one of two correlated features creates **unrealistic data points** and lets the other feature compensate—so *both* can appear artificially low. Use **hierarchical clustering** to group correlated features before permuting.
- **Use boxplots with `n_repeats >= 10`:** Point estimates alone hide uncertainty on small validation sets.
- **Remember:** Permutation importance measures importance **to the specific model**, not intrinsic real-world predictive power.

---

## 🎤 Interview Q&A

**Q1: Why can two strongly correlated features BOTH get low permutation importance?**
> When you shuffle feature A, the model still reads almost identical information from feature B, so the score barely drops. The same happens when shuffling B. Neither looks critical individually, even though dropping *both* hurts performance severely.

**Q2: What does a negative permutation importance value mean?**
> It means shuffling that feature slightly *improved* the metric on the validation set by chance. It does not indicate an inverse relationship—it usually signals an irrelevant or noisy feature.

**Q3: Does permutation importance require retraining the model for each feature?**
> No! Unlike *Leave-One-Feature-Out (LOFO)* importance, permutation importance keeps the trained model fixed and only shuffles columns during scoring, making it much faster.

---

## ⚡ Quick Revision

- **Formula:** $I_j = s - \frac{1}{K}\sum_{r=1}^{K} S(y, f(\tilde{X}^{(j,r)}))$
- **Key Advantage:** Model-agnostic, eliminates high-cardinality bias, reflects out-of-sample generalization.
- **Key Limitation:** Sensitive to **correlated features** (creates impossible combinations when permuting independently).
- **Best Practice:** Plot **boxplots across $\ge 10$ repeats** with a dashed vertical line at `0`.

---

## 🔗 Related Visualizations

- [01. Feature Importance Plot (MDI)](../01_Feature_Importance_Plot/README.md) — Fast training-set comparison baseline.
- [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md) — Shows *direction* and local distribution.
- [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md) — Explores the shape of effect for top permuted features.

---

## 📚 Official Documentation

- [Scikit-learn `permutation_importance` API](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html)
- [Scikit-learn User Guide: Permutation Importance vs. Random Forest MDI](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html)
- [Interpretable ML Book: Permutation Feature Importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html)
