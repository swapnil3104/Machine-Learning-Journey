# 🎛️ Hyperparameter Comparison

> Visualize multi-parameter search results (heatmaps, ranked bar charts with error bars, and interaction grids) to select not just the highest score, but the **most robust region** of hyperparameter space.

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Plot Type Comparison Table](#-plot-type-comparison-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: Ranked Top-K Configurations with Std Bars](#-practical-ml-example-ranked-top-k-configurations-with-std-bars)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Hyperparameter Comparison](../../assets/31_hyperparameter_comparison.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Run GridSearchCV / RandomizedSearchCV"] --> B{"How many key hyperparameters?"}
    B -- "2 numeric/ordinal params" --> C["2D Heatmap<br/>Inspect interaction & plateaus"]
    B -- "3+ params or mixed types" --> D["Ranked Bar Chart + Error Bars<br/>or Parallel Coordinates"]
    C --> E{"Best cell isolated or in plateau?"}
    D --> E
    E -- "Isolated spike, high std" --> F["Likely lucky fold!<br/>Re-search around neighbors / more CV"]
    E -- "Broad high-scoring region" --> G["Pick simplest / fastest config<br/>inside the plateau"]
    G --> H["Evaluate once on holdout test set"]
```

---

## 🎯 What It Shows

A **Hyperparameter Comparison** visualization summarizes the results of `GridSearchCV`, `RandomizedSearchCV`, or Bayesian optimization (Optuna) across multiple configurations simultaneously:

- **2D Heatmap:** Shows how two interacting hyperparameters jointly affect mean CV score (e.g., SVM `C` vs. `gamma`, or Random Forest `max_depth` vs. `min_samples_leaf`).
- **Ranked Bar / Error-Bar Plot:** Compares the top-$K$ configurations along with their cross-validation standard deviation and training time.

---

## 📐 Mathematical Formulation

Given a hyperparameter search space $\Lambda = \Lambda_1 \times \Lambda_2 \times \dots \times \Lambda_d$ and $F$-fold cross-validation, each configuration $\boldsymbol{\lambda} \in \Lambda$ produces:

$$\bar{S}(\boldsymbol{\lambda}) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{val}}^{(f)}, \; \hat{h}_{\boldsymbol{\lambda}}^{(f)}\right)$$

$$s(\boldsymbol{\lambda}) = \sqrt{\frac{1}{F - 1} \sum_{f=1}^{F} \big(S^{(f)}(\boldsymbol{\lambda}) - \bar{S}(\boldsymbol{\lambda})\big)^2}$$

In standard tuning, we seek the maximizer:

$$\boldsymbol{\lambda}^* = \arg\max_{\boldsymbol{\lambda} \in \Lambda} \bar{S}(\boldsymbol{\lambda})$$

To guard against **high-variance winners** (configurations that spike purely by chance on one split), a robustness-adjusted ranking penalizes fold variance:

$$J(\boldsymbol{\lambda}) = \bar{S}(\boldsymbol{\lambda}) - \kappa \, s(\boldsymbol{\lambda}) \qquad (\text{e.g., } \kappa \in [0.5, 1.0])$$

---

## 📊 Plot Type Comparison Table

| Visualization | Best For | Key Strength | Limitation |
|---|---|---|---|
| **2D Heatmap** | 2 interacting params (`C` × `gamma`) | Immediately reveals diagonal interactions & plateaus | Limited to 2 dimensions per plot |
| **Ranked Bar + Error Bar** | Top-$K$ configs from any search | Shows both mean score and CV stability (`± std`) | Loses geometric neighbor context |
| **Scatter (Score vs. Fit Time)** | Accuracy vs. latency trade-offs | Spots Pareto-optimal fast models | Hard to inspect >2 params |
| **Parallel Coordinates** | 3–6+ params (Optuna/W&B sweeps) | Sees multi-param patterns simultaneously | Cluttered with >100 runs |

---

## 💻 Executable Python Example

This example tunes an RBF `SVC` over `C` and `gamma` using `GridSearchCV` and renders a **2D annotated heatmap** revealing the classic diagonal interaction ridge:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sns.set_theme(style="white", context="notebook")

X, y = load_digits(return_X_y=True)
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))

param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": [0.0001, 0.001, 0.01, 0.1]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X, y)

results = pd.DataFrame(grid.cv_results_)
pivot = results.pivot(
    index="param_svc__C",
    columns="param_svc__gamma",
    values="mean_test_score"
)

plt.figure(figsize=(8.5, 5.5))
sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "Mean CV Accuracy"})
plt.title("Hyperparameter Heatmap — RBF SVM (C vs. gamma)", fontsize=14, fontweight="bold")
plt.xlabel("gamma (RBF Kernel Width)")
plt.ylabel("C (Inverse Regularization Strength)")
plt.tight_layout()
plt.show()

print("Best Params:", grid.best_params_, "| Best CV Accuracy:", round(grid.best_score_, 4))
```

---

## 🧪 Practical ML Example: Ranked Top-K Configurations with Std Bars

When tuning 3+ hyperparameters (like `RandomForestClassifier`), a horizontal bar chart of the top configurations with `± std` error bars quickly surfaces reliable winners:

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

X, y = load_breast_cancer(return_X_y=True)
param_dist = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 8, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2"]
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42), param_dist,
    n_iter=16, cv=5, scoring="roc_auc", random_state=42, n_jobs=-1
)
search.fit(X, y)

df = pd.DataFrame(search.cv_results_).sort_values("mean_test_score", ascending=False).head(8)
labels = [
    f"n={p['n_estimators']}, d={p['max_depth']}, leaf={p['min_samples_leaf']}, f={p['max_features']}"
    for p in df["params"]
]

plt.figure(figsize=(10, 5))
plt.barh(labels[::-1], df["mean_test_score"][::-1], xerr=df["std_test_score"][::-1],
         color="steelblue", capsize=4, alpha=0.9)
plt.xlabel("Mean CV ROC-AUC (± 1 std)")
plt.title("Top 8 Random Forest Hyperparameter Configurations", fontsize=13, fontweight="bold")
plt.xlim(df["mean_test_score"].min() - 0.02, 1.005)
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Detecting SVM & Boosting Interactions:** In XGBoost/LightGBM, `learning_rate` and `n_estimators` strongly interact—a 2D heatmap shows the optimal diagonal trade-off immediately.
2. **Production Latency vs. Accuracy Trade-offs:** Comparing score alongside `mean_fit_time` / `mean_score_time` avoids deploying a 10× slower model for a 0.05% gain.
3. **Validating Search Space Boundaries:** Seeing the brightest heatmap cells clustered against one border tells you to expand the grid in that direction.
4. **Team Experiment Reviews:** Provides transparent justification for why a particular configuration was promoted to staging.

---

## 🎤 Interview Q&A

**Q1: Why is `RandomizedSearchCV` often preferred over `GridSearchCV` in high dimensions?**  
**A:** When only 1–2 of 5 hyperparameters strongly matter, a grid wastes most evaluations re-testing identical values of the important parameters. Random search explores far more unique values per parameter with the exact same compute budget.

**Q2: What does a "broad bright plateau" on a hyperparameter heatmap tell you compared to a single bright pixel?**  
**A:** A plateau means the model is **insensitive and robust** to slight hyperparameter changes—safer for production data drift. A single isolated bright pixel surrounded by poor scores suggests overfitting to CV noise.

**Q3: What is the danger of picking the best configuration from 500 hyperparameter trials and reporting its CV score as your expected test performance?**  
**A:** **Selection bias (winner's curse / overfitting to CV)!** Trying hundreds of configs guarantees one gets lucky on the validation folds. Always evaluate the final selected model on an untouched holdout test set or use **nested cross-validation**.

---

## ⚡ Quick Revision

- **2D Heatmap:** Best for spotting **pairwise interactions** & **broad plateaus**.
- **Ranked Bars + Error Bars:** Best for comparing **top-$K$ configs** from 3+ dimensional searches.
- **Golden rule:** Prefer a simpler/faster config inside a stable plateau over a fragile spike.
- **Always report:** Final metric on an **untouched holdout test set**.

---

## 🔗 Cross-References

- **Previous:** [04 Validation Curve](../04_Validation_Curve/README.md)
- **Next:** [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)
- **Related:** [03 Learning Curve](../03_Learning_Curve/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [Scikit-learn: RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- [Seaborn: heatmap()](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
