# 📊 Cross-Validation Score Plot

> Visualize fold-by-fold scores alongside mean and variance for one or more models to assess stability across data splits, catch outlier folds, and make statistically sound model comparisons.

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Quick Interpretation Table](#-quick-interpretation-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: Multi-Model Boxplot + Swarm Overlay](#-practical-ml-example-multi-model-boxplot--swarm-overlay)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Cross-Validation Score Plot](../../assets/32_cross_validation_score_plot.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Inspect Fold-by-Fold CV Scores"] --> B{"One outlier fold far below others?"}
    B -- "Yes" --> C["Investigate that fold's samples!<br/>Outliers, label noise, group/time shift"]
    B -- "No: All folds uniformly low" --> D["High Bias / Underfitting<br/>Stronger model or better features"]
    B -- "No: Wide spread across folds" --> E["High Variance / Instability<br/>Regularize, more data, or stratify"]
    B -- "No: Tight cluster at high score" --> F["Stable, Reliable Model<br/>Compare models with same CV splits"]
```

---

## 🎯 What It Shows

A single average CV score (like `0.86`) hides whether your model scored:
- `[0.85, 0.86, 0.87, 0.86, 0.86]` (**rock-solid**), or
- `[0.95, 0.94, 0.93, 0.92, 0.56]` (**dangerously brittle** on one slice of data).

A **Cross-Validation Score Plot** renders every individual fold score (as bars, dots, or boxplots/violin plots) together with the **mean** and **±1 std / 95% confidence band**, allowing instant visual comparison across folds and across candidate algorithms.

---

## 📐 Mathematical Formulation

Given $K$ cross-validation folds producing validation scores $S^{(1)}, S^{(2)}, \dots, S^{(K)}$:

$$\bar{S} = \frac{1}{K} \sum_{k=1}^{K} S^{(k)}$$

$$s = \sqrt{\frac{1}{K - 1} \sum_{k=1}^{K} \big(S^{(k)} - \bar{S}\big)^2}$$

An approximate standard error across folds is:

$$\text{SE} = \frac{s}{\sqrt{K}}$$

When comparing **two models $A$ and $B$ on the exact same $K$ folds**, compute paired fold differences $d^{(k)} = S_A^{(k)} - S_B^{(k)}$:

$$\bar{d} = \frac{1}{K} \sum_{k=1}^{K} d^{(k)}, \qquad s_d = \sqrt{\frac{1}{K-1}\sum_{k=1}^{K} (d^{(k)} - \bar{d})^2}$$

---

## 📊 Quick Interpretation Table

| Pattern | Visual Cue | Likely Cause | Action |
|---|---|---|---|
| **Stable High Performance** | Tight cluster of tall bars / narrow box | Good generalization & low variance | Candidate for production |
| **Uniformly Low Scores** | Tight cluster of low bars | High bias / weak features | Upgrade model or features |
| **Wide Spread / High Std** | Box stretches widely across folds | Small dataset, high variance, or unstratified splits | Regularize, add data, use StratifiedKFold |
| **Single Outlier Fold** | 4 folds ≈ 0.92, 1 fold ≈ 0.70 | Corrupt rows, rare class imbalance, or domain shift | Inspect indices of the failing fold |
| **Unusually Perfect Fold** | Fold ≈ 0.999–1.00 | Potential data leakage or duplicate records | Audit pipeline & deduplicate data |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sns.set_theme(style="whitegrid", context="notebook")

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
folds = np.arange(1, len(scores) + 1)
mean_s, std_s = scores.mean(), scores.std(ddof=1)

fig, ax = plt.subplots(figsize=(9.5, 5))
bars = ax.bar(folds, scores, color="steelblue", edgecolor="white", alpha=0.88, label="Fold Score")
ax.axhline(mean_s, color="crimson", linestyle="--", linewidth=2, label=f"Mean = {mean_s:.4f}")
ax.axhspan(mean_s - std_s, mean_s + std_s, color="crimson", alpha=0.12, label=f"±1 Std ({std_s:.4f})")

for bar, sc in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.002, f"{sc:.3f}",
            ha="center", va="bottom", fontsize=9)

ax.set_title("10-Fold Stratified Cross-Validation ROC-AUC Scores", fontsize=14, fontweight="bold")
ax.set_xlabel("Fold Index")
ax.set_ylabel("ROC-AUC Score")
ax.set_xticks(folds)
ax.set_ylim(max(0.5, scores.min() - 0.04), min(1.01, scores.max() + 0.02))
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Multi-Model Boxplot + Swarm Overlay

Comparing multiple model families side-by-side on the **exact same CV folds** reveals both ranking and stability:

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=42)

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "RBF SVM": make_pipeline(StandardScaler(), SVC(random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Grad Boosting": GradientBoostingClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

records = []
for name, est in models.items():
    sc = cross_val_score(est, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    for val in sc:
        records.append({"Model": name, "Accuracy": val})

df = pd.DataFrame(records)
order = df.groupby("Model")["Accuracy"].median().sort_values(ascending=False).index

plt.figure(figsize=(10, 5.2))
sns.boxplot(data=df, x="Model", y="Accuracy", order=order, palette="Set2", showfliers=False)
sns.stripplot(data=df, x="Model", y="Accuracy", order=order, color="black", alpha=0.45, size=5)
plt.title("Repeated 5×4 Stratified CV Accuracy Comparison (Wine Dataset)", fontsize=13, fontweight="bold")
plt.ylabel("Accuracy Across 20 Folds")
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Model Selection Reviews:** Justifies choosing Logistic Regression (`0.91 ± 0.01`) over an unregularized Tree (`0.89 ± 0.07`) when stability matters.
2. **Detecting Data Quality Bugs:** A single crashing fold pinpoints a corrupted batch, missing feature cluster, or shifted subgroup.
3. **Comparing CV Strategies:** Visually contrasts `KFold` vs. `StratifiedKFold` vs. `GroupKFold` vs. `TimeSeriesSplit`.
4. **Ensemble Candidate Selection:** Identifies diverse models with similar mean performance and low correlation across folds.

---

## 🎤 Interview Q&A

**Q1: Two models have mean CV scores of `0.85 ± 0.01` and `0.86 ± 0.07` over 5 folds. Which do you pick?**  
**A:** Usually the **`0.85 ± 0.01`** model! The 0.01 difference in mean is completely drowned out by the `±0.07` fold variance, meaning the second model is much riskier and less reliable on unseen production slices.

**Q2: Why should you NEVER use standard shuffled K-Fold for time-series or patient-grouped data?**  
**A:** It leaks **future observations** (time series) or **same-patient records** (grouped data) between train and validation folds, creating artificially high and tight CV score plots that collapse in production. Use `TimeSeriesSplit` or `GroupKFold`.

**Q3: What is the benefit of `RepeatedStratifiedKFold` over a single `StratifiedKFold`?**  
**A:** Repeating K-fold with different random shuffles produces $R \times K$ fold scores, dramatically shrinking variance caused by one arbitrary split and giving cleaner boxplots for model comparison.

---

## ⚡ Quick Revision

- **Never report mean CV alone** — always show **mean ± std** or the full fold distribution!
- **Always reuse identical folds** when comparing models side by side.
- **Stratify** classification splits; use **GroupKFold** for entities; **TimeSeriesSplit** for temporal data.
- **Scikit-learn API:** `cross_val_score`, `cross_validate`, `RepeatedStratifiedKFold`.

---

## 🔗 Cross-References

- **Previous:** [05 Hyperparameter Comparison](../05_Hyperparameter_Comparison/README.md)
- **Next:** [07 Gradient Descent Convergence](../07_Gradient_Descent_Convergence/README.md)
- **Related:** [03 Learning Curve](../03_Learning_Curve/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- [Scikit-learn: RepeatedStratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RepeatedStratifiedKFold.html)
- [Scikit-learn User Guide: Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)
