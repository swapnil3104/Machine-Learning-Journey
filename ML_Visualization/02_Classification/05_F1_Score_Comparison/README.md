# 🏆 F1 Score Comparison

The **F1 Score Comparison** chart displays the F1-score—the **harmonic mean of Precision and Recall**—side-by-side across multiple candidate classifiers, feature sets, or class-balancing strategies. It provides a crisp, executive-ready benchmark for selecting models on imbalanced or multi-class problems.

![F1 Score Comparison](../../assets/17_f1_score_comparison.png)

---

## 📑 Table of Contents

- [🎯 Overview & Purpose](#-overview--purpose)
- [🧭 Diagnostic Flowchart](#-diagnostic-flowchart)
- [📐 Mathematical Definitions & Formulas](#-mathematical-definitions--formulas)
- [💻 Complete Executable Python Example](#-complete-executable-python-example)
- [🧪 Practical ML Example with Sample Data](#-practical-ml-example-with-sample-data)
- [🌍 Real-World Use Cases](#-real-world-use-cases)
- [🎤 Interview Q&A](#-interview-qa)
- [⚡ Quick Revision](#-quick-revision)
- [🔗 Cross-References & Official Docs](#-cross-references--official-docs)

---

## 🎯 Overview & Purpose

Unlike the arithmetic mean, the **harmonic mean** heavily penalizes extreme imbalance between Precision and Recall. A model with `Precision = 1.0` and `Recall = 0.02` has an arithmetic average of `0.51`, but its **F1-score is only `0.039`**.

| Averaging Mode | Formula Intuition | Best Used When |
| :--- | :--- | :--- |
| **`binary`** | Positive class only | Binary imbalanced classification |
| **`macro`** | Unweighted mean across classes | Every class is equally important (even rare ones) |
| **`weighted`** | Weighted by true class support | Overall dataset-weighted F1 summary |
| **`micro`** | Global TP/FP/FN pooling | Multi-label tasks or overall micro accuracy |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Train N candidate classifiers"] --> B["Evaluate via Stratified K-Fold CV"]
    B --> C{"Problem type?"}
    C -->|"Binary imbalanced"| D["Compute binary F1 (+ std error bars)"]
    C -->|"Multi-class equal priority"| E["Compute Macro F1"]
    C -->|"Multi-class prevalence weighted"| F["Compute Weighted F1"]
    D --> G["Plot sorted bar chart with value labels"]
    E --> G
    F --> G
    G --> H["Inspect top 2 models with PR Curve & Confusion Matrix"]
```

---

## 📐 Mathematical Definitions & Formulas

Binary F1-score:

$$
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}
$$

Generalized $F_\beta$ score:

$$
F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}
$$

Multi-class **Macro F1** across $K$ classes:

$$
F_{1,\text{macro}} = \frac{1}{K} \sum_{k=1}^{K} F_{1,k}
$$

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

data = load_wine()
X, y = data.data, data.target

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, clf in models.items():
    scores = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")
    rows.append({"Model": name, "Mean F1": scores.mean(), "Std F1": scores.std()})

df = pd.DataFrame(rows).sort_values("Mean F1", ascending=True)

plt.figure(figsize=(8, 4.5))
bars = plt.barh(df["Model"], df["Mean F1"], xerr=df["Std F1"], capsize=4, color="#2E86AB", alpha=0.9)
plt.xlabel("Macro F1-Score (5-Fold Stratified CV)")
plt.title("F1 Score Comparison Across Classifiers")
plt.xlim(0.8, 1.02)
for bar, val in zip(bars, df["Mean F1"]):
    plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

```python
# Compare why harmonic mean beats arithmetic mean on lopsided classifiers
candidates = pd.DataFrame({
    "Model": ["Balanced Model", "High-Precision Only", "High-Recall Only"],
    "Precision": [0.80, 0.98, 0.20],
    "Recall": [0.75, 0.10, 0.99],
})
candidates["Arithmetic Mean"] = (candidates["Precision"] + candidates["Recall"]) / 2
candidates["F1 Score"] = 2 * candidates["Precision"] * candidates["Recall"] / (candidates["Precision"] + candidates["Recall"])
print(candidates.round(3).to_string(index=False))
```

---

## 🌍 Real-World Use Cases

- **Model Selection Leaderboards:** Comparing baseline Logistic Regression, Random Forest, XGBoost, and SVM on one chart.
- **NLP Named Entity Recognition (NER) & Text Classification:** Tracking macro vs. weighted F1 across imbalanced intent labels.
- **Experiment Tracking (Ablation Studies):** Measuring F1 gain after adding engineered features, resampling (SMOTE), or class weights.

---

## 🎤 Interview Q&A

**Q1: Why does F1 use the harmonic mean instead of the arithmetic mean?**
> Because the harmonic mean is pulled sharply toward the *smaller* value. A classifier cannot cheat F1 by achieving 100% Recall with 1% Precision (predicting everything positive).

**Q2: What is the difference between Macro F1 and Weighted F1 on imbalanced multi-class data?**
> Macro F1 treats every class equally—so failing on a rare class drops Macro F1 severely. Weighted F1 scales each class's F1 by its support count, hiding poor minority performance.

**Q3: What important detail does F1 completely ignore?**
> True Negatives (`TN`), ranking across thresholds, and probability calibration. Always compare F1 with a [Confusion Matrix](../01_Confusion_Matrix/README.md) or [PR Curve](../03_Precision_Recall_Curve/README.md).

---

## ⚡ Quick Revision

- $F_1 = \frac{2PR}{P+R} = \frac{2TP}{2TP + FP + FN}$.
- Penalizes lopsided Precision/Recall far more strictly than a simple average.
- Always sort bars and include **cross-validation error bars** (`± std`).
- Use **`macro`** when rare classes matter equally; use **`weighted`** for dataset-level volume.
- Ignores `TN` and depends on a fixed decision threshold.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Bar Chart](../../01_Data_Exploration/09_Bar_Chart/README.md) • [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md) • [Precision vs Recall](../04_Precision_vs_Recall/README.md) • [Cross-Validation Score Plot](../../04_Model_Training_and_Optimization/06_Cross_Validation_Score_Plot/README.md)
- **Official Documentation:**
  - [Scikit-learn `f1_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
  - [Scikit-learn `fbeta_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)
