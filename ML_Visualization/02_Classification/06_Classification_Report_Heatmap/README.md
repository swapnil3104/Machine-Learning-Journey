# 🌡️ Classification Report Heatmap

The **Classification Report Heatmap** transforms Scikit-learn's plain-text `classification_report` into a color-coded matrix displaying **Precision**, **Recall**, and **F1-Score** (plus optional **Support**) for every class alongside `macro avg` and `weighted avg`. It lets you spot weak minority classes in *milliseconds*—especially in multi-class pipelines.

![Classification Report Heatmap](../../assets/18_classification_report_heatmap.png)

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

Reading a long printed table of decimals across 8–20 classes makes subtle weaknesses easy to miss. Encoding values with color intensity instantly highlights:

- **Hot / bright cells:** Strong per-class metrics (e.g., `0.90–1.00`).
- **Cool / dark / red cells:** Failing classes needing attention (e.g., low Recall on a rare class).
- **Gaps between `macro avg` and `weighted avg`:** Evidence of imbalanced class performance.

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Generate classification_report(output_dict=True)"] --> B["Convert to DataFrame & drop accuracy row"]
    B --> C["Plot annotated Seaborn heatmap (vmin=0, vmax=1)"]
    C --> D{"Any dark/weak class row?"}
    D -->|"Low Recall, High Precision"| E["Model misses class -> add data / class weights"]
    D -->|"High Recall, Low Precision"| F["Over-predicts class -> inspect Confusion Matrix"]
    D -->|"Both low"| G["Feature overlap or noisy labels"]
    D -->|"All rows uniform & high"| H["Strong multi-class balance"]
```

---

## 📐 Mathematical Definitions & Formulas

For each class $k \in \{1, \dots, K\}$ treated One-vs-Rest with support $n_k$ ($N = \sum_k n_k$):

$$
P_k = \frac{TP_k}{TP_k + FP_k}, \qquad R_k = \frac{TP_k}{TP_k + FN_k}, \qquad F_{1,k} = \frac{2 P_k R_k}{P_k + R_k}
$$

**Macro Average** (treats every class equally):

$$
M_{\text{macro}} = \frac{1}{K} \sum_{k=1}^{K} M_k
$$

**Weighted Average** (weights by class support $n_k$):

$$
M_{\text{weighted}} = \sum_{k=1}^{K} \frac{n_k}{N} M_k
$$

---

## 💻 Complete Executable Python Example

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Load & split multi-class dataset
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, stratify=data.target, random_state=42
)

# 2. Fit model & predict
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Convert classification report dict to DataFrame
report = classification_report(
    y_test, y_pred, target_names=data.target_names, output_dict=True, zero_division=0
)
df = pd.DataFrame(report).T
# Keep precision/recall/f1 columns for classes and summary averages
df_metrics = df.drop(index=["accuracy"], errors="ignore")[["precision", "recall", "f1-score"]]

# 4. Plot heatmap with fixed [0, 1] scale
plt.figure(figsize=(7, 5))
sns.heatmap(
    df_metrics, annot=True, fmt=".3f", cmap="YlGnBu",
    vmin=0, vmax=1, linewidths=0.5, cbar_kws={"label": "Score"}
)
plt.title("Classification Report Heatmap (Wine Dataset)")
plt.ylabel("Class / Aggregate")
plt.xlabel("Metric")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

In a customer support ticket router with 4 classes (`billing`, `technical`, `refund`, `security`):

```python
y_true = ["billing", "billing", "technical", "technical", "refund", "refund", "security", "security", "billing", "technical"]
y_pred = ["billing", "billing", "technical", "billing", "refund", "technical", "technical", "security", "billing", "technical"]

report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
df_preview = pd.DataFrame(report).T.drop(index=["accuracy"], errors="ignore")[["precision", "recall", "f1-score", "support"]]
print(df_preview.round(2))
```

Even in a tiny example, the heatmap quickly reveals that `security` and `refund` have only `0.50` Recall—far weaker than `billing`!

---

## 🌍 Real-World Use Cases

- **Multi-Class Text & Intent Classification:** Auditing 10–30 chatbot intents in a single glance.
- **Medical Triage / Pathology Grading:** Checking sensitivity (Recall) across mild, moderate, and severe disease stages.
- **Image Classification QA:** Spotting underrepresented object categories before production launch.
- **Slide Decks & Experiment Reports:** Replacing cluttered monospaced terminal tables with publication-ready visuals.

---

## 🎤 Interview Q&A

**Q1: Why should you drop the `support` column from the heatmap's color matrix?**
> Because `support` is a raw integer count (e.g., `500`), whereas Precision, Recall, and F1 are bounded in `[0, 1]`. Including `support` in the same color scale compresses all `[0, 1]` scores into one indistinguishable color! Keep `support` as a row label suffix (e.g., `class_0 (n=50)`) or separate subplot.

**Q2: What does a large drop from `weighted avg` to `macro avg` tell you?**
> Your model performs well on large majority classes but poorly on small minority classes.

**Q3: Why set `vmin=0, vmax=1` when plotting the heatmap?**
> Fixing the color range prevents minor differences (e.g., `0.89` vs `0.94`) from looking dramatically polarized and keeps visuals comparable across model versions.

---

## ⚡ Quick Revision

- Build from `classification_report(..., output_dict=True)`.
- Drop `accuracy` (scalar broadcast) and **separate `support`** from the `[0, 1]` color scale.
- Always lock **`vmin=0, vmax=1`** for honest visual comparisons.
- Compare **`macro avg`** vs. **`weighted avg`** to detect minority-class collapse.
- Follow up weak rows with a [Confusion Matrix](../01_Confusion_Matrix/README.md) to see *which class* absorbed the errors.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Confusion Matrix](../01_Confusion_Matrix/README.md) • [F1 Score Comparison](../05_F1_Score_Comparison/README.md) • [Correlation Heatmap](../../01_Data_Exploration/07_Correlation_Heatmap/README.md)
- **Official Documentation:**
  - [Scikit-learn `classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
  - [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
