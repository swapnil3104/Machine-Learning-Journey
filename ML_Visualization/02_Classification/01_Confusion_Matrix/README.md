# 🧩 Confusion Matrix

A **Confusion Matrix** is an $N \times N$ tabular visualization comparing actual ground-truth class labels against a classifier's predicted labels. It is the single most fundamental diagnostic tool in classification because it exposes *exact counts* of correct predictions and every specific type of misclassification.

![Confusion Matrix](../../assets/13_confusion_matrix.png)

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

While **accuracy** collapses model performance into one number, a confusion matrix reveals *how* the model fails. In binary classification, it separates errors into **False Positives (Type I)** and **False Negatives (Type II)**. In multi-class classification, it highlights *which pairs of classes* the model confuses with one another.

| Predicted Negative (0) | Predicted Positive (1) | Actual Class |
| :---: | :---: | :--- |
| **TN** (True Negative) | **FP** (False Positive / Type I Error) | **Actual Negative (0)** |
| **FN** (False Negative / Type II Error) | **TP** (True Positive) | **Actual Positive (1)** |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Generate y_true & y_pred"] --> B["Build Confusion Matrix"]
    B --> C{"High diagonal counts?"}
    C -->|"Yes"| D["Check off-diagonal imbalance"]
    C -->|"No"| E["Model underfitting or label issue"]
    D -->|"High FP"| F["Raise threshold / improve specificity"]
    D -->|"High FN"| G["Lower threshold / boost recall / class weights"]
    D -->|"Two classes swapped"| H["Inspect feature overlap & label noise"]
    D -->|"Balanced & small errors"| I["Verify probabilities with ROC / Calibration"]
```

---

## 📐 Mathematical Definitions & Formulas

From the four binary confusion matrix cells (`TP`, `TN`, `FP`, `FN`) where $N = TP + TN + FP + FN$:

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

$$
\text{Precision (PPV)} = \frac{TP}{TP + FP}
$$

$$
\text{Recall (TPR / Sensitivity)} = \frac{TP}{TP + FN}
$$

$$
\text{Specificity (TNR)} = \frac{TN}{TN + FP}
$$

$$
\text{F1-Score} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}
$$

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Load dataset
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
)

# 2. Train pipeline
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Compute raw and row-normalized confusion matrices
cm = confusion_matrix(y_test, y_pred)
cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

# 4. Plot side-by-side
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
labels = data.target_names

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title("Confusion Matrix (Raw Counts)")
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("Actual Label")

sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=axes[1])
axes[1].set_title("Confusion Matrix (Row-Normalized)")
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("Actual Label")

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

Suppose an email spam detector processes 10 test emails (`1 = Spam`, `0 = Ham`):

```python
y_true = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 0])
y_pred = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 0])

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

summary = pd.DataFrame({
    "Metric": ["TP", "TN", "FP (Ham marked Spam)", "FN (Spam missed)", "Precision", "Recall"],
    "Value": [tp, tn, fp, fn, round(tp / (tp + fp), 3), round(tp / (tp + fn), 3)]
})
print(summary.to_string(index=False))
```

In spam filtering, **FP (blocking a real email)** is usually more painful for users than **FN (letting one spam message into the inbox)**, so teams inspect the `FP` cell closely before shipping.

---

## 🌍 Real-World Use Cases

| Domain | Positive Class | Critical Error Cell | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Cancer Screening** | Malignant tumor | **FN** | Missing cancer delays life-saving treatment. |
| **Email Spam Filter** | Spam | **FP** | Losing an important contract email destroys user trust. |
| **Credit Card Fraud** | Fraudulent transaction | **FN** & **FP** | FN causes direct financial loss; FP blocks legitimate shoppers. |
| **Optical Character Recognition (OCR)** | Digit `0`–`9` | Off-diagonal pairs | Reveals systematic swaps like `8` vs `3` or `1` vs `7`. |

---

## 🎤 Interview Q&A

**Q1: Why is `normalize="true"` helpful when plotting a confusion matrix for imbalanced data?**
> Raw counts are visually dominated by the majority class. Row-normalizing (`normalize="true"`) divides each cell by the total actual samples in its class, directly displaying per-class Recall on the diagonal.

**Q2: Can accuracy be 99% while the confusion matrix looks terrible?**
> Yes. If 99% of transactions are legitimate and a dummy model predicts `0` for everything, `TP = 0` and `FN = 100%` of fraud—accuracy is 99% yet the model is completely useless.

**Q3: What is the difference between Scikit-learn's default matrix orientation and textbook diagrams?**
> In `sklearn.metrics.confusion_matrix(y_true, y_pred)`, rows are **true** classes and columns are **predicted** classes, with class `0` first: `[[TN, FP], [FN, TP]]`. Some textbooks place `TP` in the top-left cell, so always check axis labels.

---

## ⚡ Quick Revision

- **Diagonal = correct predictions**; **off-diagonal = errors**.
- **Row-normalized diagonal = Recall**; **column-normalized diagonal = Precision**.
- `tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()` (binary only).
- Always inspect **both raw counts and normalized percentages** on imbalanced data.
- Depends on a **single decision threshold** (usually `0.5`); pair with threshold-free curves.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Classification Report Heatmap](../06_Classification_Report_Heatmap/README.md) • [Precision vs Recall](../04_Precision_vs_Recall/README.md) • [ROC Curve](../02_ROC_Curve/README.md) • [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md)
- **Official Documentation:**
  - [Scikit-learn `confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
  - [Scikit-learn `ConfusionMatrixDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html)
  - [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
