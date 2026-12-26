# 🎯 Precision-Recall Curve (PR Curve)

The **Precision-Recall (PR) Curve** plots **Precision** against **Recall** across every probability threshold of a binary classifier. Summarized by **Average Precision (AP)**, it is the gold-standard visualization for **imbalanced classification** because it completely ignores True Negatives (`TN`).

![Precision-Recall Curve](../../assets/15_precision_recall_curve.png)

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

When positives are rare (e.g., 1% fraud or 0.5% rare disease), a model that generates 500 false alarms out of 100,000 negatives still achieves `FPR = 0.005` on an ROC curve—looking deceptively great! The PR curve immediately exposes those 500 false alarms because **Precision** drops sharply whenever `FP` grows relative to `TP`.

| Metric | Positive-Class Focus | Baseline (Random Model) |
| :--- | :--- | :--- |
| **ROC Curve (AUC)** | Includes `TN` via `FPR` | Always `0.50` |
| **PR Curve (AP)** | Ignores `TN` completely | **Positive class prevalence** $\pi = \frac{P}{P+N}$ |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Check positive prevalence pi = P / (P + N)"] --> B{"Imbalanced (pi < 0.15)?"}
    B -->|"Yes"| C["Compute Precision-Recall Curve & AP"]
    B -->|"No"| D["Compare ROC and PR together"]
    C --> E["Plot horizontal random baseline y = pi"]
    E --> F{"AP >> pi?"}
    F -->|"No"| G["Model fails to rank rare positives"]
    F -->|"Yes"| H["Pick threshold with target Precision or Recall"]
```

---

## 📐 Mathematical Definitions & Formulas

At decision threshold $t$:

$$
\text{Precision}(t) = \frac{TP(t)}{TP(t) + FP(t)}, \qquad \text{Recall}(t) = \frac{TP(t)}{TP(t) + FN(t)}
$$

**Average Precision (AP)** computes the weighted mean of precisions achieved at each threshold (step-wise, avoiding overly optimistic linear interpolation):

$$
\text{AP} = \sum_{n} (R_n - R_{n-1}) \cdot P_n
$$

where $P_n$ and $R_n$ are the precision and recall at the $n$-th threshold.

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score

# 1. Generate imbalanced binary dataset (5% positives)
X, y = make_classification(
    n_samples=3000, n_features=20, n_informative=6,
    weights=[0.95, 0.05], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 2. Fit two classifiers
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

plt.figure(figsize=(7, 5.5))
for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    plt.plot(recall, precision, lw=2, label=f"{name} (AP = {ap:.3f})")

# 3. Random baseline equals positive prevalence
baseline = y_test.mean()
plt.axhline(baseline, color="gray", linestyle="--", lw=1.5, label=f"No-Skill Baseline ({baseline:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (Imbalanced Dataset)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

y_true = np.array([0, 0, 0, 1, 0, 1, 0, 0, 1, 0])
y_score = np.array([0.05, 0.12, 0.18, 0.62, 0.25, 0.88, 0.41, 0.15, 0.77, 0.55])

precision, recall, thresholds = precision_recall_curve(y_true, y_score)
ap = average_precision_score(y_true, y_score)
print(f"Positive prevalence: {y_true.mean():.2f}")
print(f"Average Precision (AP): {ap:.3f}")
```

---

## 🌍 Real-World Use Cases

- **Credit Card Fraud Detection:** Where genuine transactions outnumber fraud by 500:1.
- **Information Retrieval & Search Ranking:** Measuring how many top-$k$ returned documents are relevant.
- **Defect Detection in Manufacturing:** Catching rare faulty units without halting production lines constantly.
- **Cybersecurity Intrusion Alerts:** Keeping analyst alert fatigue (low precision) manageable while catching real attacks.

---

## 🎤 Interview Q&A

**Q1: Why is `average_precision_score` preferred over trapezoidal `auc(recall, precision)`?**
> Linear interpolation between distant PR points can be overly optimistic. `average_precision_score` uses a step-wise right-Riemann sum that accurately reflects achievable precision at each recall level.

**Q2: What is the score of a random classifier on a PR curve when only 2% of examples are positive?**
> Approximately **0.02** (the horizontal baseline equals positive prevalence $\pi$), *not* 0.50 as in ROC curves.

**Q3: Is a PR curve always monotonically decreasing?**
> No. While Recall increases smoothly as threshold drops, Precision can temporarily rise if a cluster of positives appears just below a threshold—creating the characteristic sawtooth pattern.

---

## ⚡ Quick Revision

- **X-axis:** `Recall` | **Y-axis:** `Precision`.
- **Ideal corner:** **Top-right `(1, 1)`** (opposite of ROC's top-left).
- **Random baseline:** Horizontal line at positive prevalence $\pi$.
- **Preferred metric for imbalanced data** because it omits `TN`.
- Summarize with **Average Precision (AP)**, not naive trapezoidal AUC.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [ROC Curve](../02_ROC_Curve/README.md) • [Precision vs Recall](../04_Precision_vs_Recall/README.md) • [F1 Score Comparison](../05_F1_Score_Comparison/README.md) • [Lift and Gain Charts](../08_Lift_and_Gain_Charts/README.md)
- **Official Documentation:**
  - [Scikit-learn `precision_recall_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
  - [Scikit-learn `average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
  - [Scikit-learn `PrecisionRecallDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PrecisionRecallDisplay.html)
