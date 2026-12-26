# ⚖️ Precision vs Recall (Threshold Trade-Off)

The **Precision vs Recall vs Threshold** chart plots Precision, Recall (and optionally F1-score) explicitly as functions of the **decision threshold** $t \in [0, 1]$. Unlike ROC and PR curves—which hide threshold values along a parametric arc—this graph directly shows **which exact cutoff to deploy in production**.

![Precision vs Recall](../../assets/16_precision_vs_recall.png)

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

Scikit-learn defaults to `threshold = 0.5` when calling `.predict()`, but `0.5` is almost never optimal when false positives and false negatives carry unequal costs. Plotting Precision and Recall against threshold reveals:

- **Increasing threshold ($t \uparrow$):** Fewer positive predictions → **Higher Precision**, **Lower Recall**.
- **Decreasing threshold ($t \downarrow$):** More positive predictions → **Lower Precision**, **Higher Recall**.
- **Crossover / Break-Even Point:** Where `Precision(t) = Recall(t)`.

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Compute y_score via predict_proba"] --> B["Call precision_recall_curve"]
    B --> C["Plot Precision(t), Recall(t), F1(t) vs Threshold t"]
    C --> D{"Business priority?"}
    D -->|"Catch almost all positives"| E["Lower t (target high Recall)"]
    D -->|"Avoid false alarms"| F["Raise t (target high Precision)"]
    D -->|"Balanced trade-off"| G["Pick t maximizing F1(t)"]
    E --> H["Validate chosen t on held-out test set"]
    F --> H
    G --> H
```

---

## 📐 Mathematical Definitions & Formulas

For a chosen threshold $t \in [0, 1]$, define binary predictions $\hat{y}_i(t) = \mathbb{I}(p_i \ge t)$:

$$
\text{Precision}(t) = \frac{\sum_i y_i \cdot \mathbb{I}(p_i \ge t)}{\sum_i \mathbb{I}(p_i \ge t)}
$$

$$
\text{Recall}(t) = \frac{\sum_i y_i \cdot \mathbb{I}(p_i \ge t)}{\sum_i y_i}
$$

$$
F_\beta(t) = (1 + \beta^2) \cdot \frac{\text{Precision}(t) \cdot \text{Recall}(t)}{\beta^2 \cdot \text{Precision}(t) + \text{Recall}(t)}
$$

- Set $\beta > 1$ (e.g., $F_2$) to favor **Recall** over Precision.
- Set $\beta < 1$ (e.g., $F_{0.5}$) to favor **Precision** over Recall.

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, stratify=data.target, random_state=42
)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
clf.fit(X_train, y_train)
probs = clf.predict_proba(X_test)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_test, probs)
# precision and recall have length len(thresholds) + 1
p, r = precision[:-1], recall[:-1]
f1 = 2 * (p * r) / np.clip(p + r, 1e-12, None)

best_idx = np.argmax(f1)
best_t = thresholds[best_idx]

plt.figure(figsize=(8, 5))
plt.plot(thresholds, p, lw=2, label="Precision")
plt.plot(thresholds, r, lw=2, label="Recall")
plt.plot(thresholds, f1, lw=2, linestyle="--", label="F1-Score")
plt.axvline(best_t, color="red", linestyle=":", lw=1.5, label=f"Best F1 Threshold = {best_t:.2f}")
plt.xlabel("Decision Threshold (t)")
plt.ylabel("Score")
plt.title("Precision, Recall & F1 vs Decision Threshold")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

Suppose a fraud team requires **at least 90% Recall** on fraudulent transactions while keeping Precision as high as possible:

```python
# Select the highest threshold that still satisfies Recall >= 0.90
valid_mask = r >= 0.90
if np.any(valid_mask):
    idx = np.where(valid_mask)[0][-1]
    print(f"Chosen threshold: {thresholds[idx]:.3f} -> Precision={p[idx]:.3f}, Recall={r[idx]:.3f}")
```

---

## 🌍 Real-World Use Cases

| Application | Priority | Typical Threshold Strategy |
| :--- | :--- | :--- |
| **Cancer / Sepsis Screening** | High Recall | Lower threshold (`0.15–0.30`) so few sick patients are missed. |
| **Auto-Blocking Spam / Content** | High Precision | Raise threshold (`0.75–0.90`) to avoid censoring valid users. |
| **Customer Churn Outreach** | Balanced / Budget-capped | Choose threshold matching retention team call capacity. |
| **Loan Default Screening** | Risk-adjusted cost | Maximize expected profit using calibrated probability cutoff. |

---

## 🎤 Interview Q&A

**Q1: Why does `precision_recall_curve` return `len(precision) == len(thresholds) + 1`?**
> Scikit-learn appends a final anchor point `(precision=1.0, recall=0.0)` with no corresponding threshold to cleanly close the PR curve on the y-axis. Slice `precision[:-1]` and `recall[:-1]` when plotting against `thresholds`.

**Q2: Should you tune the decision threshold on your final test set?**
> No! Tuning threshold on the test set leaks test information and yields optimistic metrics. Tune it on a validation set or via out-of-fold CV predictions, then report final metrics on the untouched test set.

**Q3: Does changing the threshold alter a model's ROC-AUC or Average Precision?**
> No. Threshold tuning only moves the operating point *along* the existing ROC/PR curves without retraining the model.

---

## ⚡ Quick Revision

- **X-axis:** Decision Threshold $t \in [0, 1]$ | **Y-axis:** Metric Score `[0, 1]`.
- **Higher $t$** → Higher Precision, Lower Recall.
- **Lower $t$** → Lower Precision, Higher Recall.
- Slice `precision[:-1], recall[:-1]` to align arrays with `thresholds`.
- Always tune $t$ on a **validation set**, never the final test set.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md) • [F1 Score Comparison](../05_F1_Score_Comparison/README.md) • [Confusion Matrix](../01_Confusion_Matrix/README.md) • [Calibration Curve](../07_Calibration_Curve/README.md)
- **Official Documentation:**
  - [Scikit-learn `precision_recall_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
  - [Scikit-learn `TunedThresholdClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)
