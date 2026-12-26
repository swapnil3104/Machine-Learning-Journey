# 📈 ROC Curve (Receiver Operating Characteristic)

The **ROC Curve** plots a binary classifier's **True Positive Rate (TPR / Recall)** against its **False Positive Rate (FPR)** across every possible probability threshold. The **Area Under the Curve (AUC-ROC)** summarizes the model's threshold-independent ranking quality into a single score between `0` and `1`.

![ROC Curve](../../assets/14_roc_curve.png)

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

A classifier that outputs continuous scores or probabilities can behave completely differently depending on its decision threshold. Instead of committing to `0.5`, the ROC curve traces every cutoff from $t = 1.0$ (bottom-left: `(0, 0)`) to $t = 0.0$ (top-right: `(1, 1)`).

| AUC-ROC Range | Ranking Quality | Interpretation |
| :---: | :--- | :--- |
| **1.00** | Perfect | Every positive ranks above every negative |
| **0.90 – 0.99** | Excellent | Strong separation across most thresholds |
| **0.80 – 0.89** | Good | Useful ranking ability for most tasks |
| **0.70 – 0.79** | Fair | Moderate signal; room for feature engineering |
| **0.50** | Random | No better than a coin flip (diagonal dashed line) |
| **< 0.50** | Worse than random | Labels or score sign are likely inverted |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Compute predicted probabilities y_score"] --> B{"Dataset balanced?"}
    B -->|"Yes (or moderate imbalance)"| C["Plot ROC Curve & compute AUC"]
    B -->|"No (rare positive class < 5%)"| D["Prefer Precision-Recall Curve"]
    C --> E{"AUC near 0.5?"}
    E -->|"Yes"| F["Inspect features, leakage, or score polarity"]
    E -->|"No"| G["Compare candidate models by curve dominance"]
    G --> H["Select threshold using Precision vs Recall / Youden's J"]
```

---

## 📐 Mathematical Definitions & Formulas

At any threshold $t$:

$$
\text{TPR}(t) = \frac{TP(t)}{TP(t) + FN(t)}
$$

$$
\text{FPR}(t) = \frac{FP(t)}{FP(t) + TN(t)} = 1 - \text{Specificity}(t)
$$

$$
\text{AUC-ROC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(x))\,dx
$$

**Youden's $J$ statistic** identifies the threshold furthest vertically from the random diagonal:

$$
J(t) = \text{TPR}(t) - \text{FPR}(t) = \text{Sensitivity}(t) + \text{Specificity}(t) - 1
$$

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

plt.figure(figsize=(7, 5.5))
for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    score = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {score:.3f})")

    # Mark optimal Youden's J threshold
    best_idx = np.argmax(tpr - fpr)
    plt.scatter(fpr[best_idx], tpr[best_idx], s=60, zorder=5)

plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier (AUC = 0.500)")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

```python
from sklearn.metrics import roc_auc_score, roc_curve

y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1])
y_scores = np.array([0.12, 0.35, 0.42, 0.48, 0.71, 0.85, 0.25, 0.93])

fpr, tpr, thresholds = roc_curve(y_true, y_scores)
auc_val = roc_auc_score(y_true, y_scores)
j_idx = np.argmax(tpr - fpr)

print(f"ROC-AUC: {auc_val:.4f}")
print(f"Best Youden Threshold: {thresholds[j_idx]:.2f} (TPR={tpr[j_idx]:.2f}, FPR={fpr[j_idx]:.2f})")
```

---

## 🌍 Real-World Use Cases

- **Medical Diagnostics:** Evaluating biomarker tests where clinicians compare sensitivity vs. false-alarm rates.
- **Credit Risk Scoring:** Measuring how reliably a score separates defaulters from non-defaulters across risk tiers.
- **Ad Click-Through Ranking:** Comparing two rankers before choosing an operating cutoff or calibrating bids.
- **Biometrics & Verification:** Checking False Accept Rate (FPR) vs. True Accept Rate (TPR) in fingerprint or face matching.

---

## 🎤 Interview Q&A

**Q1: What is the probabilistic interpretation of AUC-ROC?**
> AUC-ROC equals the probability that a randomly chosen positive instance receives a higher predicted score than a randomly chosen negative instance: $P(\hat{s}(x^+) > \hat{s}(x^-))$.

**Q2: Why can AUC-ROC look overly optimistic on highly imbalanced datasets?**
> The x-axis denominator is $TN + FP$. When negatives vastly outnumber positives (e.g., 99:1), hundreds of false positives still yield a tiny FPR, making the ROC curve hug the top-left corner even when Precision is terrible.

**Q3: Is AUC-ROC sensitive to probability calibration?**
> No. Any strictly monotonic transformation of predicted probabilities leaves the ranking—and therefore the ROC curve and AUC—unchanged.

---

## ⚡ Quick Revision

- **X-axis:** `FPR = FP / (FP + TN)` | **Y-axis:** `TPR = TP / (TP + FN)`.
- **Diagonal line:** Random guessing (`AUC = 0.5`).
- **Invariant to class prevalence** and monotonic score scaling.
- **Blind to calibration** and can mislead under severe imbalance—pair with [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md).
- Always pass **continuous probabilities/scores** (`predict_proba[:, 1]`), never binary `0/1` predictions.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md) • [Calibration Curve](../07_Calibration_Curve/README.md) • [Precision vs Recall](../04_Precision_vs_Recall/README.md) • [Confusion Matrix](../01_Confusion_Matrix/README.md)
- **Official Documentation:**
  - [Scikit-learn `roc_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
  - [Scikit-learn `roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
  - [Scikit-learn `RocCurveDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.RocCurveDisplay.html)
