# 🚀 Lift and Gain Charts

**Cumulative Gain** and **Lift Charts** translate classifier ranking scores directly into **business targeting ROI**. They answer the classic executive question: *If our team can only contact the top 20% of customers, what share of all buyers will we capture—and how many times better is that than picking randomly?*

![Lift and Gain Charts](../../assets/20_lift_and_gain_charts.png)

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

Stakeholders rarely know what `AUC = 0.84` means for revenue, but they *immediately* understand:
- **Cumulative Gain Chart:** *"Contacting the top 20% of scored leads captures **68% of all buyers** (vs. 20% randomly)."*
- **Lift Chart:** *"At the top 10% decile, our model achieves **4.2× Lift**—meaning it is 4.2 times more effective than random outreach."*

| Chart | X-Axis | Y-Axis | Random Baseline |
| :--- | :--- | :--- | :--- |
| **Cumulative Gain** | % of population targeted (sorted by score) | % of all positives captured | Diagonal line $y = x$ |
| **Lift Chart** | % of population targeted (or decile) | Gain ÷ % targeted | Horizontal line $y = 1.0$ |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Sort test samples descending by predicted probability"] --> B["Divide into cumulative percentiles / deciles"]
    B --> C["Compute Cumulative Gain = positives captured / total positives"]
    B --> D["Compute Lift = Cumulative Gain / fraction targeted"]
    C --> E["Plot Gain vs Random diagonal & Wizard perfect curve"]
    D --> F["Plot Lift vs horizontal baseline y = 1.0"]
    E --> G["Pick budget cutoff where marginal ROI drops"]
    F --> G
```

---

## 📐 Mathematical Definitions & Formulas

After sorting $N$ records in **descending order** of predicted probability $\hat{p}$, let $P$ be the total number of positives and $P_k$ be the number of positives among the top $k$ records (representing fraction $f = k / N$ of the population):

$$
\text{Cumulative Gain}(f) = \frac{P_k}{P}
$$

$$
\text{Cumulative Lift}(f) = \frac{\text{Cumulative Gain}(f)}{f} = \frac{P_k / k}{P / N} = \frac{\text{Precision@}k}{\pi}
$$

Maximum possible Lift at small $f$ (when top $k$ records are all positive):

$$
\text{Lift}_{\max} = \frac{1}{\pi}
$$

*(For a 10% positive rate $\pi = 0.10$, the maximum theoretical Lift is **10×**!)*

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Create synthetic customer conversion dataset (15% positive rate)
X, y = make_classification(
    n_samples=3000, n_features=15, n_informative=6,
    weights=[0.85, 0.15], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# 2. Fit classifier & predict probabilities
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
probs = clf.predict_proba(X_test)[:, 1]

# 3. Compute cumulative gain & lift
df = pd.DataFrame({"y_true": y_test, "y_prob": probs}).sort_values("y_prob", ascending=False).reset_index(drop=True)
df["cum_samples_pct"] = (np.arange(1, len(df) + 1) / len(df)) * 100
df["cum_positives"] = df["y_true"].cumsum()
df["gain_pct"] = (df["cum_positives"] / df["y_true"].sum()) * 100
df["lift"] = df["gain_pct"] / df["cum_samples_pct"]

# 4. Plot side-by-side Gain and Lift charts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Cumulative Gain
axes[0].plot(df["cum_samples_pct"], df["gain_pct"], lw=2.5, label="Random Forest")
axes[0].plot([0, 100], [0, 100], "k--", lw=1.5, label="Random Baseline")
pos_rate_pct = y_test.mean() * 100
axes[0].plot([0, pos_rate_pct, 100], [0, 100, 100], "g:", lw=2, label="Perfect Model")
axes[0].set_xlabel("% of Population Targeted")
axes[0].set_ylabel("% of Positives Captured (Gain)")
axes[0].set_title("Cumulative Gain Chart")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# Cumulative Lift
axes[1].plot(df["cum_samples_pct"], df["lift"], lw=2.5, color="#D95F02", label="Cumulative Lift")
axes[1].axhline(1.0, color="k", linestyle="--", lw=1.5, label="Random Baseline (Lift = 1.0)")
axes[1].set_xlabel("% of Population Targeted")
axes[1].set_ylabel("Lift Factor")
axes[1].set_title("Cumulative Lift Chart")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

Build a clean **Decile Lift Table**—the format marketing and CRM teams love most:

```python
df["decile"] = pd.qcut(df.index, q=10, labels=[f"D{i}" for i in range(1, 11)])
decile_table = df.groupby("decile", observed=False).agg(
    customers=("y_true", "count"),
    positives=("y_true", "sum"),
    response_rate=("y_true", "mean"),
)
overall_rate = y_test.mean()
decile_table["decile_lift"] = decile_table["response_rate"] / overall_rate
print(decile_table.round(3))
```

---

## 🌍 Real-World Use Cases

- **Direct Marketing & CRM Campaigns:** Reaching the highest-converting top 20% of customers to cut mailing/ad spend by 80%.
- **Customer Churn Retention:** Focusing limited account-manager calls on customers most likely to churn.
- **Debt Collection & Fraud Triage:** Prioritizing investigator queues where daily review capacity is strictly capped.
- **Credit & Underwriting:** Comparing response rates across deciles of risk scores.

---

## 🎤 Interview Q&A

**Q1: If a model has a Lift of 3.0 in the top 20% of customers, what percentage of total positives does it capture?**
> $\text{Gain} = \text{Lift} \times \text{\% Targeted} = 3.0 \times 20\% = \mathbf{60\%}$ of all positives!

**Q2: What happens to Cumulative Lift at 100% of the population?**
> It always converges to **1.0** because targeting everyone captures 100% of positives—identical to random selection of the full dataset.

**Q3: How is Cumulative Lift related to Precision?**
> $\text{Lift@}k = \frac{\text{Precision@}k}{\text{Base Rate } \pi}$. It normalizes Precision against the dataset's baseline prevalence.

---

## ⚡ Quick Revision

- Sort records **descending** by predicted probability before computing percentiles.
- **Gain** = `% positives captured` vs `% population targeted` (baseline: $y = x$).
- **Lift** = `Gain / % targeted` (baseline: $y = 1.0$).
- Maximum theoretical Lift = $1 / \pi$ (inverse of positive prevalence).
- Best visualization for **executive ROI & fixed-budget targeting**.

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [Precision-Recall Curve](../03_Precision_Recall_Curve/README.md) • [ROC Curve](../02_ROC_Curve/README.md) • [Calibration Curve](../07_Calibration_Curve/README.md)
- **Official Documentation:**
  - [Pandas `qcut` (Decile Binning)](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html)
  - [Scikit-learn `predict_proba` & Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
