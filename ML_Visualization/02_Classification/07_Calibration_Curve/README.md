# 🎯 Calibration Curve (Reliability Diagram)

A **Calibration Curve** (or **Reliability Diagram**) compares a classifier's **mean predicted probability** against the **actual observed fraction of positives** across probability bins. It answers a critical production question that ROC and F1 never ask: *When the model predicts 0.80 probability, does the event actually happen 80% of the time?*

![Calibration Curve](../../assets/19_calibration_curve.png)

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

Many powerful classifiers rank well (high AUC-ROC) yet output **badly distorted probabilities**:

| Classifier Family | Typical Calibration Behavior | Visual Signature |
| :--- | :--- | :--- |
| **Logistic Regression** | Usually well-calibrated (log-loss objective) | Hugs the $y = x$ diagonal |
| **Naive Bayes** | Overconfident (pushes probabilities toward `0` and `1`) | **S-shape** below diagonal on right, above on left |
| **Random Forest / SVM** | Underconfident (clusters near `0.5`, avoids extremes) | **Inverted S-shape** above diagonal on left, below on right |
| **Deep Neural Nets (uncalibrated)** | Often overconfident after long training | Sharp gaps away from diagonal |

---

## 🧭 Diagnostic Flowchart

```mermaid
flowchart LR
    A["Get predicted probabilities y_prob"] --> B["Bin into M intervals & plot Reliability Diagram"]
    B --> C["Compute Brier Score & ECE"]
    C --> D{"Hugs y = x diagonal?"}
    D -->|"Yes"| E["Probabilities trustworthy for expected-value math"]
    D -->|"No (S-shape / underconfident)"| F["Apply CalibratedClassifierCV on validation set"]
    F -->|"Small data (< 1000 rows)"| G["method='sigmoid' (Platt Scaling)"]
    F -->|"Large data (>= 1000 rows)"| H["method='isotonic' (Isotonic Regression)"]
    G --> I["Re-plot Calibration Curve & verify lower Brier Score"]
    H --> I
```

---

## 📐 Mathematical Definitions & Formulas

A model is **perfectly calibrated** if, for all $p \in [0, 1]$:

$$
P\bigl(Y = 1 \mid \hat{p}(X) = p\bigr) = p
$$

**Brier Score** (proper scoring rule combining calibration + refinement; lower is better):

$$
\text{Brier Score} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2
$$

**Expected Calibration Error (ECE)** across $M$ bins $B_1, \dots, B_M$:

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \bigl|\text{acc}(B_m) - \text{conf}(B_m)\bigr|
$$

---

## 💻 Complete Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

X, y = make_classification(n_samples=4000, n_features=20, n_informative=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "GaussianNB (Uncalibrated)": GaussianNB(),
    "GaussianNB (Platt Calibrated)": CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5),
}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 7.5), gridspec_kw={"height_ratios": [3, 1]})
ax1.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfectly Calibrated")

for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_test, probs)
    ax1.plot(mean_pred, frac_pos, marker="o", lw=2, label=f"{name} (Brier={brier:.3f})")
    ax2.hist(probs, range=(0, 1), bins=20, alpha=0.4, label=name)

ax1.set_ylabel("Fraction of Positives (Observed)")
ax1.set_title("Calibration Curve (Reliability Diagram)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

ax2.set_xlabel("Mean Predicted Probability")
ax2.set_ylabel("Count")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example with Sample Data

```python
# Compare Brier score before and after checking reliability
y_true = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1])
p_well = np.array([0.1, 0.2, 0.3, 0.7, 0.2, 0.8, 0.9, 0.8, 0.3, 0.9])
p_bad  = np.array([0.01, 0.01, 0.99, 0.99, 0.01, 0.99, 0.99, 0.99, 0.01, 0.99])

print(f"Well-calibrated Brier: {brier_score_loss(y_true, p_well):.4f}")
print(f"Overconfident Brier:   {brier_score_loss(y_true, p_bad):.4f}")
```

---

## 🌍 Real-World Use Cases

- **Insurance Pricing & Credit Risk:** Expected Loss = `PD × LGD × EAD` requires true, calibrated Default Probabilities (`PD`).
- **Medical Risk Calculators:** Patients and doctors need honest risk estimates ("20% chance of recurrence"), not arbitrary rank scores.
- **Weather Forecasting:** "70% chance of rain" literally means rain occurs on ~7 out of 10 such days.
- **Programmatic Ad Bidding:** Optimal bid price equals `Expected Value × P(click)`.

---

## 🎤 Interview Q&A

**Q1: Does probability calibration improve AUC-ROC?**
> Usually no (Platt scaling is strictly monotonic, so AUC-ROC is identical; isotonic regression can slightly change AUC only via ties). Calibration improves **Brier score, log-loss, and probability accuracy**, not ranking.

**Q2: When should you choose Platt Scaling (`sigmoid`) vs. Isotonic Regression (`isotonic`)?**
> Use **Platt Scaling** when calibration data is small (< ~1,000 samples) or distortion is S-shaped. Use **Isotonic Regression** when you have abundant data and the distortion is non-parametric/monotonic (it easily overfits on small sets).

**Q3: Why should you always plot a histogram of predicted probabilities below the calibration curve?**
> Because empty or sparse bins produce noisy dots. The histogram shows whether each bin has enough samples to trust its empirical positive fraction.

---

## ⚡ Quick Revision

- **X-axis:** Mean predicted probability | **Y-axis:** Observed fraction of positives.
- **Ideal:** Lies exactly on the **$y = x$ diagonal**.
- **Above diagonal** → Model is *under-predicting* probability (too conservative).
- **Below diagonal** → Model is *over-predicting* probability (too confident).
- Pair with **Brier Score** and a **probability histogram** underneath.
- Calibrate with **`CalibratedClassifierCV`** using held-out/CV data (never the final test set).

---

## 🔗 Cross-References & Official Docs

- **Related Graphs:** [ROC Curve](../02_ROC_Curve/README.md) • [Lift and Gain Charts](../08_Lift_and_Gain_Charts/README.md) • [Precision vs Recall](../04_Precision_vs_Recall/README.md)
- **Official Documentation:**
  - [Scikit-learn `calibration_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
  - [Scikit-learn `CalibrationDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibrationDisplay.html)
  - [Scikit-learn `CalibratedClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
  - [Scikit-learn `brier_score_loss`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)
