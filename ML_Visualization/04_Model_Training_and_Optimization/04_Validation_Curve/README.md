# 🎚️ Validation Curve

> Sweep a **single hyperparameter** across its range and plot training vs. cross-validation scores to pinpoint the exact bias–variance sweet spot.

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Quick Pattern Reference Table](#-quick-pattern-reference-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: Regularization Strength `alpha` in Ridge](#-practical-ml-example-regularization-strength-alpha-in-ridge)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Validation Curve](../../assets/30_validation_curve.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Sweep Hyperparameter λ on X-Axis"] --> B{"Where are we on the curve?"}
    B -- "Both Train & CV scores low" --> C["Underfitting Region<br/>Increase complexity / weaken regularization"]
    B -- "Train ≈ CV & BOTH peak" --> D["Optimal Sweet Spot λ*<br/>Select simpler side if plateau is flat"]
    B -- "Train climbs to 1.0, CV drops" --> E["Overfitting Region<br/>Reduce complexity / strengthen regularization"]
```

---

## 🎯 What It Shows

A **Validation Curve** fixes the training dataset size and varies **one hyperparameter** $\lambda$ (e.g., `max_depth`, `C`, `gamma`, `alpha`, `n_neighbors`). For each value $\lambda_j$, it performs $F$-fold cross-validation and plots:

- **Mean Training Score** (±1 std band)
- **Mean Cross-Validation Score** (±1 std band)

This directly visualizes how that single knob shifts the model between **high bias (underfitting)** and **high variance (overfitting)**.

---

## 📐 Mathematical Formulation

For a hyperparameter grid $\Lambda = \{\lambda_1, \lambda_2, \dots, \lambda_M\}$ evaluated via $F$-fold cross-validation:

$$\bar{S}_{\text{train}}(\lambda_j) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{train}}^{(f)}, \; \hat{h}_{\lambda_j}^{(f)}\right)$$

$$\bar{S}_{\text{cv}}(\lambda_j) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{val}}^{(f)}, \; \hat{h}_{\lambda_j}^{(f)}\right)$$

The optimal hyperparameter is selected by maximizing CV score (often applying the **one-standard-error rule** to favor simpler models):

$$\lambda^* = \arg\max_{\lambda \in \Lambda} \bar{S}_{\text{cv}}(\lambda)$$

For complexity hyperparameters plotted on logarithmic scales (like SVM `C`, `gamma`, Ridge `alpha`), use geometric spacing:

$$\lambda_j = 10^{a + \frac{j-1}{M-1}(b-a)}$$

---

## 📊 Quick Pattern Reference Table

| Hyperparameter Region | Train Score | CV Score | Interpretation |
|---|---|---|---|
| **Too simple** (e.g. `max_depth=1`, high `alpha`, high `k`) | Low | Low | Underfitting (High Bias) |
| **Sweet spot** | High | **Peaks** (high & close to train) | Optimal Bias–Variance Trade-off |
| **Too complex** (e.g. `max_depth=30`, low `alpha`, `k=1`) | Near 1.0 | Declines | Overfitting (High Variance) |
| **Peak at boundary** | High or rising | Still climbing at edge of range | Expand search range past the boundary! |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import validation_curve, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid", context="notebook")

X, y = load_breast_cancer(return_X_y=True)
depths = np.arange(1, 16)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

train_scores, val_scores = validation_curve(
    estimator=DecisionTreeClassifier(random_state=42),
    X=X, y=y,
    param_name="max_depth",
    param_range=depths,
    cv=cv, scoring="accuracy", n_jobs=-1
)

tr_m, tr_s = train_scores.mean(axis=1), train_scores.std(axis=1)
va_m, va_s = val_scores.mean(axis=1), val_scores.std(axis=1)
best_depth = depths[np.argmax(va_m)]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(depths, tr_m, "o-", label="Training Score", linewidth=2)
ax.fill_between(depths, tr_m - tr_s, tr_m + tr_s, alpha=0.15)
ax.plot(depths, va_m, "s-", label="CV Score", linewidth=2)
ax.fill_between(depths, va_m - va_s, va_m + va_s, alpha=0.15)
ax.axvline(best_depth, color="green", linestyle="--", label=f"Best max_depth={best_depth}")

ax.set_title("Validation Curve — Decision Tree max_depth (Breast Cancer)", fontsize=14, fontweight="bold")
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_xticks(depths)
ax.legend()
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Regularization Strength `alpha` in Ridge

For regularization parameters spanning orders of magnitude, plot the X-axis on a **log scale** (`semilogx`):

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

X, y = load_diabetes(return_X_y=True)
alphas = np.logspace(-3, 4, 20)
pipe = make_pipeline(StandardScaler(), Ridge())

tr, va = validation_curve(
    pipe, X, y, param_name="ridge__alpha", param_range=alphas,
    cv=5, scoring="r2", n_jobs=-1
)

plt.figure(figsize=(9, 5))
plt.semilogx(alphas, tr.mean(axis=1), "o-", label="Train R²", linewidth=2)
plt.semilogx(alphas, va.mean(axis=1), "s-", label="CV R²", linewidth=2)
best_alpha = alphas[np.argmax(va.mean(axis=1))]
plt.axvline(best_alpha, color="crimson", linestyle="--", label=f"Best alpha={best_alpha:.2f}")
plt.title("Validation Curve — Ridge Regression alpha (Diabetes)")
plt.xlabel("Regularization Strength (alpha, log scale)")
plt.ylabel("R² Score")
plt.legend()
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Sanity-Checking Search Ranges:** Before running an expensive `GridSearchCV`, plot validation curves for each hyperparameter individually to center your grid on the sweet spot.
2. **Choosing Tree Depth & Leaf Constraints:** Prevents overgrown decision trees and gradient-boosted trees from memorizing noise.
3. **Regularization Tuning:** Finds optimal L1/L2 penalties (`C`, `alpha`, `weight_decay`) without guessing blindly.
4. **One-Standard-Error Model Simplification:** Visually selects the simplest hyperparameter whose CV score lies within 1 SE of the maximum.

---

## 🎤 Interview Q&A

**Q1: If the highest CV score occurs at the very edge of your hyperparameter range, what does that mean?**  
**A:** Your search range is **too narrow**! You haven't crossed into the opposite regime (bias vs. variance) yet, so the true optimum may lie beyond that edge. Expand the range and re-plot.

**Q2: What is the "one-standard-error rule" when reading a validation curve?**  
**A:** Instead of blindly picking the absolute highest CV mean $\lambda^*$, select the **most regularized / simplest** hyperparameter value whose mean CV score is within one standard error of the peak. This reduces overfitting risk and often improves generalization.

**Q3: Why should SVM `C`, `gamma`, and Ridge `alpha` be plotted on a logarithmic X-axis?**  
**A:** Because their effect scales **multiplicatively** (orders of magnitude), not linearly. A linear grid from `0.001` to `1000` would waste 99% of points above `10` and miss all critical transitions between `0.001` and `1`.

---

## ⚡ Quick Revision

- **X-axis:** Values of a **single** hyperparameter $\lambda$ (log scale for `C`, `alpha`, `gamma`, LR).
- **Optimal point:** Peak of CV curve (prefer simpler model inside flat plateau / 1-SE band).
- **Boundary hit:** Always expand range if CV peak sits at the left or right edge.
- **Scikit-learn API:** `sklearn.model_selection.validation_curve(...)`

---

## 🔗 Cross-References

- **Previous:** [03 Learning Curve](../03_Learning_Curve/README.md)
- **Next:** [05 Hyperparameter Comparison](../05_Hyperparameter_Comparison/README.md)
- **Related:** [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: validation_curve](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.validation_curve.html)
- [Scikit-learn: ValidationCurveDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ValidationCurveDisplay.html)
- [Scikit-learn User Guide: Validation Curves](https://scikit-learn.org/stable/modules/learning_curve.html#validation-curve)
