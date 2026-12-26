# 📈 Learning Curve

> Plot training and cross-validation scores against **training set size** to diagnose high bias vs. high variance and answer the million-dollar question: *"Will collecting more data actually help?"*

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Quick Pattern Reference Table](#-quick-pattern-reference-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: Comparing High Bias vs. High Variance](#-practical-ml-example-comparing-high-bias-vs-high-variance)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Learning Curve](../../assets/29_learning_curve.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Plot Score vs. Training Set Size N"] --> B{"Both curves converge at a LOW score?"}
    B -- "Yes (Small gap, low score)" --> C["High Bias / Underfitting<br/>More data will NOT help!"]
    C --> C1["Increase capacity, add features,<br/>or reduce regularization"]
    B -- "No: Train high, CV lower" --> D{"CV curve still rising at max N?"}
    D -- "Yes (Large gap)" --> E["High Variance / Overfitting<br/>More data WILL help!"]
    E --> E1["Collect more data, regularize,<br/>or simplify model"]
    D -- "No: Both high & converged" --> F["Well-Fitted Model<br/>Move to tuning / deployment"]
```

---

## 🎯 What It Shows

A **Learning Curve** evaluates a model using cross-validation on progressively larger subsets of the training data (e.g., 10%, 25%, 50%, 75%, 100%). At each sample size $m$, it plots:

- **Mean Training Score** (±1 std shaded band)
- **Mean Cross-Validation Score** (±1 std shaded band)

Unlike epoch curves, the X-axis is **dataset size $m$**, so it works for **any** model—including non-iterative ones like Decision Trees, k-NN, SVM, and Random Forests.

---

## 📐 Mathematical Formulation

For a training subset size $m \in \{m_1, m_2, \dots, m_K\}$ across $F$ cross-validation folds:

$$\bar{S}_{\text{train}}(m) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{train}}^{(f, m)}, \; \hat{h}^{(f, m)}\right)$$

$$\bar{S}_{\text{cv}}(m) = \frac{1}{F} \sum_{f=1}^{F} S\!\left(\mathcal{D}_{\text{val}}^{(f)}, \; \hat{h}^{(f, m)}\right)$$

Where $\hat{h}^{(f, m)}$ is the model trained on $m$ examples from fold $f$'s training split. In terms of error, the **expected prediction error** decomposes as:

$$\mathbb{E}\big[(y - \hat{f}_m(x))^2\big] = \underbrace{\text{Bias}^2(\hat{f}_m(x))}_{\text{underfitting}} + \underbrace{\text{Var}(\hat{f}_m(x))}_{\text{shrinks with } m} + \underbrace{\sigma^2}_{\text{irreducible noise}}$$

As $m \to \infty$:
- $\text{Var}(\hat{f}_m(x)) \to 0$ (the gap between train and CV closes).
- Both curves converge toward $\text{Bias}^2 + \sigma^2$ (for error) or the corresponding ceiling score (for accuracy/$R^2$).

---

## 📊 Quick Pattern Reference Table

| Pattern | Train Score | CV Score | Gap | Will More Data Help? | Best Next Step |
|---|---|---|---|---|---|
| **High Bias (Underfitting)** | Low & flat | Low & flat | Very small | **No** | Stronger model, more features, lower reg |
| **High Variance (Overfitting)** | Very high | Much lower, rising | Large | **Yes** | More data, regularization, feature selection |
| **Good Fit** | High | High, close to train | Small | Marginal | Deploy or fine-tune hyperparameters |
| **Noisy CV Curve** | Smooth | Wide std band | Variable | Yes (stabilizes) | Increase $F$-folds or add data |

---

## 💻 Executable Python Example

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.svm import SVC

sns.set_theme(style="whitegrid", context="notebook")

X, y = load_digits(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

train_sizes, train_scores, val_scores = learning_curve(
    estimator=SVC(gamma=0.001, C=10.0),
    X=X, y=y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=cv, scoring="accuracy", n_jobs=-1
)

tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_sizes, tr_mean, "o-", color="tab:blue", label="Training Score", linewidth=2)
ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, color="tab:blue", alpha=0.15)

ax.plot(train_sizes, va_mean, "s-", color="tab:orange", label="Cross-Validation Score", linewidth=2)
ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, color="tab:orange", alpha=0.15)

ax.set_title("Learning Curve — SVM (RBF, gamma=0.001) on Digits", fontsize=14, fontweight="bold")
ax.set_xlabel("Training Set Size (Number of Samples)")
ax.set_ylabel("Accuracy Score")
ax.set_ylim(0.7, 1.03)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Comparing High Bias vs. High Variance

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

X, y = make_regression(n_samples=300, n_features=1, noise=20.0, random_state=42)
y = y + 0.3 * (X[:, 0] ** 2) * 30  # add non-linearity

models = {
    "High Bias (Degree 1)": make_pipeline(PolynomialFeatures(1), LinearRegression()),
    "Balanced (Degree 2)": make_pipeline(PolynomialFeatures(2), LinearRegression()),
    "High Variance (Degree 10)": make_pipeline(PolynomialFeatures(10), LinearRegression()),
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (title, model) in zip(axes, models.items()):
    sizes, tr, va = learning_curve(
        model, X, y, cv=5, scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.15, 1.0, 8)
    )
    ax.plot(sizes, -tr.mean(axis=1), "o-", label="Train RMSE")
    ax.plot(sizes, -va.mean(axis=1), "s-", label="CV RMSE")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("RMSE (lower is better)")
    ax.legend()

plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Data Collection ROI Decisions:** Before paying \$50,000 to label 100k more images, a learning curve reveals whether validation error is still dropping meaningfully or has already plateaued.
2. **Model Complexity Selection:** Quickly shows whether a linear baseline is fundamentally bias-limited or whether a deep/ensemble model is variance-limited.
3. **Budgeting Active Learning:** Tracks how quickly a model's CV score climbs per batch of newly annotated examples.
4. **Debugging Small Tabular Datasets:** Quantifies whether model instability comes from insufficient rows vs. noisy features.

---

## 🎤 Interview Q&A

**Q1: How do you tell from a learning curve whether collecting more data will help?**  
**A:** Look at the **gap** and the **slope** of the CV curve at the largest training size. If there is a wide gap between training and CV scores **and** the CV curve is still trending upward (or downward for loss), more data will likely help. If both curves have already converged tightly at a poor score (high bias), more data won't help.

**Q2: Why does the training score usually *decrease* (or training error *increase*) as training set size grows?**  
**A:** With very few samples (e.g., 10 rows), even a simple model can memorize all of them effortlessly (score ≈ 1.0). As more diverse, noisy examples are added, it becomes harder to fit every single point perfectly, so the training score naturally drops toward the true asymptotic performance.

**Q3: What is the difference between a Learning Curve and a Validation Curve?**  
**A:** A **Learning Curve** varies **training set size** (diagnosing data sufficiency & bias/variance), whereas a **Validation Curve** varies a **single hyperparameter** at a fixed training set size (diagnosing model complexity tuning).

---

## ⚡ Quick Revision

- **X-axis:** Training set size $m$ (NOT epochs!).
- **High Bias:** Both curves converge low, tiny gap → **more data won't help**.
- **High Variance:** Train high, CV low & still climbing, wide gap → **more data helps**.
- **Scikit-learn API:** `sklearn.model_selection.learning_curve(...)`

---

## 🔗 Cross-References

- **Previous:** [02 Training vs Validation Accuracy](../02_Training_vs_Validation_Accuracy/README.md)
- **Next:** [04 Validation Curve](../04_Validation_Curve/README.md)
- **Related:** [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: learning_curve](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html)
- [Scikit-learn User Guide: Plotting Learning Curves](https://scikit-learn.org/stable/modules/learning_curve.html)
- [Scikit-learn: LearningCurveDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LearningCurveDisplay.html)
