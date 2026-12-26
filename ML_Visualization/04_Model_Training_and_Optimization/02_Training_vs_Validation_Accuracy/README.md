# 🎯 Training vs Validation Accuracy

> Monitor the fraction of correct predictions on seen and unseen data across epochs to verify generalization, catch overfitting, and compare accuracy dynamics against loss curves.

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Quick Pattern Reference Table](#-quick-pattern-reference-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: Accuracy vs. Loss Side-by-Side](#-practical-ml-example-accuracy-vs-loss-side-by-side)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Training vs Validation Accuracy](../../assets/28_training_vs_validation_accuracy.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Inspect Train & Val Accuracy"] --> B{"Both > random baseline?"}
    B -- "No: flat near chance" --> C["Check labels, LR, scaling,<br/>or severe underfitting"]
    B -- "Yes, both low (e.g. 60%)" --> D["High Bias / Underfitting<br/>Add features or model capacity"]
    B -- "Train ~99%, Val << Train" --> E["High Variance / Overfitting<br/>Regularize, dropout, early stop"]
    B -- "Val plateaus, Check Loss" --> F{"Val Loss rising?"}
    F -- "Yes" --> G["Calibration Drift!<br/>Stop at min val loss"]
    F -- "No" --> H["Healthy Convergence<br/>Evaluate on holdout test set"]
```

---

## 🎯 What It Shows

A **Training vs Validation Accuracy** plot tracks the percentage of correctly classified examples over training epochs (or boosting rounds) for both:

- **Training Accuracy:** Fraction of correct predictions on the training split.
- **Validation Accuracy:** Fraction of correct predictions on the held-out validation split.

Unlike loss (lower is better), accuracy is **higher is better** and bounded in $[0, 1]$, making it immediately intuitive for both engineers and non-technical stakeholders.

---

## 📐 Mathematical Formulation

At epoch $t$, given true labels $y_i$ and predicted classes $\hat{y}_i^{(t)} = \arg\max_k \hat{p}_{i,k}^{(t)}$:

$$\text{Acc}_{\text{train}}(t) = \frac{1}{N_{\text{train}}} \sum_{i \in \mathcal{D}_{\text{train}}} \mathbb{I}\!\left(\hat{y}_i^{(t)} = y_i\right)$$

$$\text{Acc}_{\text{val}}(t) = \frac{1}{N_{\text{val}}} \sum_{j \in \mathcal{D}_{\text{val}}} \mathbb{I}\!\left(\hat{y}_j^{(t)} = y_j\right)$$

Where $\mathbb{I}(\cdot)$ is the indicator function ($1$ if true, $0$ otherwise). The **accuracy generalization gap** is:

$$\Delta_{\text{Acc}}(t) = \text{Acc}_{\text{train}}(t) - \text{Acc}_{\text{val}}(t)$$

---

## 📊 Quick Pattern Reference Table

| Pattern | Train Acc | Val Acc | Gap $\Delta_{\text{Acc}}$ | Diagnosis | Recommended Action |
|---|---|---|---|---|---|
| **Good Fit** | High & smooth | Tracks train closely | Small (1–3%) | Strong generalization | Keep checkpoint & test |
| **Overfitting** | Approaches 99–100% | Plateaus or declines | Large & growing | Memorizing training set | Regularize, more data, early stop |
| **Underfitting** | Stays low | Stays low | Small | Insufficient capacity / signal | Deeper model, feature engineering |
| **Stuck at Majority Class** | Equals majority % | Equals majority % | ~0% | Class imbalance or dead LR | Class weights, PR-AUC, tune LR |
| **Noisy Val Acc** | Smooth climb | Oscillates up/down | Variable | Small val set / high LR | Larger val set, K-fold avg, lower LR |

---

## 💻 Executable Python Example

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

sns.set_theme(style="whitegrid", context="notebook")

# 1. Load multi-class Digits dataset (10 classes)
digits = load_digits()
X_train, X_val, y_train, y_val = train_test_split(
    digits.data, digits.target, test_size=0.3, stratify=digits.target, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

# 2. Track epoch-by-epoch accuracy
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64), alpha=0.05,
    learning_rate_init=0.005, max_iter=1, random_state=42
)
classes = np.unique(y_train)
epochs = 60
train_acc, val_acc = [], []

for _ in range(epochs):
    mlp.partial_fit(X_train_s, y_train, classes=classes)
    train_acc.append(accuracy_score(y_train, mlp.predict(X_train_s)))
    val_acc.append(accuracy_score(y_val, mlp.predict(X_val_s)))

best_epoch = int(np.argmax(val_acc)) + 1

# 3. Inspect key epochs
df = pd.DataFrame({
    "epoch": np.arange(1, epochs + 1),
    "train_acc": train_acc,
    "val_acc": val_acc,
    "gap": np.array(train_acc) - np.array(val_acc)
})
print(df.iloc[[0, best_epoch - 1, -1]].to_string(index=False))

# 4. Plot Training vs Validation Accuracy
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(df["epoch"], df["train_acc"], label="Training Accuracy", linewidth=2)
ax.plot(df["epoch"], df["val_acc"], label="Validation Accuracy", linewidth=2)
ax.axvline(best_epoch, color="green", linestyle="--", label=f"Best Val Acc Epoch ({best_epoch})")
ax.fill_between(df["epoch"], df["val_acc"], df["train_acc"], color="orange", alpha=0.12, label="Overfitting Gap")
ax.set_title("Training vs Validation Accuracy — Digits Classification", fontsize=14, fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_ylim(0.5, 1.02)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Accuracy vs. Loss Side-by-Side

Plotting accuracy and loss side-by-side reveals the classic **calibration drift** where validation accuracy stays flat while validation log-loss starts climbing:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

X, y = make_classification(
    n_samples=1200, n_features=20, n_informative=8, n_redundant=6,
    flip_y=0.08, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

gb = GradientBoostingClassifier(n_estimators=250, learning_rate=0.08, max_depth=4, random_state=42)
gb.fit(X_train, y_train)

tr_acc = [accuracy_score(y_train, p) for p in gb.staged_predict(X_train)]
va_acc = [accuracy_score(y_val, p) for p in gb.staged_predict(X_val)]
tr_loss = [log_loss(y_train, p) for p in gb.staged_predict_proba(X_train)]
va_loss = [log_loss(y_val, p) for p in gb.staged_predict_proba(X_val)]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(tr_acc, label="Train Acc")
axes[0].plot(va_acc, label="Val Acc")
axes[0].set_title("Accuracy Over Boosting Rounds")
axes[0].set_xlabel("Trees"); axes[0].set_ylabel("Accuracy"); axes[0].legend()

axes[1].plot(tr_loss, label="Train Loss")
axes[1].plot(va_loss, label="Val Loss")
axes[1].axvline(int(np.argmin(va_loss)), color="crimson", linestyle="--", label="Min Val Loss")
axes[1].set_title("Log-Loss Over Boosting Rounds")
axes[1].set_xlabel("Trees"); axes[1].set_ylabel("Log-Loss"); axes[1].legend()

plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Computer Vision & NLP Training Dashboards:** Stakeholders track top-1/top-5 accuracy per epoch alongside loss to monitor progress toward SLA targets.
2. **Comparing Model Families Quickly:** Seeing that an MLP reaches 97% val accuracy in 15 epochs vs. 85 epochs guides compute budgeting.
3. **Class-Imbalance Sanity Check:** Spotting a curve pinned at exactly `95.0%` from epoch 1 immediately exposes a degenerate majority-class predictor.
4. **Deciding Regularization Strength:** If training accuracy is 100% and validation accuracy is 78%, the 22% gap quantifies exactly how much variance regularization must remove.

---

## 🎤 Interview Q&A

**Q1: Why shouldn't you use Training vs Validation Accuracy alone for early stopping?**  
**A:** Accuracy is a **step function** that ignores prediction confidence and probability calibration. Validation loss often starts rising (indicating overfitting) dozens of epochs before validation accuracy begins to fall.

**Q2: What is the accuracy paradox in imbalanced datasets?**  
**A:** If 98% of samples belong to Class 0, a trivial model predicting Class 0 always achieves 98% train and validation accuracy while catching **zero** Class 1 cases. Always check balanced accuracy, F1, or PR-AUC on imbalanced data.

**Q3: Why is the training accuracy gap usually written as $\text{Acc}_{\text{train}} - \text{Acc}_{\text{val}}$ while the loss gap is $\mathcal{L}_{\text{val}} - \mathcal{L}_{\text{train}}$?**  
**A:** Both conventions make the overfitting gap **positive** when the model performs better on training data than validation data.

---

## ⚡ Quick Revision

- **Formula:** $\Delta_{\text{Acc}}(t) = \text{Acc}_{\text{train}}(t) - \text{Acc}_{\text{val}}(t)$
- **Higher is better**, bounded in $[0, 1]$.
- **Always pair with** [Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md) to catch calibration drift.
- **Imbalanced data warning:** Flat accuracy near majority proportion ≠ good model!

---

## 🔗 Cross-References

- **Previous:** [01 Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md)
- **Next:** [03 Learning Curve](../03_Learning_Curve/README.md)
- **Related:** [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)
- [Scikit-learn: MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [Scikit-learn: GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
