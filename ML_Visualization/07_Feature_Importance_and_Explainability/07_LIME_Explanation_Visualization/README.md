# 🍋 LIME Explanation Visualization

> **Explain any single prediction from any black-box model by fitting a simple, weighted linear surrogate model in its immediate neighborhood.**

![LIME Explanation Visualization](../../assets/52_lime_explanation_visualization.png)

> **Note:** The bundled PNG above is an **illustrative concept visualization** showing the canonical diverging horizontal bar chart of a LIME local explanation. To generate exact LIME explanations from your trained models, install `lime` (`pip install lime`) and run the official code below.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [Installation](#-installation)
- [Official LIME Python & Scikit-learn Code](#-official-lime-python--scikit-learn-code)
- [Practical ML Example: Explaining a Breast Cancer Prediction](#-practical-ml-example-explaining-a-breast-cancer-prediction)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

**LIME (Local Interpretable Model-agnostic Explanations)**, introduced by Ribeiro, Singh, & Guestrin (2016), answers one concrete question: *"Why did my black-box model predict **this** specific outcome for **this** single row, word document, or image?"*

Instead of explaining the entire model globally, LIME perturbs the target instance $x$, collects black-box predictions for those neighbors, weights neighbors by proximity $\pi_x(z)$, and fits a sparse **interpretable surrogate model** $g$ (typically Ridge regression) visualized as a **diverging horizontal bar chart**.

| Property | Detail |
|---|---|
| **Scope** | Local (single prediction $x$) |
| **Model Type** | Fully model-agnostic (Tabular, Text, Images) |
| **Surrogate Model** | Sparse weighted linear regression (Ridge) |
| **Visual Output** | Diverging horizontal bar chart (green = supports class, red = opposes class) |
| **Main Weakness** | Instability across random seeds & kernel width choices |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Single Instance x + Black-Box Model f"] --> B["Generate Perturbed Neighbors z Around x"]
    B --> C["Score Neighbors With f(z)"]
    C --> D["Compute Proximity Weights π_x(z)"]
    D --> E["Fit Sparse Linear Surrogate g(z')"]
    E --> F["Plot Top Signed Weights as Diverging Bar Chart"]

    style A fill:#1e293b,color:#fff
    style B fill:#fef3c7,color:#78350f
    style D fill:#dbeafe,color:#1e3a8a
    style E fill:#e0e7ff,color:#312e81
    style F fill:#dcfce7,color:#14532d
```

---

## 🧮 Mathematical Formulation

LIME selects an interpretable explanation model $g \in G$ (e.g., linear model with at most $K$ non-zero weights) that minimizes a **fidelity-plus-complexity** objective around instance $x$:

$$\xi(x) = \arg\min_{g \in G} \; \mathcal{L}\!\left(f, g, \pi_x\right) + \Omega(g)$$

Where:
- $\mathcal{L}(f, g, \pi_x) = \sum_{z \in Z} \pi_x(z) \left( f(z) - g(z') \right)^2$ is the **locally weighted squared error** (local fidelity).
- $\Omega(g)$ penalizes explanation complexity (e.g., number of selected features $K$).
- $\pi_x(z) = \exp\!\left(-\frac{D(x, z)^2}{\sigma^2}\right)$ is an **exponential proximity kernel** with distance metric $D$ and kernel width $\sigma$.

---

## 📦 Installation

`lime` is an optional package and may not be installed in all environments:

```bash
pip install lime
```

---

## 💻 Official LIME Python & Scikit-learn Code

```python
import matplotlib.pyplot as plt
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Load dataset & train classifier
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
class_names = data.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# 2. Initialize LimeTabularExplainer
explainer = LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    class_names=class_names,
    mode="classification",
    discretize_continuous=True,
    random_state=42,
)

# 3. Explain a single test instance
idx = 0
exp = explainer.explain_instance(
    data_row=X_test[idx],
    predict_fn=clf.predict_proba,
    num_features=10,
    num_samples=5000,
)

# 4. Print textual rules & plot Matplotlib figure
print(f"Predicted probabilities: {clf.predict_proba(X_test[idx:idx+1])[0].round(3)}")
for rule, weight in exp.as_list():
    print(f"{rule:<45} {weight:+.4f}")

fig = exp.as_pyplot_figure()
plt.title(f"LIME Local Explanation (Test Row #{idx})", fontweight="bold")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Comparing Explanations Across Modalities

LIME shines because the **exact same objective** works across three modalities:

| Modality | Explainer Class | Perturbation Unit |
|---|---|---|
| **Tabular** | `lime.lime_tabular.LimeTabularExplainer` | Gaussian / discretized feature intervals |
| **Text / NLP** | `lime.lime_text.LimeTextExplainer` | Randomly dropping words / tokens |
| **Images / CV** | `lime.lime_image.LimeImageExplainer` | Masking superpixels (segments) |

---

## 🌍 Real-World Use Cases

- **Loan / Insurance Denial Reasons:** Providing human-readable threshold rules (e.g., `credit_score <= 620`, `DTI > 0.42`) explaining a single applicant's decision.
- **Clinical Triage Support:** Showing physicians which vital signs pushed a specific patient's sepsis risk score above threshold.
- **NLP Debugging:** Highlighting which exact words caused a sentiment or spam classifier to misfire.
- **Image Model Auditing:** Verifying a dog-vs-wolf classifier looks at the animal's face rather than snow in the background.

---

## ⚠️ Key Pitfalls & Best Practices

- **Fix `random_state` and increase `num_samples` (e.g., `5000`):** Small perturbation samples make bar lengths jitter unpredictably between runs.
- **Check local fidelity ($R^2$):** `exp.score` tells you how accurately the linear surrogate actually approximates the black-box model in that neighborhood. If `exp.score` is low (e.g., `< 0.5`), **do not trust the bars**!
- **Sensitivity to `kernel_width` ($\sigma$):** Too small → noisy overfit surrogate; too large → ignores local curvature and becomes a crude global linear fit.
- **Discretization changes readability:** `discretize_continuous=True` creates clean human-readable bins (`mean radius <= 12.1`), while `False` returns linear slopes.

---

## 🎤 Interview Q&A

**Q1: How does LIME differ fundamentally from SHAP?**
> **LIME** fits a local weighted **linear surrogate** around perturbed neighbors (fast, intuitive rule labels, but no uniqueness/efficiency guarantee and can vary across runs). **SHAP** computes cooperative **Shapley values** that exactly sum to $f(x) - \mathbb{E}[f(X)]$, guaranteeing consistency and local accuracy.

**Q2: What does `exp.score` measure in LIME?**
> The weighted $R^2$ (local fidelity) of the linear surrogate model predicting the black-box model's outputs in the perturbed neighborhood. Low `exp.score` means the local decision boundary is too nonlinear for a linear explanation.

**Q3: Why can running LIME twice on the exact same instance produce slightly different rankings?**
> Because LIME draws **random Monte Carlo perturbations** around $x$ unless `random_state` is fixed and `num_samples` is large enough to converge.

---

## ⚡ Quick Revision

- **Objective:** $\xi(x) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_x) + \Omega(g)$.
- **Proximity Kernel:** $\pi_x(z) = \exp(-D(x, z)^2 / \sigma^2)$.
- **Always check:** Local fidelity (`exp.score`), `random_state`, and `num_samples`.
- **Install:** `pip install lime`.

---

## 🔗 Related Visualizations

- [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md) — Axiomatic game-theoretic alternative.
- [06. ICE Plot](../06_ICE_Plot/README.md) — Local curve for a single observation across one feature.
- [02. Permutation Importance](../02_Permutation_Importance/README.md) — Global validation-set counterpart.

---

## 📚 Official Documentation

- [LIME Official GitHub Repository](https://github.com/marcotcr/lime)
- [Ribeiro, Singh, & Guestrin (2016): "Why Should I Trust You?"](https://arxiv.org/abs/1602.04938)
- [Interpretable ML Book: LIME](https://christophm.github.io/interpretable-ml-book/lime.html)
