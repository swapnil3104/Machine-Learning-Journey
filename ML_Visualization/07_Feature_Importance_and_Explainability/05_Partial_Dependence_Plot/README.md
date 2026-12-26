# 📉 Partial Dependence Plot (PDP)

> **Show the average marginal effect of one or two features on a model's predicted outcome while holding all other features at their empirical distribution.**

![Partial Dependence Plot](../../assets/50_partial_dependence_plot.png)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [1D vs. 2D PDP Comparison](#-1d-vs-2d-pdp-comparison)
- [Executable Python & Scikit-learn Code](#-executable-python--scikit-learn-code)
- [Practical ML Example: 1D & 2D Interaction Surface](#-practical-ml-example-1d--2d-interaction-surface)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

A **Partial Dependence Plot (PDP)**, introduced by Jerome Friedman (2001), is a **global, model-agnostic** visualization showing how the average prediction of a machine learning model changes as one (1D PDP) or two (2D PDP) target features vary across a grid of values.

All remaining features are **marginalized out** by averaging the model's predictions over the empirical dataset distribution.

| Property | Detail |
|---|---|
| **Scope** | Global (population average) |
| **Model Type** | Model-agnostic (`sklearn.inspection`) |
| **Dimensionality** | 1D line plot or 2D contour/heatmap |
| **Key Assumption** | Feature independence between $X_S$ and $X_C$ |
| **Main Blind Spot** | Can hide opposing individual subgroups |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Fitted Model f + Dataset X"] --> B["Choose Feature(s) S & Grid Values v_1 ... v_G"]
    B --> C["For Each Grid Value v_g"]
    C --> D["Replace Column(s) X_S With v_g for ALL n Rows"]
    D --> E["Predict f(v_g, X_C) for All n Rows & Average"]
    E --> F["Plot Grid Value v_g vs. Average Prediction f̂_S(v_g)"]

    style A fill:#1e293b,color:#fff
    style D fill:#fef3c7,color:#78350f
    style E fill:#dbeafe,color:#1e3a8a
    style F fill:#dcfce7,color:#14532d
```

---

## 🧮 Mathematical Formulation

Let $X_S$ be the feature(s) we want to visualize (typically 1 or 2 features), and $X_C$ be the complementary set of all other features ($X = X_S \cup X_C$). The theoretical **partial dependence function** is:

$$\hat{f}_S(x_S) = \mathbb{E}_{X_C}\!\left[ \hat{f}(x_S, X_C) \right] = \int \hat{f}(x_S, x_C) \, d\mathbb{P}(x_C)$$

In practice, this integral is estimated using **Monte Carlo averaging** over the $n$ observed rows in the dataset:

$$\hat{f}_S(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}\!\left(x_S, \, x_{i,C}\right)$$

---

## 🔀 1D vs. 2D PDP Comparison

| Aspect | 1D PDP | 2D PDP |
|---|---|---|
| **Visual Form** | Line curve with rug/decile ticks | Contour / filled heatmap |
| **Features Shown** | 1 feature ($X_1$) | 2 features ($X_1, X_2$) |
| **Detects Interactions?** | No (averages them out) | Yes (non-parallel contours) |
| **Interpretability** | Very intuitive for non-technical audiences | Best for exploring feature pairs |

---

## 💻 Executable Python & Scikit-learn Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = HistGradientBoostingRegressor(max_iter=200, random_state=42)
model.fit(X_train, y_train)

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(12, 4.5))

PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=["MedInc", "AveOccup", "HouseAge"],
    grid_resolution=50,
    percentiles=(0.02, 0.98),
    ax=ax,
    line_kw={"color": "#2563eb", "linewidth": 2.4},
)

fig.suptitle("1D Partial Dependence Plots — California Housing (HGBR)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: 1D & 2D Interaction Surface

```python
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

fig, ax = plt.subplots(figsize=(6.5, 5.2))
PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=[("MedInc", "AveOccup")],
    grid_resolution=30,
    percentiles=(0.05, 0.95),
    ax=ax,
)
ax.set_title("2D PDP: Interaction Between MedInc and AveOccup", fontweight="bold")
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

- **Pricing Elasticity:** Showing how average conversion probability drops as product price rises across deciles.
- **Credit Underwriting:** Demonstrating monotonic behavior (e.g., higher debt-to-income never lowers risk) to compliance teams.
- **Energy Demand Forecasting:** Visualizing average load response to ambient temperature (classic U-shape from heating + AC).
- **Policy & Stakeholder Briefings:** Clean, self-explanatory curves requiring no game-theory background.

---

## ⚠️ Key Pitfalls & Best Practices

- **Always show decile/rug ticks** at the bottom so readers never trust extrapolated flat regions with zero data.
- **Never ignore correlated features:** Replacing `square_feet = 5000` on a row with `bedrooms = 1` creates unrealistic synthetic houses.
- **Always pair 1D PDP with [ICE curves](../06_ICE_Plot/README.md):** If half the population slopes $+10$ and half slopes $-10$, the PDP looks completely flat (`0`)!
- **Use `percentiles=(0.02, 0.98)`** (or similar) to avoid extreme outliers dominating the x-axis.

---

## 🎤 Interview Q&A

**Q1: What is the biggest assumption of a Partial Dependence Plot?**
> **Feature independence** between the plotted feature(s) $X_S$ and all other features $X_C$. If they are correlated, the PDP forces the model to evaluate unrealistic feature combinations outside the true data manifold.

**Q2: When can a PDP look completely flat even though the feature is strongly important?**
> When there are **heterogeneous opposing effects** (e.g., $+1$ for group A and $-1$ for group B cancel out in the average). Always check with an **ICE Plot**!

**Q3: What is the difference between a PDP and a Marginal Plot (M-Plot)?**
> A PDP marginalizes over the **marginal** distribution $\mathbb{P}(X_C)$, while an M-Plot conditions on the **conditional** distribution $\mathbb{P}(X_C \mid X_S = x_S)$ to avoid impossible combinations (at the cost of mixing correlated feature effects).

---

## ⚡ Quick Revision

- **Formula:** $\hat{f}_S(x_S) = \frac{1}{n}\sum_{i=1}^{n} \hat{f}(x_S, x_{i,C})$.
- **Strengths:** Intuitive, model-agnostic, crisp global average curve, easy 2D interaction heatmaps.
- **Weaknesses:** Feature independence assumption, hides individual heterogeneity, vulnerable to extrapolation.
- **Fix:** Pair with **ICE plots** (`kind="both"`) and check **SHAP Dependence Plots**.

---

## 🔗 Related Visualizations

- [06. ICE Plot](../06_ICE_Plot/README.md) — Disaggregates the PDP average into individual curves.
- [04. SHAP Dependence Plot](../04_SHAP_Dependence_Plot/README.md) — Preserves individual dots + interaction coloring.
- [02. Permutation Importance](../02_Permutation_Importance/README.md) — Identifies which features deserve a PDP.

---

## 📚 Official Documentation

- [Scikit-learn `PartialDependenceDisplay` API](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.PartialDependenceDisplay.html)
- [Scikit-learn User Guide: Partial Dependence and ICE Plots](https://scikit-learn.org/stable/modules/partial_dependence.html)
- [Interpretable ML Book: Partial Dependence Plot (PDP)](https://christophm.github.io/interpretable-ml-book/pdp.html)
