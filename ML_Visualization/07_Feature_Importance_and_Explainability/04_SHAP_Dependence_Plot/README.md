# 📈 SHAP Dependence Plot

> **Reveal the exact functional curve of a feature—and expose hidden two-way interactions using vertical color dispersion.**

![SHAP Dependence Plot](../../assets/49_shap_dependence_plot.png)

> **Note:** The bundled PNG above is an **illustrative concept visualization** showing how a SHAP dependence plot displays feature values against SHAP contributions colored by an interacting feature. To compute exact dependence plots from your models, install `shap` (`pip install shap`) and run the official code below.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Mathematical Formulation](#-mathematical-formulation)
- [Installation](#-installation)
- [Official SHAP Python & Scikit-learn Code](#-official-shap-python--scikit-learn-code)
- [Practical ML Example: Auto-Detecting Interactions](#-practical-ml-example-auto-detecting-interactions)
- [Real-World Use Cases](#-real-world-use-cases)
- [Key Pitfalls & Best Practices](#-key-pitfalls--best-practices)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Related Visualizations](#-related-visualizations)
- [Official Documentation](#-official-documentation)

---

## 🎯 Overview

A **SHAP Dependence Plot** is a scatter plot that isolates a **single feature** $j$ and visualizes how its exact raw value ($x_j$, on the x-axis) drives its Shapley attribution ($\phi_j$, on the y-axis) across all samples. Every point is colored by a **second feature** $k$ (by default, the feature with the strongest interaction effect with $j$).

Unlike a **Partial Dependence Plot (PDP)**, which averages away heterogeneity into a single line, a SHAP Dependence Plot preserves **every individual observation**, making **vertical spread** directly interpretable as **interaction effects**.

| Property | Detail |
|---|---|
| **Scope** | Global feature curve + Local sample dots |
| **X-axis** | Actual value of feature $j$ |
| **Y-axis** | SHAP value $\phi_j$ for feature $j$ |
| **Color** | Value of interacting feature $k$ (auto or manual) |
| **Strength** | Immediately exposes thresholds, nonlinearity & interactions |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Computed SHAP Matrix Φ (n × p)"] --> B["Select Target Feature j"]
    B --> C["Plot Scatter: (x_{i,j}, φ_{i,j})"]
    C --> D["Select Interacting Feature k (Auto or Specified)"]
    D --> E["Color Points by Raw Value x_{i,k}"]
    E --> F["Inspect Curve Shape & Vertical Color Bands"]

    style A fill:#1e293b,color:#fff
    style C fill:#dbeafe,color:#1e3a8a
    style E fill:#fef3c7,color:#78350f
    style F fill:#dcfce7,color:#14532d
```

---

## 🧮 Mathematical Formulation

For each observation $i \in \{1, \dots, n\}$, the plot places a marker at coordinates:

$$\big(x_{i,j}, \; \phi_{i,j}\big), \quad \text{colored by } x_{i,k}$$

When a tree model supports exact **SHAP Interaction Values** ($\Phi_{i,j,k}$), the total SHAP value decomposes into a pure main effect plus pairwise interaction terms:

$$\phi_{i,j} = \Phi_{i,j,j} + \sum_{k \ne j} \Phi_{i,j,k}$$

Where:
- $\Phi_{i,j,j}$ is the **pure main effect** (vertical position with zero interaction).
- $\Phi_{i,j,k}$ is the **symmetric pairwise interaction** between features $j$ and $k$ ($\Phi_{i,j,k} = \Phi_{i,k,j}$), responsible for the **vertical dispersion** at a fixed value of $x_j$.

---

## 📦 Installation

```bash
pip install shap
```

---

## 💻 Official SHAP Python & Scikit-learn Code

```python
import matplotlib.pyplot as plt
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

X_sample = X_test.sample(n=600, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# 1. Dependence plot using modern scatter API (auto-selects strongest interaction color)
shap.plots.scatter(
    shap_values[:, "MedInc"],
    color=shap_values,
    show=False,
)
plt.title("SHAP Dependence Plot: MedInc (Auto Interaction Color)", fontweight="bold")
plt.tight_layout()
plt.show()

# 2. Explicitly specify interaction feature (e.g., Latitude)
shap.plots.scatter(
    shap_values[:, "MedInc"],
    color=shap_values[:, "Latitude"],
    show=False,
)
plt.title("SHAP Dependence Plot: MedInc colored by Latitude", fontweight="bold")
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: Auto-Detecting Interactions

Using the classic `shap.dependence_plot` API with raw NumPy arrays:

```python
import shap

# Compute raw SHAP values array
raw_shap = explainer.shap_values(X_sample)

# Automatically picks the interacting feature with highest approximate interaction index
shap.dependence_plot(
    "AveOccup",
    raw_shap,
    X_sample,
    interaction_index="auto",
    xmax=10,  # clip x-axis visually to inspect dense region
)
```

> **Tip:** Set `interaction_index=None` to remove coloring and focus purely on the main trend and vertical spread.

---

## 🌍 Real-World Use Cases

- **Pricing & Threshold Discovery:** Pinpointing exact price or income inflection points where predicted conversion drops sharply.
- **Clinical Decision Rules:** Observing how a drug dosage (`x_j`) helps younger patients but increases risk for older patients (`x_k`, color).
- **Geospatial Modeling:** Plotting `Longitude` vs. SHAP colored by `Latitude` to uncover regional price premiums.
- **Feature Engineering Inspiration:** Turning strong vertical color splits into explicit interaction terms (e.g., $x_j \times x_k$) for simpler linear models.

---

## ⚠️ Key Pitfalls & Best Practices

- **Vertical spread = interaction:** A thin, tight curve means feature $j$ acts independently. Thick vertical bands colored cleanly (red on top, blue on bottom) confirm a genuine interaction with feature $k$.
- **Sparse extremes can mislead:** Only trust curve shapes where the bottom **histogram / rug** shows dense sample support.
- **Don't confuse with PDP:** A PDP plots $E[f(x_j, X_{-j})]$, whereas a SHAP Dependence Plot plots $\phi_j$ (centered attribution including shared interaction credit).

---

## 🎤 Interview Q&A

**Q1: How do you recognize a strong interaction effect on a SHAP dependence plot?**
> Look at a fixed vertical slice of $x_j$. If points spread widely vertically **and** separate cleanly by color (e.g., red points strictly above blue points), feature $j$ interacts strongly with the coloring feature $k$.

**Q2: Why is a SHAP dependence plot often preferred over a Partial Dependence Plot (PDP)?**
> PDP only shows the **average** line, which can completely hide opposing subgroups (e.g., $+5$ for men and $-5$ for women averages to $0$). A SHAP dependence plot shows every single dot and colors by the interacting variable.

---

## ⚡ Quick Revision

- **Axes:** X = raw value $x_j$; Y = SHAP attribution $\phi_j$; Color = interacting feature $x_k$.
- **Formula:** $\phi_{i,j} = \Phi_{i,j,j} + \sum_{k \ne j} \Phi_{i,j,k}$.
- **Vertical spread + clean color separation = Interaction!**
- **Install:** `pip install shap`.

---

## 🔗 Related Visualizations

- [03. SHAP Summary Plot](../03_SHAP_Summary_Plot/README.md) — High-level overview before zooming in.
- [05. Partial Dependence Plot](../05_Partial_Dependence_Plot/README.md) — Average marginal effect comparison.
- [06. ICE Plot](../06_ICE_Plot/README.md) — Individual conditional curves showing heterogeneity.

---

## 📚 Official Documentation

- [SHAP Documentation — Scatter / Dependence Plot](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/scatter.html)
- [SHAP Interaction Values Guide](https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/tree_based_models/NHANES%20I%20Survival%20Model.html)
