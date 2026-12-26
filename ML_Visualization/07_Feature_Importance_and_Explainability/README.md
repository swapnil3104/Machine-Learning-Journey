# 🔍 Category 07: Feature Importance & Explainability

> **Understand *why* your machine learning model predicts what it predicts — from global tree-based rankings to game-theoretic local explanations.**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Navigation Table](#-navigation-table)
- [Explainability Taxonomy & Workflow](#-explainability-taxonomy--workflow)
- [Summary of All 7 Graphs](#-summary-of-all-7-graphs)
- [Method Comparison Matrix](#-method-comparison-matrix)
- [Global vs. Local Explainability](#-global-vs-local-explainability)
- [Recommended Learning Path](#-recommended-learning-path)
- [Prerequisites & Environment Setup](#-prerequisites--environment-setup)
- [Official Documentation & Further Reading](#-official-documentation--further-reading)

---

## 🎯 Overview

High-performing machine learning models—such as Gradient Boosted Trees, Random Forests, and Deep Neural Networks—often act as **black boxes**. While accuracy, AUC, or RMSE tell you *how well* a model performs, they do not explain *why* a prediction was made, *which* features drive performance, or *whether* the model relies on spurious correlations.

**Category 07: Feature Importance & Explainability** covers the 7 essential visualizations used in modern Explainable AI (XAI) to:

- Rank the most influential predictors globally across a dataset.
- Diagnose **high-cardinality bias** and **correlated feature distortion** in tree-based importance.
- Quantify both **magnitude and direction** of feature effects using Shapley values.
- Inspect **nonlinear relationships** and **feature interactions** across the input space.
- Detect **heterogeneous subgroups** hidden behind population averages.
- Explain **individual predictions** for stakeholders, regulators, and debugging.

---

## 🗺️ Navigation Table

| # | Visualization | Scope | Model Agnostic? | Key Question Answered | Documentation | Notebook |
|---|---|---|---|---|---|---|
| **01** | **Feature Importance Plot (MDI / Gain)** | Global | No (Tree / Linear) | Which features did the model split on most effectively during training? | [README](01_Feature_Importance_Plot/README.md) · [Theory](01_Feature_Importance_Plot/theory.md) · [Interpretation](01_Feature_Importance_Plot/interpretation.md) | [`feature_importance_plot.ipynb`](01_Feature_Importance_Plot/feature_importance_plot.ipynb) |
| **02** | **Permutation Importance** | Global | Yes | How much does validation score drop when a feature is randomly shuffled? | [README](02_Permutation_Importance/README.md) · [Theory](02_Permutation_Importance/theory.md) · [Interpretation](02_Permutation_Importance/interpretation.md) | [`permutation_importance.ipynb`](02_Permutation_Importance/permutation_importance.ipynb) |
| **03** | **SHAP Summary Plot** | Global + Local | Yes (Tree/Kernel/Deep) | Which features matter most, and do high/low values push predictions up or down? | [README](03_SHAP_Summary_Plot/README.md) · [Theory](03_SHAP_Summary_Plot/theory.md) · [Interpretation](03_SHAP_Summary_Plot/interpretation.md) | [`shap_summary_plot.ipynb`](03_SHAP_Summary_Plot/shap_summary_plot.ipynb) |
| **04** | **SHAP Dependence Plot** | Global + Interaction | Yes | How does a feature's exact value change its SHAP contribution, and how does it interact with another feature? | [README](04_SHAP_Dependence_Plot/README.md) · [Theory](04_SHAP_Dependence_Plot/theory.md) · [Interpretation](04_SHAP_Dependence_Plot/interpretation.md) | [`shap_dependence_plot.ipynb`](04_SHAP_Dependence_Plot/shap_dependence_plot.ipynb) |
| **05** | **Partial Dependence Plot (PDP)** | Global | Yes | On average, how does the model's prediction change as one (or two) features vary? | [README](05_Partial_Dependence_Plot/README.md) · [Theory](05_Partial_Dependence_Plot/theory.md) · [Interpretation](05_Partial_Dependence_Plot/interpretation.md) | [`partial_dependence_plot.ipynb`](05_Partial_Dependence_Plot/partial_dependence_plot.ipynb) |
| **06** | **ICE Plot** | Local + Global | Yes | Do individual instances follow the same average trend, or do heterogeneous subgroups diverge? | [README](06_ICE_Plot/README.md) · [Theory](06_ICE_Plot/theory.md) · [Interpretation](06_ICE_Plot/interpretation.md) | [`ice_plot.ipynb`](06_ICE_Plot/ice_plot.ipynb) |
| **07** | **LIME Explanation Visualization** | Local | Yes | Which features locally push *this specific prediction* toward or away from a class/value? | [README](07_LIME_Explanation_Visualization/README.md) · [Theory](07_LIME_Explanation_Visualization/theory.md) · [Interpretation](07_LIME_Explanation_Visualization/interpretation.md) | [`lime_explanation_visualization.ipynb`](07_LIME_Explanation_Visualization/lime_explanation_visualization.ipynb) |

---

## 🧭 Explainability Taxonomy & Workflow

```mermaid
flowchart TD
    A["Trained ML Model"] --> B{"What do you need to explain?"}
    B -->|"Overall model behavior (Global)"| C{"Model Type?"}
    B -->|"One specific prediction (Local)"| D["Local Explainability"]
    B -->|"Relationship & Interactions"| E["Marginal & Effect Plots"]

    C -->|"Tree-based (fast screening)"| F["01 Feature Importance (MDI)"]
    C -->|"Any model (validation-based)"| G["02 Permutation Importance"]
    C -->|"Magnitude + Direction"| H["03 SHAP Summary Plot"]

    E -->|"Exact feature effect + interaction"| I["04 SHAP Dependence Plot"]
    E -->|"Average marginal effect"| J["05 Partial Dependence Plot (PDP)"]
    E -->|"Individual heterogeneity"| K["06 ICE Plot (Centered / Uncentered)"]

    D -->|"Surrogate linear approximation"| L["07 LIME Explanation Visualization"]
    D -->|"Game-theoretic exact attribution"| H

    style A fill:#1e293b,color:#fff,stroke:#475569
    style F fill:#dbeafe,color:#1e3a8a,stroke:#3b82f6
    style G fill:#dcfce7,color:#14532d,stroke:#22c55e
    style H fill:#fef3c7,color:#78350f,stroke:#f59e0b
    style I fill:#fde68a,color:#78350f,stroke:#d97706
    style J fill:#e0e7ff,color:#312e81,stroke:#6366f1
    style K fill:#f3e8ff,color:#581c87,stroke:#a855f7
    style L fill:#fee2e2,color:#7f1d1d,stroke:#ef4444
```

---

## 📊 Summary of All 7 Graphs

### 01. Feature Importance Plot
Horizontal bar chart ranking features by **Mean Decrease in Impurity (MDI)**, split **gain**, or linear coefficient magnitude. Extremely fast to compute for tree ensembles, but biased toward continuous/high-cardinality features and computed on training data.

### 02. Permutation Importance
Box- or bar-plot showing the drop in a chosen validation metric (e.g., $R^2$, ROC-AUC, Log-Loss) when each feature column is randomly shuffled across multiple repeats. Model-agnostic and directly reflects **generalization utility**, though correlated features can dilute each other's scores.

### 03. SHAP Summary Plot (Beeswarm & Bar)
Combines feature importance ranking with local effect distribution. Each dot represents one sample's **Shapley value** ($\phi_j$) colored by its raw feature value—revealing **magnitude, direction, nonlinearity, and outlier impact** in a single chart.

### 04. SHAP Dependence Plot
Scatter plot of a single feature's raw value ($x_j$) on the x-axis against its SHAP value ($\phi_j$) on the y-axis, automatically colored by the strongest interacting feature ($x_k$). Essential for uncovering **nonlinear thresholds** and **vertical dispersion driven by interactions**.

### 05. Partial Dependence Plot (PDP)
Line plot (1D) or contour/heatmap (2D) displaying the **average predicted outcome** as one or two features vary over a grid while marginalizing over all other features. Clean and intuitive, but assumes feature independence and can hide opposing individual effects.

### 06. ICE Plot (Individual Conditional Expectation)
Plots one curve per observation alongside the average **PDP** line. By disaggregating the average, ICE exposes **heterogeneous subgroups**, **crossing curves**, and **interaction effects** that a PDP averages away. **Centered ICE (c-ICE)** aligns all curves at a baseline to highlight slope differences.

### 07. LIME Explanation Visualization
Horizontal diverging bar chart showing the weights of a **local interpretable surrogate model** (typically Ridge regression) trained on perturbed neighbors around a single instance. Works on tabular, text, and image models, though explanations can vary across random seeds and kernel width settings.

---

## ⚖️ Method Comparison Matrix

| Criterion | MDI (01) | Permutation (02) | SHAP Summary (03) | SHAP Dependence (04) | PDP (05) | ICE (06) | LIME (07) |
|---|---|---|---|---|---|---|---|
| **Global vs. Local** | Global | Global | Both | Both | Global | Local + Global | Local |
| **Model-Agnostic** | No | Yes | Yes* | Yes* | Yes | Yes | Yes |
| **Shows Direction (+ / -)** | No | No | Yes | Yes | Yes | Yes | Yes |
| **Shows Interactions** | No | No | Indirect | Yes (color) | 2D only | Yes (diverging) | No |
| **High-Cardinality Bias** | High | Low | Low (TreeSHAP) | Low | Low | Low | Low |
| **Correlated Feature Sensitivity** | High | High | Moderate† | Moderate† | High | High | Moderate |
| **Compute Cost** | Very Fast | Moderate | Fast (Tree) / Slow (Kernel) | Fast (Tree) / Slow (Kernel) | Fast–Moderate | Moderate | Moderate |
| **Uses Held-Out Data?** | No (Train) | Yes (Val/Test) | Optional (Yes best) | Optional (Yes best) | Optional | Optional | Single Instance |

> *\*`TreeExplainer` is exact and fast for tree ensembles; `KernelExplainer` is model-agnostic but slower.*
> *†Depends on whether interventional or path-dependent (conditional) background distribution is used.*

---

## 🌐 Global vs. Local Explainability

| Dimension | Global Explanations | Local Explanations |
|---|---|---|
| **Goal** | Describe overall model behavior across the dataset | Explain why a single prediction was produced |
| **Audience** | ML engineers, data scientists, auditors, leadership | End users, clinicians, loan officers, compliance reviewers |
| **Primary Charts** | MDI, Permutation Importance, SHAP Summary, PDP | LIME, single-row SHAP values, individual ICE curve |
| **Key Risk** | Masking subgroup biases (Simpson's Paradox) | Over-generalizing from one noisy instance |

---

## 🛣️ Recommended Learning Path

1. **Start with Global Screening:** `01_Feature_Importance_Plot` → understand fast tree-based splits and their pitfalls.
2. **Validate Honestly:** `02_Permutation_Importance` → measure true out-of-sample predictive utility.
3. **Add Direction & Game Theory:** `03_SHAP_Summary_Plot` → combine global ranking with per-sample impact direction.
4. **Inspect Nonlinearity & Interactions:** `04_SHAP_Dependence_Plot` → zoom into individual features and interaction pairs.
5. **Visualize Marginal Effects:** `05_Partial_Dependence_Plot` → communicate average effect curves to stakeholders.
6. **Uncover Hidden Subgroups:** `06_ICE_Plot` → verify whether the PDP average hides diverging individual responses.
7. **Explain Single Decisions:** `07_LIME_Explanation_Visualization` → generate local surrogate explanations for individual instances.

---

## 🛠️ Prerequisites & Environment Setup

Core examples run with standard scientific Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

Optional packages for native SHAP and LIME explanations:

```bash
pip install shap lime
```

> **Note on Bundled Assets:** For `03_SHAP_Summary_Plot`, `04_SHAP_Dependence_Plot`, and `07_LIME_Explanation_Visualization`, the bundled PNG assets illustrate the canonical layout of these explanations, and every guide includes both complete official `shap`/`lime` code and a clear note on installing those packages.

---

## 📚 Official Documentation & Further Reading

- [Scikit-learn Inspection Module (`sklearn.inspection`)](https://scikit-learn.org/stable/inspection.html)
- [SHAP Documentation (Lundberg & Lee)](https://shap.readthedocs.io/en/latest/)
- [LIME Repository & Documentation (Ribeiro et al.)](https://github.com/marcotcr/lime)
- [Interpretable Machine Learning — Christoph Molnar (Free Online Book)](https://christophm.github.io/interpretable-ml-book/)
- [Google PAIR — What-If Tool & Explainability Guide](https://pair.withgoogle.com/learnability/)
