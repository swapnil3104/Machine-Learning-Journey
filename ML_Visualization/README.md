# 📊 ML Visualization — Complete Guide to Machine Learning Graphs

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4C72B0?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Total Graphs](https://img.shields.io/badge/Graphs_Documented-52-00C853?style=for-the-badge)

**A comprehensive, beginner-friendly yet technically rigorous visual reference covering 52 essential graphs across Exploratory Data Analysis, Classification, Regression, Model Optimization, Clustering, Dimensionality Reduction, and Explainable AI.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Purpose & Scope](#1--purpose--scope)
- [2. 🗺️ ML Visualization Learning Roadmap](#2-️-ml-visualization-learning-roadmap)
- [3. 📚 Complete Category Navigation Table](#3--complete-category-navigation-table)
- [4. 📂 Quick Reference Documents](#4--quick-reference-documents)
- [5. 🧱 What Every Sub-Topic Includes](#5--what-every-sub-topic-includes)
- [6. ⚡ Quick Start](#6--quick-start)
- [7. 🔗 Official Documentation](#7--official-documentation)

---

## 1. 🎯 Purpose & Scope

No single metric or chart proves that a machine learning model is good. Sound ML engineering requires inspecting **data distributions**, **error geometry**, **generalization dynamics**, **cluster structure**, **latent manifolds**, and **feature attributions** side by side.

This module provides:
- **52 dedicated graph guides** organized into **7 core ML categories**.
- **208 structured sub-topic files** (`README.md`, `theory.md`, `interpretation.md`, and runnable `.ipynb` notebooks).
- **52 generated PNG figures** stored in [`assets/`](./assets/) and embedded directly in the notes.
- **Clear separation** between statistical interpretation and ML-specific interpretation.
- **LaTeX formulas** formatted with `$$...$$`, Mermaid diagrams, comparison tables, debugging tips, interview Q&A, and official documentation links.

---

## 2. 🗺️ ML Visualization Learning Roadmap

```mermaid
flowchart LR
    A["01 Data Exploration\n(12 Graphs)"] --> B["02 Classification\n(8 Graphs)"]
    A --> C["03 Regression\n(6 Graphs)"]
    B --> D["04 Training & Optimization\n(7 Graphs)"]
    C --> D
    A --> E["05 Clustering\n(6 Graphs)"]
    E --> F["06 Dimensionality Reduction\n(6 Graphs)"]
    D --> G["07 Feature Importance & XAI\n(7 Graphs)"]
    F --> G
```

---

## 3. 📚 Complete Category Navigation Table

| # | Category | Graphs | Focus Area | Folder Guide |
| :-: | :--- | :-: | :--- | :-: |
| **01** | **Data Exploration** | 12 | Distributions, skewness, outliers, relationships, correlations, normality | [📖 Open](./01_Data_Exploration/README.md) |
| **02** | **Classification** | 8 | Error types, thresholds, imbalanced data, probability calibration, business lift | [📖 Open](./02_Classification/README.md) |
| **03** | **Regression** | 6 | Goodness of fit, residual diagnostics, heteroscedasticity, error tails | [📖 Open](./03_Regression/README.md) |
| **04** | **Model Training & Optimization** | 7 | Bias-variance, overfitting, sample size, hyperparameter search, convergence | [📖 Open](./04_Model_Training_and_Optimization/README.md) |
| **05** | **Clustering** | 6 | Cluster geometry, choosing $k$, cohesion/separation, hierarchies | [📖 Open](./05_Clustering/README.md) |
| **06** | **Dimensionality Reduction** | 6 | Variance retention, linear vs nonlinear embeddings, manifold structure | [📖 Open](./06_Dimensionality_Reduction/README.md) |
| **07** | **Feature Importance & Explainability** | 7 | Global & local attribution, interactions, marginal effects, stakeholder trust | [📖 Open](./07_Feature_Importance_and_Explainability/README.md) |

---

## 4. 📂 Quick Reference Documents

| File | Description |
| :--- | :--- |
| [`INDEX.md`](./INDEX.md) | Complete alphabetical & categorical index of all 52 graphs with direct links |
| [`GRAPH_SELECTION_GUIDE.md`](./GRAPH_SELECTION_GUIDE.md) | Decision trees and task-to-graph lookup tables for choosing the right plot |
| [`ML_VISUALIZATION_CHEATSHEET.md`](./ML_VISUALIZATION_CHEATSHEET.md) | One-page summary of formulas, Python calls, and good vs bad visual patterns |
| [`REQUIREMENTS.md`](./REQUIREMENTS.md) | Environment setup, package versions, optional XAI/manifold libraries, troubleshooting |
| [`INTERACTIVE_SIMULATIONS.md`](./INTERACTIVE_SIMULATIONS.md) | Curated guide to the top 5 interactive websites for ML graph simulations |
| [`assets/`](./assets/) | All 52 high-resolution generated PNG graphs |

---

## 5. 🧱 What Every Sub-Topic Includes

Every sub-topic folder (for example, [`01_Data_Exploration/01_Histogram/`](./01_Data_Exploration/01_Histogram/)) contains four synchronized files:

| File | Contents |
| :--- | :--- |
| `README.md` | Complete 19-point learning resource with TOC, embedded graph image, Mermaid diagram, tables, formulas, Python & Scikit-learn code, real-world use cases, interview Q&A, Quick Revision, and official docs |
| `theory.md` | Formal definitions, mathematical derivations (`$$...$$`), statistical vs ML interpretation, assumptions, advantages & limitations |
| `interpretation.md` | Step-by-step reading workflow, pattern catalog, good vs bad patterns, common mistakes & debugging tips, cross-references |
| `<graph>.ipynb` | Executable Jupyter Notebook with sample data, NumPy/Pandas/Matplotlib/Seaborn/Scikit-learn code, and interpretation notes |

---

## 6. ⚡ Quick Start

```bash
# Install core libraries
pip install -r ML_Visualization/REQUIREMENTS.md
# (or see REQUIREMENTS.md for the exact pip command)

# Launch Jupyter Notebook
jupyter notebook ML_Visualization/
```

---

## 7. 🔗 Official Documentation

- [Matplotlib Documentation](https://matplotlib.org/stable/index.html)
- [Seaborn User Guide](https://seaborn.pydata.org/tutorial.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas User Guide](https://pandas.pydata.org/docs/user_guide/index.html)
- [SciPy Stats Reference](https://docs.scipy.org/doc/scipy/reference/stats.html)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [SHAP Documentation](https://shap.readthedocs.io/en/latest/)
- [LIME Documentation](https://lime-ml.readthedocs.io/en/latest/)
- [UMAP-learn Documentation](https://umap-learn.readthedocs.io/en/latest/)

---

<div align="center">
  <b><a href="../README.md">⬅️ Back to Main Repository README</a></b>
</div>
