# 📦 Requirements & Environment Setup

This file lists all core and optional Python packages needed to execute the scripts, Jupyter notebooks, and visualization examples inside `ML_Visualization/`.

---

## 1. ✅ Core Dependencies (Required)

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter nbformat
```

| Package | Recommended Version | Purpose |
| :--- | :--- | :--- |
| `python` | `>= 3.9` | Core runtime |
| `numpy` | `>= 1.24` | Vectorized math & arrays |
| `pandas` | `>= 2.0` | DataFrames & EDA |
| `matplotlib` | `>= 3.7` | Base plotting engine |
| `seaborn` | `>= 0.12` | Statistical visualizations |
| `scikit-learn` | `>= 1.3` | ML models, metrics, displays, PCA, t-SNE, PDP/ICE |
| `scipy` | `>= 1.10` | Statistical tests, Q-Q plots, hierarchical linkage |
| `jupyter` | `>= 1.0` | Running `.ipynb` notebooks |

---

## 2. 🧩 Optional Dependencies (Explainability & Manifold Learning)

Some specialized graphs in Categories 06 and 07 use optional ecosystem libraries:

```bash
pip install umap-learn shap lime
```

| Package | Used In | Notes |
| :--- | :--- | :--- |
| `umap-learn` | `06_Dimensionality_Reduction/06_UMAP_Visualization` | Fast nonlinear manifold projection |
| `shap` | `07_Feature_Importance_and_Explainability/03_SHAP_Summary_Plot`, `04_SHAP_Dependence_Plot` | Game-theoretic local & global explanations |
| `lime` | `07_Feature_Importance_and_Explainability/07_LIME_Explanation_Visualization` | Local surrogate linear explanations |

---

## 3. 🖼️ Pre-Generated Assets

All 52 graph images in [`assets/`](./assets/) are pre-generated using `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, and `scipy` so every Markdown file renders cleanly even before installing optional packages.

---

## 4. 🩺 Troubleshooting

- **ModuleNotFoundError: No module named 'umap'**: Run `pip install umap-learn` (note the package name is `umap-learn`, while the import is `import umap`).
- **Plots do not appear in Jupyter**: Add `%matplotlib inline` in the first cell.
- **High-DPI blurriness**: Set `plt.rcParams["figure.dpi"] = 130` or save with `dpi=300`.
