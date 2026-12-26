# 🔵 Scatter Plot — Bivariate Relationships & Patterns

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graph](https://img.shields.io/badge/Graph-05_%2F_52-00C853?style=for-the-badge)
![Type](https://img.shields.io/badge/Variable-Two_Numeric_(%2B_Hue%2FSize)-F7931E?style=for-the-badge)

**Map every observation onto two continuous axes to reveal linear or nonlinear relationships, clusters, heteroscedasticity, and high-leverage outliers.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Overview & Visual Example](#1--overview--visual-example)
- [2. 🗺️ Scatter Pattern to ML Model Decision Flow](#2-️-scatter-pattern-to-ml-model-decision-flow)
- [3. 📐 Core Formulas](#3--core-formulas)
- [4. 📊 Quick Summary Table](#4--quick-summary-table)
- [5. 🐍 Complete Executable Python Code](#5--complete-executable-python-code)
- [6. 🌍 Real-World ML Use Cases](#6--real-world-ml-use-cases)
- [7. 💡 Interview Questions & Answers](#7--interview-questions--answers)
- [8. ⚡ Quick Revision](#8--quick-revision)
- [9. 🔗 Cross-References & Official Docs](#9--cross-references--official-docs)

---

## 1. 🎯 Overview & Visual Example

A **Scatter Plot** draws one dot per observation at coordinates $(x_i, y_i)$ in the Cartesian plane. It is the single most fundamental chart for inspecting **joint relationships** between two numeric variables—and by mapping **color (`hue`)** and **marker size (`size`)**, it can encode up to four dimensions simultaneously.

![Scatter Plot](../../assets/05_scatter_plot.png)

> Deep dives in this folder:
> - [`theory.md`](./theory.md) — Pearson correlation, Anscombe's Quartet, leverage vs. influence, overplotting.
> - [`interpretation.md`](./interpretation.md) — Reading curves, fan shapes, clusters, saturation walls.
> - [`scatter_plot.ipynb`](./scatter_plot.ipynb) — Runnable notebook with California Housing & Anscombe's Quartet.

---

## 2. 🗺️ Scatter Pattern to ML Model Decision Flow

```mermaid
flowchart LR
    A["Scatter Plot (X vs Y)"] --> B{"Observed Geometry?"}
    B -->|"Tight Linear Band"| C["Linear / Ridge / Lasso\nHigh Pearson r"]
    B -->|"Curved / U-Shape"| D["Polynomial Features\nSplines / Trees / MLP"]
    B -->|"Fan Shape (Growing Spread)"| E["Heteroscedasticity!\nlog(Y) or Weighted Loss"]
    B -->|"Distinct Islands"| F["Cluster Structure\nK-Means / GMM / Segment"]
    B -->|"Isolated Far Points"| G["High-Leverage Outliers\nAudit / Robust Regression"]
```

---

## 3. 📐 Core Formulas

Pearson correlation coefficient $r$ quantifies the **linear** strength of a scatter cloud:

$$r = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, 1]$$

The **ordinary least squares (OLS) trend line** summarizes linear direction:

$$\hat{y} = \beta_0 + \beta_1 x, \qquad \beta_1 = r \cdot \frac{s_y}{s_x}, \qquad \beta_0 = \bar{y} - \beta_1 \bar{x}$$

---

## 4. 📊 Quick Summary Table

| Attribute | Details |
| :--- | :--- |
| **Data Type** | 2 continuous numeric variables (+ optional categorical `hue`, numeric `size`) |
| **X-Axis** | Independent / predictor feature $X$ |
| **Y-Axis** | Dependent / target feature $Y$ (or second feature) |
| **Primary Insights** | Direction, strength, linearity vs. curvature, variance constancy, clusters, outliers |
| **Overplotting Fix** | Lower `alpha`, smaller `s`, random sampling, `hexbin`, or 2D KDE contour |
| **Best Companions** | [Pair Plot](../06_Pair_Plot/README.md), [Regression Line Plot](../../03_Regression/06_Regression_Line_Plot/README.md), [Residual Plot](../../03_Regression/02_Residual_Plot/README.md) |

---

## 5. 🐍 Complete Executable Python Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

sns.set_theme(style="whitegrid")
df = fetch_california_housing(as_frame=True).frame
sample = df.sample(2000, random_state=42)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Panel 1: Feature vs target with transparency & hue
sc = axes[0].scatter(
    sample["MedInc"], sample["MedHouseVal"],
    c=sample["HouseAge"], cmap="viridis", alpha=0.5, s=22, edgecolors="none",
)
plt.colorbar(sc, ax=axes[0], label="House Age (years)")
axes[0].axhline(5.0, color="#E63946", linestyle="--", label="Target cap = 5.0")
axes[0].set_xlabel("Median Income (10k USD)")
axes[0].set_ylabel("Median House Value (100k USD)")
axes[0].set_title("MedInc vs. MedHouseVal (Colored by Age)")
axes[0].legend()

# Panel 2: Geographic scatter (Latitude vs Longitude)
sc2 = axes[1].scatter(
    sample["Longitude"], sample["Latitude"],
    c=sample["MedHouseVal"], cmap="plasma", alpha=0.55, s=20, edgecolors="none",
)
plt.colorbar(sc2, ax=axes[1], label="MedHouseVal (100k USD)")
axes[1].set_xlabel("Longitude")
axes[1].set_ylabel("Latitude")
axes[1].set_title("Spatial Distribution of California House Values")

plt.tight_layout()
plt.show()
```

---

## 6. 🌍 Real-World ML Use Cases

- **Feature vs. Target Screening:** Checking whether a predictor relates linearly or non-linearly to a regression target before picking linear vs. tree models.
- **Spatial / Geographic EDA:** Plotting `Longitude` vs. `Latitude` colored by target value reveals coastal/urban premiums instantly.
- **Collinearity Visual Check:** Confirming whether two correlated features form a tight line ($r > 0.9$).
- **Anscombe Sanity Check:** Never trust a single correlation number $r$ without looking at the scatter plot.

---

## 7. 💡 Interview Questions & Answers

**Q1. Can two variables have a Pearson correlation of $r = 0$ yet a perfect deterministic relationship?**
> **Yes.** A symmetric U-shaped parabola $y = x^2$ centered at $x = 0$ has $r = 0$ because positive and negative linear slopes cancel out. A scatter plot catches this immediately.

**Q2. How do you solve severe overplotting when you have 100,000+ rows?**
> Use low opacity (`alpha=0.05–0.2`), smaller point size, random subsampling for quick EDA, or switch to a **hexbin plot** (`plt.hexbin`) / **2D histogram / 2D KDE contour**.

---

## 8. ⚡ Quick Revision

- **Linearity Check:** Always plot before trusting Pearson $r$.
- **Fan Shape = Heteroscedasticity:** Variance grows with $x$ → try `log(y)`.
- **High-Leverage Point:** Far on the X-axis → can single-handedly tilt an OLS regression line.
- **Big Data Fix:** `alpha`, `hexbin`, or `sns.histplot(x, y)`.

---

## 9. 🔗 Cross-References & Official Docs

- **Related EDA Graphs:** [Pair Plot](../06_Pair_Plot/README.md) • [Correlation Heatmap](../07_Correlation_Heatmap/README.md)
- **Downstream Diagnostics:** [Regression Line Plot](../../03_Regression/06_Regression_Line_Plot/README.md) • [Actual vs. Predicted](../../03_Regression/01_Actual_vs_Predicted/README.md) • [Residual Plot](../../03_Regression/02_Residual_Plot/README.md)
- **Official Docs:** [Seaborn `scatterplot`](https://seaborn.pydata.org/generated/seaborn.scatterplot.html) • [Matplotlib `scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)
