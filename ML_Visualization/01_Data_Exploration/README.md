# 📊 01. Data Exploration — Exploratory Data Analysis Visualizations

<div align="center">

![Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
![Graphs](https://img.shields.io/badge/Graphs-12-00C853?style=for-the-badge)
![Files](https://img.shields.io/badge/Sub--Topic_Files-48-F7931E?style=for-the-badge)
![Stack](https://img.shields.io/badge/Stack-Matplotlib_%7C_Seaborn_%7C_SciPy_%7C_Sklearn-4C72B0?style=for-the-badge)

**Understand distributions, skewness, outliers, relationships, multicollinearity, class balance, temporal trends, and normality before training a single machine learning model.**

</div>

---

## 📑 Table of Contents

- [1. 🎯 Why Data Exploration Visualizations Matter](#1--why-data-exploration-visualizations-matter)
- [2. 🗺️ EDA Visualization Workflow](#2-️-eda-visualization-workflow)
- [3. 📚 Complete Navigation Table (12 Graphs)](#3--complete-navigation-table-12-graphs)
- [4. 🧠 Quick Decision Matrix](#4--quick-decision-matrix)
- [5. 🔎 Summary of All 12 Graphs](#5--summary-of-all-12-graphs)
- [6. 🔗 Related Categories & Official Docs](#6--related-categories--official-docs)

---

## 1. 🎯 Why Data Exploration Visualizations Matter

Garbage in, garbage out is the first law of machine learning. Summary statistics alone—such as mean, variance, and correlation—can hide bimodal peaks, severe skewness, nonlinear curves, data-entry outliers, and class imbalance (famously illustrated by *Anscombe's Quartet* and the *Datasaurus Dozen*).

Visual exploratory data analysis (EDA) helps you answer four foundational ML questions before modeling:

1. **What does each feature look like?** (Distribution shape, spread, skewness, kurtosis, multimodality, missing/zero-inflated spikes.)
2. **Are there anomalies or group differences?** (Outliers, measurement errors, shifted training vs. test distributions, target separation.)
3. **How do features relate to each other and to the target?** (Linear vs. nonlinear relationships, multicollinearity, interaction hints.)
4. **Do statistical assumptions hold?** (Normality, homoscedasticity, balanced classes, stationary trends.)

---

## 2. 🗺️ EDA Visualization Workflow

```mermaid
flowchart TD
    A["Raw Dataset"] --> B{"Variable Type?"}
    B -->|"Single Numeric"| C["Distribution Check\nHistogram • KDE • ECDF • Q-Q"]
    B -->|"Numeric + Group / Outliers"| D["Spread & Anomaly Check\nBox Plot • Violin Plot"]
    B -->|"Single Categorical"| E["Balance Check\nCount Plot"]
    B -->|"Category + Metric"| F["Group Comparison\nBar Chart"]
    B -->|"Two+ Numeric"| G["Relationship & Collinearity\nScatter • Pair Plot • Corr Heatmap"]
    B -->|"Ordered / Time Series"| H["Trend & Drift Check\nLine Plot"]
    C --> I["Preprocessing & Feature Engineering\nLog/Power Transform • Scaling • Imputation"]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J["Modeling Categories\n02 Classification • 03 Regression • 05 Clustering"]
```

---

## 3. 📚 Complete Navigation Table (12 Graphs)

| # | Graph | Folder Guide | Theory | Interpretation | Notebook | Image |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| **01** | **Histogram** | [README](./01_Histogram/README.md) | [Theory](./01_Histogram/theory.md) | [Interpret](./01_Histogram/interpretation.md) | [Notebook](./01_Histogram/histogram.ipynb) | [`01_histogram.png`](../assets/01_histogram.png) |
| **02** | **KDE Plot** | [README](./02_KDE_Plot/README.md) | [Theory](./02_KDE_Plot/theory.md) | [Interpret](./02_KDE_Plot/interpretation.md) | [Notebook](./02_KDE_Plot/kde_plot.ipynb) | [`02_kde_plot.png`](../assets/02_kde_plot.png) |
| **03** | **Box Plot** | [README](./03_Box_Plot/README.md) | [Theory](./03_Box_Plot/theory.md) | [Interpret](./03_Box_Plot/interpretation.md) | [Notebook](./03_Box_Plot/box_plot.ipynb) | [`03_box_plot.png`](../assets/03_box_plot.png) |
| **04** | **Violin Plot** | [README](./04_Violin_Plot/README.md) | [Theory](./04_Violin_Plot/theory.md) | [Interpret](./04_Violin_Plot/interpretation.md) | [Notebook](./04_Violin_Plot/violin_plot.ipynb) | [`04_violin_plot.png`](../assets/04_violin_plot.png) |
| **05** | **Scatter Plot** | [README](./05_Scatter_Plot/README.md) | [Theory](./05_Scatter_Plot/theory.md) | [Interpret](./05_Scatter_Plot/interpretation.md) | [Notebook](./05_Scatter_Plot/scatter_plot.ipynb) | [`05_scatter_plot.png`](../assets/05_scatter_plot.png) |
| **06** | **Pair Plot** | [README](./06_Pair_Plot/README.md) | [Theory](./06_Pair_Plot/theory.md) | [Interpret](./06_Pair_Plot/interpretation.md) | [Notebook](./06_Pair_Plot/pair_plot.ipynb) | [`06_pair_plot.png`](../assets/06_pair_plot.png) |
| **07** | **Correlation Heatmap** | [README](./07_Correlation_Heatmap/README.md) | [Theory](./07_Correlation_Heatmap/theory.md) | [Interpret](./07_Correlation_Heatmap/interpretation.md) | [Notebook](./07_Correlation_Heatmap/correlation_heatmap.ipynb) | [`07_correlation_heatmap.png`](../assets/07_correlation_heatmap.png) |
| **08** | **Count Plot** | [README](./08_Count_Plot/README.md) | [Theory](./08_Count_Plot/theory.md) | [Interpret](./08_Count_Plot/interpretation.md) | [Notebook](./08_Count_Plot/count_plot.ipynb) | [`08_count_plot.png`](../assets/08_count_plot.png) |
| **09** | **Bar Chart** | [README](./09_Bar_Chart/README.md) | [Theory](./09_Bar_Chart/theory.md) | [Interpret](./09_Bar_Chart/interpretation.md) | [Notebook](./09_Bar_Chart/bar_chart.ipynb) | [`09_bar_chart.png`](../assets/09_bar_chart.png) |
| **10** | **Line Plot** | [README](./10_Line_Plot/README.md) | [Theory](./10_Line_Plot/theory.md) | [Interpret](./10_Line_Plot/interpretation.md) | [Notebook](./10_Line_Plot/line_plot.ipynb) | [`10_line_plot.png`](../assets/10_line_plot.png) |
| **11** | **ECDF Plot** | [README](./11_ECDF_Plot/README.md) | [Theory](./11_ECDF_Plot/theory.md) | [Interpret](./11_ECDF_Plot/interpretation.md) | [Notebook](./11_ECDF_Plot/ecdf_plot.ipynb) | [`11_ecdf_plot.png`](../assets/11_ecdf_plot.png) |
| **12** | **Q-Q Plot** | [README](./12_QQ_Plot/README.md) | [Theory](./12_QQ_Plot/theory.md) | [Interpret](./12_QQ_Plot/interpretation.md) | [Notebook](./12_QQ_Plot/qq_plot.ipynb) | [`12_qq_plot.png`](../assets/12_qq_plot.png) |

---

## 4. 🧠 Quick Decision Matrix

| Analytical Question | Best Primary Graph | Good Companion Graph | Key ML Decision Unlocked |
| :--- | :--- | :--- | :--- |
| What is the shape and skewness of a feature? | **Histogram** | **KDE Plot**, **ECDF Plot** | Choose `StandardScaler`, `RobustScaler`, or `log1p`/Box-Cox |
| Are there multiple hidden subpopulations (modes)? | **KDE Plot** | **Violin Plot** | Engineer mixture/cluster indicators or split segments |
| Which features have extreme outliers? | **Box Plot** | **Histogram** | Cap/winsorize, remove data errors, or use tree-based models |
| How do distributions differ across classes? | **Violin Plot** | **Box Plot** | Assess discriminative signal of numeric features |
| Is the relationship linear, curved, or heteroscedastic? | **Scatter Plot** | **Pair Plot** | Add polynomial terms, interactions, or nonlinear models |
| Which feature pairs separate classes best? | **Pair Plot** | **Correlation Heatmap** | Feature selection & early separability intuition |
| Which features are redundant (multicollinear)? | **Correlation Heatmap** | **Pair Plot** | Drop/combine features, apply Ridge/Lasso or PCA |
| Is my classification target imbalanced? | **Count Plot** | **Bar Chart** | Stratified split, class weights, SMOTE, PR-AUC metric |
| How do aggregated metrics compare by category? | **Bar Chart** | **Count Plot** | Group-level EDA, baseline model & feature comparisons |
| How does a value evolve over time or steps? | **Line Plot** | **ECDF Plot** | Detect seasonality, trend, drift, lag feature windows |
| What exact percentile is a threshold or value? | **ECDF Plot** | **Histogram** | Bin-free drift detection (KS test) & threshold setting |
| Does this feature/residual follow a Normal distribution? | **Q-Q Plot** | **KDE Plot**, **ECDF Plot** | Validate linear/Gaussian model assumptions & tail behavior |

---

## 5. 🔎 Summary of All 12 Graphs

1. **[Histogram](./01_Histogram/README.md)** — Partitions continuous data into contiguous bins to expose frequency, skewness, kurtosis, gaps, and outliers.
2. **[KDE Plot](./02_KDE_Plot/README.md)** — Smooth, non-parametric probability density estimate using kernel functions and bandwidth $h$; ideal for comparing overlaid class densities.
3. **[Box Plot](./03_Box_Plot/README.md)** — Compact five-number summary ($Q_1$, Median, $Q_3$, whiskers, outliers) based on the interquartile range ($\mathrm{IQR} = Q_3 - Q_1$).
4. **[Violin Plot](./04_Violin_Plot/README.md)** — Combines the quartile structure of a box plot with a mirrored KDE density profile so bimodality is never hidden.
5. **[Scatter Plot](./05_Scatter_Plot/README.md)** — Plots individual observations across two continuous axes to reveal correlation, curvature, clusters, heteroscedasticity, and leverage points.
6. **[Pair Plot](./06_Pair_Plot/README.md)** — Matrix of pairwise scatter plots (off-diagonal) and univariate distributions (diagonal), colored by class or target group.
7. **[Correlation Heatmap](./07_Correlation_Heatmap/README.md)** — Color-encoded matrix of Pearson, Spearman, or Kendall correlation coefficients for rapid multicollinearity and target-signal screening.
8. **[Count Plot](./08_Count_Plot/README.md)** — Frequency bar chart specifically for discrete/categorical variables; essential for detecting target class imbalance and rare categories.
9. **[Bar Chart](./09_Bar_Chart/README.md)** — Compares an aggregated numeric statistic (mean, median, sum, rate, model score) across categories, often with confidence intervals.
10. **[Line Plot](./10_Line_Plot/README.md)** — Connects ordered observations (time, sequence index, epoch, threshold) to reveal trends, cycles, seasonality, and distribution drift.
11. **[ECDF Plot](./11_ECDF_Plot/README.md)** — Exact, bin-free cumulative step function $\hat{F}_n(x)$ that makes percentiles, medians, and Kolmogorov-Smirnov gaps unambiguous.
12. **[Q-Q Plot](./12_QQ_Plot/README.md)** — Plots sample quantiles against theoretical distribution quantiles (usually Normal) to diagnose skewness and heavy/light tails with precision.

---

## 6. 🔗 Related Categories & Official Docs

- **Next Category:** [02. Classification Visualizations](../02_Classification/README.md)
- **Parallel Modeling Diagnostics:** [03. Regression Visualizations](../03_Regression/README.md)
- **Repository Overview:** [ML Visualization README](../README.md) | [Complete Index (52 Graphs)](../INDEX.md) | [Graph Selection Guide](../GRAPH_SELECTION_GUIDE.md) | [Cheatsheet](../ML_VISUALIZATION_CHEATSHEET.md)
- **Official Docs:** [Matplotlib](https://matplotlib.org/stable/index.html) • [Seaborn](https://seaborn.pydata.org/tutorial.html) • [Pandas](https://pandas.pydata.org/docs/user_guide/index.html) • [SciPy Stats](https://docs.scipy.org/doc/scipy/reference/stats.html) • [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)
