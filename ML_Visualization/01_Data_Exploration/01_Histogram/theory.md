# 📘 Histogram — Theory & Mathematical Foundations

![Histogram](../../assets/01_histogram.png)

## 1. Definition & Introduction

A **histogram** is a non-parametric graphical estimate of the probability distribution of a single continuous (or finely binned discrete) random variable $X$. Introduced by Karl Pearson in 1895, it partitions the sample range into mutually exclusive, exhaustive intervals (called **bins** or **class intervals**) and displays the frequency or density of observations falling inside each interval.

---

## 2. Why Histograms Are Important

Summary metrics like sample mean ($\bar{x}$) and standard deviation ($s$) compress an entire dataset into two numbers. Two completely different distributions—such as a uniform bell-shaped feature and a bimodal mixture with extreme outliers—can share identical $\bar{x}$ and $s$. A histogram immediately reveals the **entire shape**, allowing engineers to choose valid statistical tests, appropriate feature transformations, and robust model families.

---

## 3. What Information It Represents

| Feature | How the Histogram Shows It |
| :--- | :--- |
| **Central Tendency** | Region with the highest bar concentration (mode / peak) |
| **Spread / Variability** | Horizontal span from leftmost to rightmost occupied bin |
| **Skewness** | Asymmetry in tail length (right tail = positive skew; left tail = negative skew) |
| **Kurtosis / Tails** | Peak sharpness and thickness of extreme bins relative to a bell curve |
| **Modality** | Number of distinct peaks (unimodal, bimodal, multimodal) |
| **Anomalies & Artifacts** | Isolated far bins (outliers), sudden walls (censoring/capping), gaps (missing ranges) |

---

## 4. X-Axis, Y-Axis & Terminology

- **X-Axis (Abscissa):** Continuous numeric values divided into bin edges $b_0 < b_1 < \dots < b_k$. Bin width is $h_j = b_j - b_{j-1}$ (usually equal).
- **Y-Axis (Ordinate):**
  - *Count (Frequency):* $c_j$ (total observations in bin $j$).
  - *Relative Frequency (Probability):* $p_j = c_j / n$, so $\sum_j p_j = 1$.
  - *Density:* $\hat{f}_j = c_j / (n \cdot h_j)$, so total area $\sum_j \hat{f}_j h_j = 1$.
- **Core Components:** Bin edges, bin width ($h$), bin midpoint ($m_j = (b_{j-1}+b_j)/2$), frequency bars (touching), optional rug plot or KDE overlay.

---

## 5. Mathematical Explanation & Formulas

Given i.i.d. observations $x_1, \dots, x_n$ and bins $B_j = [b_{j-1}, b_j)$ of constant width $h$:

$$\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} \mathbf{1}(x_i \in B_j), \qquad x \in B_j$$

The **bias–variance tradeoff** of a histogram depends directly on bin width $h$ (derived by minimizing Asymptotic Mean Integrated Squared Error, AMISE):

$$\mathrm{AMISE}(h) = \frac{1}{nh} + \frac{h^2}{12} \int \bigl[f'(x)\bigr]^2\,dx$$

Minimizing with respect to $h$ yields the optimal rate $h^* \propto n^{-1/3}$:

$$h^* = \left(\frac{6}{n \int [f'(x)]^2\,dx}\right)^{1/3}$$

This directly motivates **Scott's rule** (assuming $f$ is Gaussian) and **Freedman–Diaconis' rule** (replacing $\hat{\sigma}$ with the robust IQR):

$$h_{\text{Scott}} = \frac{3.49\,\hat{\sigma}}{n^{1/3}}, \qquad h_{\text{FD}} = \frac{2\,\mathrm{IQR}(x)}{n^{1/3}}$$

Sample **skewness** ($\gamma_1$) and **excess kurtosis** ($\gamma_2$) commonly paired with histograms:

$$\gamma_1 = \frac{\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^3}{\left(\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2\right)^{3/2}}, \qquad \gamma_2 = \frac{\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^4}{\left(\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2\right)^{2}} - 3$$

---

## 6. Assumptions & Limitations

1. **Bin-Edge Sensitivity:** Shifting the starting anchor $b_0$ can visibly alter peak locations and apparent multimodality, especially for small $n$.
2. **Discontinuity:** Step-like jumps at bin boundaries do not reflect the smoothness of truly continuous densities.
3. **Sample Size Dependence:** With $n < 30$, histograms are noisy and unreliable; prefer a strip/swarm plot or [ECDF Plot](../11_ECDF_Plot/README.md).
4. **Equal-Width Assumption:** Standard histograms assume equal $h$; if data spans several orders of magnitude, a log axis or log-transformed feature is required.
5. **Univariate Scope:** Cannot display joint relationships or correlations between two features.

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Typical Action |
| :--- | :--- | :--- |
| **Classical Statistics** | Assessing normality, estimating $p$-values, choosing parametric vs. non-parametric tests | Decide between $t$-test vs. Mann–Whitney $U$, or inspect sampling distributions |
| **Machine Learning** | Feature scaling, target transformation, outlier handling, data leakage & drift detection | Apply `log1p`/Box-Cox/Yeo-Johnson, `RobustScaler`, clipping, zero-inflation flags, or tree-based models |

---

## 8. Advantages & Limitations

**Advantages:**
- Intuitive and universally understood by both technical and non-technical stakeholders.
- Directly visualizes exact counts, censoring walls, and discrete rounding spikes that KDE smooths away.
- Scales cleanly to millions of rows because binning is $O(n)$.

**Limitations:**
- Visually sensitive to bin width $h$ and anchor position $b_0$.
- Poor at cleanly comparing more than 2–3 overlaid groups (use [Violin Plot](../04_Violin_Plot/README.md) or [KDE Plot](../02_KDE_Plot/README.md) instead).
- Does not expose exact percentiles (use [ECDF Plot](../11_ECDF_Plot/README.md)).

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-01_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Single_Numeric-F7931E?style=for-the-badge)
- [Seaborn `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html)
- [Matplotlib `hist`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.hist.html)
- [NumPy `histogram_bin_edges`](https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html)
