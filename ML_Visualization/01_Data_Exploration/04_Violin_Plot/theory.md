# 📘 Violin Plot — Theory & Mathematical Foundations

![Violin Plot](../../assets/04_violin_plot.png)

## 1. Definition & Introduction

A **Violin Plot** (Hintze & Nelson, 1998) combines the non-parametric quantile summary of a box plot with a symmetric kernel density trace plotted on both sides of each group's center axis.

---

## 2. Why Violin Plots Are Important

Box plots summarize data with only five numbers, hiding multimodality and local density changes. Violin plots preserve **full distributional geometry** while maintaining side-by-side multi-group readability.

---

## 3. What Information It Represents

- **Width at any value $y$:** Relative frequency/density of observations around $y$.
- **Bulges (peaks):** Modes or dense clusters.
- **Constrictions (waists):** Low-density valleys separating subpopulations.
- **Inner bar/lines:** Median ($Q_2$), quartiles ($Q_1, Q_3$), and whiskers.

---

## 4. X-Axis, Y-Axis & Terminology

- **Categorical Axis:** Discrete groups or classes.
- **Numeric Axis:** Continuous measurement scale.
- **Mirroring:** Identical density plotted on $+w$ and $-w$ for symmetry (unless `split=True`).
- **Inner modes:** `box` (mini box plot), `quartile` (dashed lines at $Q_1, Q_2, Q_3$), `stick` (raw observation ticks), `point` (raw points).

---

## 5. Mathematical Explanation & Formulas

For each group $g \in \{1, \dots, G\}$:

$$\hat{f}_g(y) = \frac{1}{n_g h_g} \sum_{i=1}^{n_g} K\!\left(\frac{y - y_{g,i}}{h_g}\right)$$

The plotted polygon spans:

$$x \in \bigl[x_g - s_g \hat{f}_g(y),\;\; x_g + s_g \hat{f}_g(y)\bigr]$$

where $s_g$ is the scaling factor determined by `density_norm`:
- `area`: $s_g$ constant (equal area across groups).
- `count`: $s_g \propto n_g / \max_k n_k$.
- `width`: $s_g = W / \max_y \hat{f}_g(y)$.

---

## 6. Assumptions & Limitations

1. Inherits KDE **smoothness and bandwidth sensitivity**.
2. Can mislead on **small sample sizes** ($n_g < 20$), showing smooth curves from just a handful of points.
3. Extreme outliers stretch the density tail vertically and squash the visible violin body.
4. Boundary bleed occurs past hard limits unless `cut=0` is set.

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Decision |
| :--- | :--- | :--- |
| **Statistics** | Comparing distributional shapes, variance homogeneity, and modality across treatments | Choose appropriate location/shape tests |
| **Machine Learning** | Inspecting class-conditional feature distributions, segment-level error profiles, and latent sub-clusters | Feature engineering, interaction splits, subgroup calibration |

---

## 8. Advantages & Limitations

**Advantages:** Shows both quantiles and full shape; exposes hidden multimodality; `split=True` compares binary subgroups compactly.

**Limitations:** Slightly harder for non-technical audiences than box plots; less compact for 10+ groups; relies on KDE bandwidth choice.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-04_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Numeric_%2B_Categorical-F7931E?style=for-the-badge)
- [Seaborn `violinplot`](https://seaborn.pydata.org/generated/seaborn.violinplot.html)
- [Matplotlib `violinplot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.violinplot.html)
