# 📘 Q-Q Plot — Theory & Mathematical Foundations

![Q-Q Plot](../../assets/12_qq_plot.png)

## 1. Definition & Introduction

A **Quantile–Quantile (Q-Q) Plot** (Wilk & Gnanadesikan, 1968) is a graphical goodness-of-fit tool that plots ordered sample quantiles against corresponding theoretical quantiles from a specified reference distribution (most commonly $\mathcal{N}(0,1)$).

---

## 2. Why Q-Q Plots Are Important

Histograms and KDE plots blur extreme tail deviations because tail bins contain very few observations. By stretching the tails along the theoretical quantile axis, a Q-Q plot **amplifies subtle tail behavior** (heavy tails, skew, censoring) that is invisible in a bell curve overlay.

---

## 3. Mathematical Explanation & Formulas

Given ordered sample $x_{(1)} \le \dots \le x_{(n)}$ and reference CDF $F$:

$$q_i^{\text{theo}} = F^{-1}(p_i), \qquad p_i = \frac{i - a}{n + 1 - 2a}$$

Common plotting positions include Hazen ($a = 0.5$) and Blom ($a = 0.375$, optimal for Normal quantiles).

Under location–scale family $X = \mu + \sigma Z$, $Z \sim F$:

$$x_{(i)} \approx \mu + \sigma F^{-1}(p_i)$$

Thus intercept $\approx \mu$ and slope $\approx \sigma$.

---

## 4. Assumptions & Limitations

1. Requires a **chosen reference distribution** (default Normal; can also test exponential, uniform, or $t$).
2. Small samples ($n < 25$) exhibit natural random wobble even when truly Normal.
3. Does not show **multimodality** as clearly as a histogram/KDE (bimodal data looks like a stepped plateau).

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Testing parametric assumptions ($t$-test, ANOVA, OLS inference) | Confirm normality or switch to non-parametric test |
| **Machine Learning** | Residual tail behavior, outlier-loss sensitivity, feature transform check | Use `log1p`/Yeo-Johnson, Huber/MAE loss, or robust scaling |

---

## 6. Advantages & Limitations

**Advantages:** Unmatched sensitivity in tails; zero bin/bandwidth parameters; works with any reference distribution.

**Limitations:** Harder for non-technical readers to interpret; multimodality less obvious than KDE/histogram.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-12_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Single_Numeric_vs_Theoretical-F7931E?style=for-the-badge)
- [SciPy `stats.probplot`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.probplot.html)
- [Statsmodels `qqplot`](https://www.statsmodels.org/stable/generated/statsmodels.graphics.gofplots.qqplot.html)
