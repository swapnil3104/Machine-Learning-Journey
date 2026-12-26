# 📘 ECDF Plot — Theory & Mathematical Foundations

![ECDF Plot](../../assets/11_ecdf_plot.png)

## 1. Definition & Introduction

Given an i.i.d. sample $x_1, \dots, x_n$ from an unknown distribution $F$, the **Empirical Cumulative Distribution Function (ECDF)** $\hat{F}_n(x)$ is the non-parametric maximum likelihood estimator of $F(x)$.

---

## 2. Why ECDFs Are Important

The **Glivenko–Cantelli Theorem** guarantees uniform convergence to the true cumulative distribution as sample size grows:

$$\sup_{x \in \mathbb{R}} \bigl|\hat{F}_n(x) - F(x)\bigr| \xrightarrow{\text{a.s.}} 0 \quad \text{as } n \to \infty$$

This makes the ECDF statistically optimal and free from tuning bias.

---

## 3. Mathematical Explanation & Formulas

$$\hat{F}_n(x) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}(x_i \le x)$$

**Dvoretzky–Kiefer–Wolfowitz (DKW) 95% confidence band:**

$$\hat{F}_n(x) \pm \varepsilon_n, \qquad \varepsilon_n = \sqrt{\frac{\ln(2/0.05)}{2n}}$$

**Two-sample KS statistic:** $D_{n,m} = \sup_x |\hat{F}_n(x) - \hat{G}_m(x)|$.

---

## 4. Assumptions & Limitations

1. Assumes observations are independent (for KS/DKW inference).
2. **Less intuitive for spotting multimodality** at a glance compared to histograms/KDEs (two modes appear as two subtle S-shaped inflection ramps).
3. Does not explicitly highlight rare extreme tail density as dramatically as a [Q-Q Plot](../12_QQ_Plot/README.md).

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Goodness-of-fit, KS hypothesis tests, exact empirical quantiles | Compare against theoretical CDFs |
| **Machine Learning** | Drift monitoring (`train` vs `prod`), error SLA curves, probability threshold selection | Trigger retraining on large $D$; report % errors within budget |

---

## 6. Advantages & Limitations

**Advantages:** Zero tuning parameters; exact percentiles; handles small & large $n$ honestly; directly visualizes KS statistic.

**Limitations:** Subtle visual signature for bimodality; less familiar to non-technical stakeholders than histograms.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-11_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Single_Numeric_(%2B_Hue)
- [Seaborn `ecdfplot`](https://seaborn.pydata.org/generated/seaborn.ecdfplot.html)
- [SciPy `ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)
