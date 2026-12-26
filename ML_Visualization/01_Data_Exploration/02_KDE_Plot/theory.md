# 📘 KDE Plot — Theory & Mathematical Foundations

![KDE Plot](../../assets/02_kde_plot.png)

## 1. Definition & Introduction

**Kernel Density Estimation (KDE)**, also called the Parzen–Rosenblatt window method, is a non-parametric technique for estimating an unknown continuous probability density function $f(x)$ from a finite sample $x_1, \dots, x_n$. Instead of locking points into hard rectangular bins like a histogram, KDE sums smooth kernel functions centered at each observation.

---

## 2. Why KDE Is Important

1. Eliminates arbitrary bin-edge alignment effects.
2. Produces differentiable, smooth curves ideal for comparing multiple class-conditional densities $p(x \mid y = c)$ on the same axes.
3. Directly supports Bayesian intuition (Naive Bayes class likelihoods and overlap regions that drive Bayes error).

---

## 3. What Information It Represents

- **Peaks (Modes):** High-density concentrations of observations.
- **Width / Spread:** Dispersion of the variable.
- **Skewness & Tails:** Asymmetric slopes and extended low-density shoulders.
- **Class Separation:** Horizontal separation between curves $p(x \mid y=0)$ and $p(x \mid y=1)$ signals predictive power.

---

## 4. X-Axis, Y-Axis & Terminology

- **X-Axis:** Domain of the continuous random variable $X$.
- **Y-Axis:** Probability density $\hat{f}_h(x) \ge 0$ (units: inverse of X-axis units).
- **Kernel $K(u)$:** A symmetric, non-negative function integrating to 1 ($\int K(u)\,du = 1$).
- **Bandwidth $h$:** Scale parameter controlling how wide each kernel spreads; analogous to bin width in histograms.
- **Rug Plot:** Optional tick marks along the X-axis showing exact raw observation positions.

---

## 5. Mathematical Explanation & Formulas

$$\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)$$

Common kernel choices (satisfy $K(u) \ge 0$, $\int K(u)\,du = 1$):

| Kernel | Formula | Properties |
| :--- | :--- | :--- |
| **Gaussian** | $\dfrac{1}{\sqrt{2\pi}} e^{-u^2/2}$ | Infinite support, infinitely smooth ($C^\infty$), default in Seaborn/SciPy |
| **Epanechnikov** | $\dfrac{3}{4}(1 - u^2)\mathbf{1}_{|u| \le 1}$ | Compact support, AMISE-optimal efficiency |
| **Tophat / Uniform** | $\dfrac{1}{2}\mathbf{1}_{|u| \le 1}$ | Flat window; closely mirrors sliding histograms |

The **Asymptotic Mean Integrated Squared Error (AMISE)** scales more favorably than histograms ($n^{-4/5}$ vs. $n^{-2/3}$):

$$h_{\text{opt}} \propto n^{-1/5}, \qquad h_{\text{Silverman}} = 0.9 \cdot \min\!\left(\hat{\sigma}, \frac{\mathrm{IQR}}{1.34}\right) n^{-1/5}$$

---

## 6. Assumptions & Limitations

1. **Smoothness Assumption:** Assumes the true underlying density $f(x)$ is continuous and differentiable.
2. **Boundary Bias:** Symmetric kernels leak mass beyond natural boundaries (e.g., probabilities $<0$ or $>1$, negative prices).
3. **Curse of Dimensionality:** KDE degrades rapidly beyond 2–3 dimensions because volume grows exponentially.
4. **Hides Sample Size:** A curve built from $n = 15$ points looks just as smooth as one built from $n = 15,000$ points unless paired with a rug plot.

---

## 7. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Typical Use |
| :--- | :--- | :--- |
| **Statistics** | Non-parametric density inference, mode testing, goodness-of-fit intuition | Visualizing smooth approximations of continuous distributions |
| **Machine Learning** | Estimating $p(x \mid y)$, checking covariate shift, anomaly detection | Feature screening, drift audits, `KernelDensity` log-likelihood scoring |

---

## 8. Advantages & Limitations

**Advantages:** No bin-edge artifacts; effortless multi-class overlays; smooth visualization of multimodality; faster asymptotic convergence than histograms.

**Limitations:** Sensitive to bandwidth $h$; boundary bleed past hard limits; can disguise sparse data or rounding spikes; computationally $O(n^2)$ naively (though FFT/tree approximations help).

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-02_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Single_Numeric_(%2B_Hue)
- [Seaborn `kdeplot`](https://seaborn.pydata.org/generated/seaborn.kdeplot.html)
- [SciPy `gaussian_kde`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html)
- [Scikit-learn `KernelDensity`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html)
