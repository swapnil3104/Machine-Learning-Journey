# 📚 Theory: Residual Distribution Plot

![Residual Distribution](../../assets/23_residual_distribution.png)

## 1. Definition

A **Residual Distribution Plot** summarizes the marginal probability distribution of regression residuals $e_i = y_i - \hat{y}_i$ using a histogram, a Kernel Density Estimate (KDE), or both — commonly benchmarked against a fitted Gaussian PDF $\mathcal{N}(0, \hat{\sigma}^2)$.

## 2. Why It Is Important

- **Validates zero-bias:** Confirms whether $E[e] \approx 0$ on unseen test data.
- **Checks normality for inference:** Classical OLS confidence intervals and hypothesis tests assume $\varepsilon \sim \mathcal{N}(0, \sigma^2)$.
- **Guides loss choice:** Gaussian errors justify MSE loss; Laplacian (double-exponential) heavy-tailed errors justify MAE loss; mixed regimes justify Huber loss.

## 3. Information Represented & Axes

| Element | Meaning |
| :--- | :--- |
| **X-Axis** | Signed residual $e_i = y_i - \hat{y}_i$ (in target units or standardized units) |
| **Y-Axis** | Probability density (preferred when overlaying KDE/Normal PDF) or raw count |
| **Vertical Zero Line** | Zero error ($e = 0$); deviation of mean from zero measures global bias |
| **Fitted Normal Curve** | Theoretical Gaussian $\mathcal{N}(\bar{e}, s_e^2)$ for visual shape comparison |

## 4. Components & Terminology

- **Skewness ($g_1$):** Measures asymmetry. Positive skew = long right tail (occasional large under-predictions); negative skew = long left tail (occasional large over-predictions).
- **Excess Kurtosis ($g_2$):** Measures tail heaviness relative to a Gaussian ($g_2 = 0$). Positive kurtosis (leptokurtic) = sharper peak + heavier tails (outliers).
- **Multimodality:** Multiple peaks indicating unmodeled mixtures/subpopulations.

## 5. Mathematical Formulas

Gaussian reference density:

$$
\phi(e; \mu, \sigma^2) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(e - \mu)^2}{2\sigma^2}\right)
$$

Maximum Likelihood connection between noise distribution and loss function:

- **Gaussian noise** $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ $\implies$ minimizing **MSE**: $\sum (y_i - \hat{y}_i)^2$
- **Laplace noise** $\varepsilon \sim \text{Laplace}(0, b)$ $\implies$ minimizing **MAE**: $\sum |y_i - \hat{y}_i|$

**Central Limit Theorem note:** Even when residuals are non-normal, for large sample sizes $n$, OLS parameter estimates $\hat{\beta}$ remain asymptotically normal (provided finite variance and i.i.d. sampling). However, **individual prediction intervals** $\hat{y} \pm z_{\alpha/2}\hat{\sigma}$ still fail if the residual distribution is skewed or heavy-tailed!

## 6. Statistical vs Machine Learning Interpretation

- **Statistical view:** Diagnostic for the normality assumption of parametric regression and prediction interval calibration.
- **ML view:** Helps diagnose bias shifts between train and test, uncover missing categorical groupings (multimodality), and select robust objective functions.

## 7. Underlying Assumptions

- Residuals are evaluated out-of-sample (or properly cross-validated) when assessing generalization.
- Observations are roughly homoscedastic; otherwise a single marginal histogram mixes narrow and wide error regimes together.

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Immediately reveals skew, bias shift, heavy tails, and bimodality | Sensitive to histogram bin count / KDE bandwidth choices |
| Easy to overlay theoretical Normal/Laplace curves | Hides how errors vary *across* $\hat{y}$ or time (use [Residual Plot](../02_Residual_Plot/README.md)) |
| Connects directly to MLE loss function choice | Less precise than a [Q-Q Plot](../../01_Data_Exploration/12_QQ_Plot/README.md) in extreme tails |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #23](https://img.shields.io/badge/Graph-%2323-10B981?style=for-the-badge)
- [Use: Normality Check](https://img.shields.io/badge/Use-Normality%20Check-7C3AED?style=for-the-badge)
- [Seaborn `histplot`](https://seaborn.pydata.org/generated/seaborn.histplot.html)
- [SciPy `stats.shapiro`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)
- [SciPy `stats.normaltest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.normaltest.html)
