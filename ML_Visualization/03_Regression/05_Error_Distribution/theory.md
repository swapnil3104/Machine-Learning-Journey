# 📚 Theory: Error Distribution Plot

![Error Distribution](../../assets/25_error_distribution.png)

## 1. Definition

An **Error Distribution Plot** characterizes the empirical distribution of prediction errors — most commonly **absolute errors** $|e_i| = |y_i - \hat{y}_i|$, **percentage errors** $|e_i / y_i|$, or **squared errors** $e_i^2$ — using histograms, KDE curves, box plots, or empirical CDFs (ECDFs).

## 2. Why It Is Important

Business decisions rarely care only about average loss. What matters in production is:
- **Reliability:** How often is the model within acceptable tolerance $\tau$?
- **Tail risk:** How severe are the worst 1%–5% of errors?
- **Model trade-offs:** Comparing two models whose MAE differs by 1% but whose P99 error differs by 3×.

## 3. Information Represented & Axes

| Variant | X-Axis | Y-Axis | Ideal Shape |
| :--- | :--- | :--- | :--- |
| **Absolute Error Histogram/KDE** | $|e_i| \ge 0$ | Density / Count | Tall spike near `0`, rapidly decaying right tail |
| **Percentage Error Histogram** | $\text{APE}_i$ (%) | Density / Count | Tight concentration near `0%` |
| **Error ECDF** | Error threshold $\tau$ | $P(|e| \le \tau) \in [0, 1]$ | Steep curve rising immediately to `1.0` |

## 4. Components & Terminology

- **Half-Normal Distribution:** If signed residuals follow $\mathcal{N}(0, \sigma^2)$, then absolute errors $|e_i|$ follow a **Half-Normal** distribution with mean $\sigma\sqrt{2/\pi} \approx 0.798\sigma$.
- **Quantile Error Metrics (`P50`, `P90`, `P95`, `P99`):** Non-parametric percentiles immune to extreme single outliers.
- **SLA Coverage (`Acc@τ`):** Fraction of predictions with error at or below business tolerance $\tau$.

## 5. Mathematical Formulas

If $e \sim \mathcal{N}(0, \sigma^2)$, then:

$$
\frac{\text{RMSE}}{\text{MAE}} = \frac{\sigma}{\sigma\sqrt{2/\pi}} = \sqrt{\frac{\pi}{2}} \approx 1.253
$$

A ratio significantly **above `1.253`** indicates heavier-than-Gaussian tails (outliers or heteroscedasticity)!

**Absolute Error Half-Normal PDF:**

$$
f_{|e|}(x; \sigma) = \frac{\sqrt{2}}{\sigma\sqrt{\pi}} \exp\left(-\frac{x^2}{2\sigma^2}\right), \qquad x \ge 0
$$

**Empirical CDF of Absolute Error:**

$$
\hat{F}_{|e|}(\tau) = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}(|e_i| \le \tau)
$$

## 6. Statistical vs Machine Learning Interpretation

- **Statistical view:** Maps the error distribution to theoretical families (Half-Normal, Exponential, Pareto) to guide parametric uncertainty modeling.
- **ML view:** Operational risk diagnostic linking model errors directly to product SLAs, alerting thresholds, and robust loss functions.

## 7. Underlying Assumptions

- Meaningful error scale (be cautious with division by near-zero values in APE/MAPE).
- Sampled out-of-sample (test/CV) so tail probabilities represent unseen deployment traffic.

## 8. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Directly answers SLA and percentile questions (`P90`, `P95`) | Taking absolute value $|e|$ hides the **direction** (over- vs under-prediction) |
| Works for any regression model with zero parametric assumptions | Does not show *which* feature or target range generates the tail |
| Easy for product managers and executives to understand | Percentage error explodes when $y_i \approx 0$ |

---

## 🔗 Official Documentation & References

- [Category: Regression](https://img.shields.io/badge/Category-Regression-2563EB?style=for-the-badge)
- [Graph: #25](https://img.shields.io/badge/Graph-%2325-10B981?style=for-the-badge)
- [Use: Risk & SLA Analysis](https://img.shields.io/badge/Use-Risk%20%26%20SLA%20Analysis-DC2626?style=for-the-badge)
- [Seaborn `ecdfplot`](https://seaborn.pydata.org/generated/seaborn.ecdfplot.html)
- [scikit-learn `mean_absolute_error`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html)
- [scikit-learn `mean_absolute_percentage_error`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html)
