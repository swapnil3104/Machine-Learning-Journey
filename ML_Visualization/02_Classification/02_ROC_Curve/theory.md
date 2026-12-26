# 📚 ROC Curve — Theory & Foundations

![ROC Curve](../../assets/14_roc_curve.png)

## 1. Definition

The **Receiver Operating Characteristic (ROC) Curve** is a parametric two-dimensional curve illustrating the diagnostic trade-off of a binary scoring classifier as its discrimination threshold $t$ varies continuously across $(-\infty, +\infty)$:

$$
\mathcal{C}_{\text{ROC}} = \left\{ \bigl(\text{FPR}(t),\; \text{TPR}(t)\bigr) \;\middle|\; t \in \mathbb{R} \right\}
$$

The scalar summary **AUC-ROC** (Area Under the ROC Curve) measures the area beneath this curve on the unit square $[0, 1]^2$.

---

## 2. Why It Matters

- **Threshold independence:** Separates *intrinsic ranking ability* from the choice of a single cutoff threshold.
- **Direct model comparison:** If Curve A lies everywhere above Curve B, Model A dominates Model B under every equal-cost operating point.
- **Equivalent to Mann–Whitney $U$:** Connects modern ML evaluation directly to classical non-parametric statistics.

---

## 3. Information Represented

- **Top-left corner `(0, 1)`:** Ideal classifier (100% True Positives, 0% False Positives).
- **Bottom-left `(0, 0)`:** Predicts everything Negative ($t > \max \hat{s}$).
- **Top-right `(1, 1)`:** Predicts everything Positive ($t < \min \hat{s}$).
- **Diagonal line $y = x$:** Uninformative random classifier.
- **Slope of the curve:** At threshold $t$, the slope equals the likelihood ratio $\frac{p(\hat{s}=t \mid y=1)}{p(\hat{s}=t \mid y=0)}$.

---

## 4. Axes & Geometry

- **X-Axis:** False Positive Rate (FPR), ranging `[0, 1]`. Also written $1 - \text{Specificity}$.
- **Y-Axis:** True Positive Rate (TPR), ranging `[0, 1]`. Also called Recall or Sensitivity.

---

## 5. Components & Terminology

| Term | Definition |
| :--- | :--- |
| **AUC-ROC** | Integral of TPR with respect to FPR; ranges from `0` to `1` (`0.5` random). |
| **Macro / Micro / OvR AUC** | Multi-class extensions using One-vs-Rest or One-vs-One averaging. |
| **Partial AUC (pAUC)** | Area integrated only over a low-FPR region (e.g., $\text{FPR} \in [0, 0.1]$) when false alarms must stay rare. |
| **Youden's $J$** | $\max_t (\text{TPR}(t) - \text{FPR}(t))$, maximizing vertical distance above the random line. |

---

## 6. Mathematical Formulas

$$
\text{AUC-ROC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(u))\,du = P\bigl(\hat{s}(X^+) > \hat{s}(X^-)\bigr) + \frac{1}{2}P\bigl(\hat{s}(X^+) = \hat{s}(X^-)\bigr)
$$

Trapezoidal numerical integration over sorted points $(x_i, y_i)$:

$$
\text{AUC} \approx \sum_{i=1}^{m-1} \frac{y_i + y_{i+1}}{2} (x_{i+1} - x_i)
$$

Equivalence to the Mann–Whitney $U$ statistic with $n_+$ positives and $n_-$ negatives:

$$
\text{AUC} = \frac{U}{n_+ \cdot n_-}
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** Originating in WWII radar signal detection theory, ROC analysis evaluates separation between *signal* ($H_1$) and *noise* ($H_0$) distributions. Higher AUC corresponds to larger effect size between score distributions.
- **Machine Learning view:** Evaluates the quality of a classifier's predicted ordering (`predict_proba` or `decision_function`). It is invariant to class priors and strictly monotonic rescaling, making it clean for benchmarking rankers across balanced tasks.

---

## 8. Assumptions

1. Binary ground-truth targets (or One-vs-Rest / One-vs-One decomposition for multi-class).
2. Continuous or ordinal prediction scores rather than already-thresholded hard labels.
3. Independent evaluation examples (no train-test leakage).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Threshold-free evaluation of ranking quality | Overly optimistic on severely imbalanced datasets |
| Invariant to class prevalence changes | Insensitive to probability calibration |
| Clean probabilistic interpretation ($P(s^+ > s^-)$) | Ignores asymmetric real-world error costs unless weighted |
| Easily compares multiple classifiers on one plot | Crossing curves mean no single model dominates everywhere |

---

## 🔗 Official Documentation & References

- [Scikit-learn `roc_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
- [Scikit-learn `roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Scikit-learn `RocCurveDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.RocCurveDisplay.html)
