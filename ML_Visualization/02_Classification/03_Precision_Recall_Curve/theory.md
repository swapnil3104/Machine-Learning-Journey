# 📚 Precision-Recall Curve — Theory & Foundations

![Precision-Recall Curve](../../assets/15_precision_recall_curve.png)

## 1. Definition

The **Precision-Recall (PR) Curve** maps a binary classifier's precision against its recall across all classification thresholds $t \in \mathbb{R}$:

$$
\mathcal{C}_{\text{PR}} = \left\{ \bigl(\text{Recall}(t),\; \text{Precision}(t)\bigr) \;\middle|\; t \in \mathbb{R} \right\}
$$

It focuses exclusively on the performance of the **positive class**, evaluating the quality of positive predictions alongside the fraction of true positives successfully retrieved.

---

## 2. Why It Matters

- **Sensitivity to class imbalance:** Unlike ROC curves, PR curves change drastically when the negative class grows, accurately reflecting real-world precision decay.
- **Directly reflects alert quality:** Operations teams care about what fraction of flagged cases are genuinely positive—which is literally Precision.
- **Matches retrieval benchmarks:** Closely tied to Mean Average Precision (mAP) in object detection and search engines.

---

## 3. Information Represented

- **Top-right corner `(1, 1)`:** Ideal classifier (finds all positives with zero false positives).
- **Horizontal baseline $y = \pi$:** Random classifier where $\pi = \frac{P}{P + N}$ is the positive class prevalence.
- **Iso-$F_1$ contours:** Hyperbolic curves of constant $F_1$ score can be overlaid on PR space to identify optimal trade-off regions.

---

## 4. Axes & Geometry

- **X-Axis:** Recall (TPR / Sensitivity), ranging `[0, 1]`.
- **Y-Axis:** Precision (PPV), ranging `[0, 1]`.

---

## 5. Components & Terminology

| Term | Formula / Meaning |
| :--- | :--- |
| **Average Precision (AP)** | $\sum_n (R_n - R_{n-1}) P_n$ — step-wise summary of PR curve. |
| **PR-AUC (Trapezoidal)** | Area via linear interpolation; slightly optimistic for sparse points. |
| **Prevalence ($\pi$)** | $\frac{TP + FN}{N}$ — minimum expected precision of random guessing. |
| **Break-Even Point (BEP)** | Point where $\text{Precision} = \text{Recall}$. |
| **Iso-$F_\beta$ Curve** | Contour line connecting all `(Recall, Precision)` pairs with equal $F_\beta$. |

---

## 6. Mathematical Formulas

Precision can be rewritten using **Bayes' theorem** and prevalence $\pi = P(y=1)$:

$$
\text{Precision}(t) = \frac{\pi \cdot \text{TPR}(t)}{\pi \cdot \text{TPR}(t) + (1 - \pi) \cdot \text{FPR}(t)}
$$

This formula mathematically explains why PR depends on prevalence $\pi$ while ROC depends only on $(\text{FPR}, \text{TPR})$.

Step-wise Average Precision:

$$
\text{AP} = \sum_{n=1}^{M} (R_n - R_{n-1}) P_n
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** Evaluates the interplay between **Positive Predictive Value (PPV)** and **Sensitivity** under the empirical class prior $\pi$.
- **Machine Learning view:** Evaluates top-of-list ranking precision when negative examples dominate—critical for fraud, anomaly detection, medical screening, and recommendation pipelines.

---

## 8. Assumptions

1. A clearly designated minority/positive class whose correct identification matters most.
2. Continuous prediction scores (`predict_proba` or `decision_function`).
3. Evaluation set prevalence $\pi$ matches deployment prevalence (otherwise PR shifts significantly).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Honest evaluation under severe class imbalance | Sensitive to prevalence shifts between train, val, and prod |
| Ignores massive `TN` counts that inflate ROC | Non-monotonic sawtooth shape can look noisy on small sets |
| Directly ties to human review / alert fatigue costs | Requires careful step-wise AP (not naive linear interpolation) |
| Overlays cleanly with iso-$F_1$ contours | Less intuitive baseline than ROC's fixed `0.50` diagonal |

---

## 🔗 Official Documentation & References

- [Scikit-learn `precision_recall_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
- [Scikit-learn `average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- [Scikit-learn `PrecisionRecallDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PrecisionRecallDisplay.html)
