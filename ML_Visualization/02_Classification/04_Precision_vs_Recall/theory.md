# 📚 Precision vs Recall — Theory & Foundations

![Precision vs Recall](../../assets/16_precision_vs_recall.png)

## 1. Definition

A **Precision vs Recall (Threshold Trade-Off) Plot** visualizes the empirical precision $P(t)$ and recall $R(t)$ curves as explicit functions of the classification probability cutoff $t \in [0, 1]$. It exposes the inverse tension between minimizing **False Positives** and minimizing **False Negatives** as the decision boundary shifts.

---

## 2. Why It Matters

- **Makes thresholds transparent:** Converts abstract ranking scores into an operational rule (`if p >= t: flag`).
- **Prevents default `0.5` bias:** On imbalanced data or asymmetric cost regimes, `t = 0.5` often produces terrible Recall or Precision.
- **Aligns ML with business SLAs:** Lets product teams specify exact constraints such as "minimum 95% recall" or "minimum 80% precision."

---

## 3. Information Represented

- **Precision Curve $P(t)$:** Generally slopes upward as $t$ increases (stricter flagging yields cleaner positives).
- **Recall Curve $R(t)$:** Strictly non-increasing as $t$ increases (stricter flagging catches fewer actual positives).
- **F1 Curve $F_1(t)$:** Typically unimodal, peaking near the optimal harmonic balance between $P(t)$ and $R(t)$.
- **Intersection Point:** Where $P(t^*) = R(t^*)$ (the Precision-Recall Break-Even Point).

---

## 4. Axes & Layout

- **X-Axis:** Decision threshold $t \in [0, 1]$ (or score values for `decision_function`).
- **Y-Axis:** Metric value in `[0, 1]`.

---

## 5. Components & Terminology

| Term | Description |
| :--- | :--- |
| **Operating Point** | The chosen `(t, Precision, Recall)` tuple deployed in production. |
| **Break-Even Point** | Threshold $t$ where `Precision(t) == Recall(t)`. |
| **$F_\beta$ Objective** | Weighted harmonic mean controlling the relative value of Recall vs. Precision. |
| **Cost-Optimal Threshold** | Theoretical Bayes cutoff $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$ for calibrated probabilities. |

---

## 6. Mathematical Formulas

Under calibrated posterior probabilities $p(x) = P(y=1 \mid x)$ with false-positive cost $C_{FP}$ and false-negative cost $C_{FN}$ (assuming zero cost for correct predictions), the **Bayes-optimal decision threshold** is:

$$
t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}
$$

Example: If missing a fraud case ($C_{FN}$) costs \$500 and falsely flagging a customer ($C_{FP}$) costs \$10:

$$
t^* = \frac{10}{10 + 500} \approx 0.0196
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** Mirrors the Neyman–Pearson trade-off between Type I error ($\alpha$) and statistical power ($1 - \beta$) as the critical rejection value shifts.
- **Machine Learning view:** A post-training decision-policy optimization step decoupled from model fitting—allowing the *same* trained classifier to serve multiple business units with different risk appetites.

---

## 8. Assumptions

1. Output scores are meaningful, monotonic estimates of positive class likelihood.
2. Cost-optimal formula $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$ requires **well-calibrated probabilities**.
3. Threshold selection is performed on an independent validation set (not the final test set).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Directly reveals actionable threshold value $t$ | Requires binary or One-vs-Rest framing |
| Easy for non-technical stakeholders to understand | Fluctuates sharply at extreme thresholds ($t \to 1$) |
| Supports hard SLA constraints and $F_\beta$ tuning | Optimal $t$ can drift if production class prior shifts |

---

## 🔗 Official Documentation & References

- [Scikit-learn `precision_recall_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
- [Scikit-learn `TunedThresholdClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)
