# 📚 Lift and Gain Charts — Theory & Foundations

![Lift and Gain Charts](../../assets/20_lift_and_gain_charts.png)

## 1. Definition

**Cumulative Gain** and **Lift Charts** are rank-order performance visualizations that evaluate how effectively a scoring classifier concentrates true positive instances at the top of a sorted list.

- **Cumulative Gain** plots the cumulative fraction of all positives captured against the cumulative fraction of the population contacted.
- **Lift** measures the ratio of the model's positive capture rate to a random selection baseline.

---

## 2. Why It Matters

- **Bridges ML metrics and business budgets:** Teams almost always operate under capacity constraints (e.g., email budget, call-center hours, fraud analyst bandwidth).
- **Stakeholder-friendly:** Intuitive multiplication statements ("3.5× better than random") outperform abstract AUC numbers in executive reviews.
- **Reveals diminishing returns:** Clearly highlights where contacting additional records stops being profitable.

---

## 3. Information Represented

- **Cumulative Gain Curve:**
  - *Perfect ("Wizard") curve:* Rises linearly with slope $1/\pi$ until reaching `(π, 100%)`, then stays flat at `100%`.
  - *Model curve:* Lies between random diagonal and perfect curve.
  - *Random baseline:* Straight diagonal $y = x$.
- **Cumulative Lift Curve:** Starts high at top percentiles and decays smoothly to `1.0` at `100%`.
- **Decile Lift Bar Chart (non-cumulative):** Shows local Lift inside each 10% bucket (`D1`–`D10`) independently.

---

## 4. Axes & Layout

- **X-Axis (both):** Cumulative percentage (or decile) of scored population sorted descending by predicted probability `[0%, 100%]`.
- **Y-Axis (Gain):** Percentage of total positive instances captured `[0%, 100%]`.
- **Y-Axis (Lift):** Ratio $\ge 0$ (`1.0` = random baseline).

---

## 5. Components & Terminology

| Term | Formula / Meaning |
| :--- | :--- |
| **Cumulative Gain ($G(f)$)** | Share of all positives contained in top fraction $f$ |
| **Cumulative Lift ($L(f)$)** | $G(f) / f = \text{Precision@}f / \pi$ |
| **Decile Lift** | Response rate inside decile $d$ divided by global response rate $\pi$ |
| **Gini Coefficient** | Normalized area between Gain curve and random diagonal ($= 2 \cdot \text{AUC} - 1$) |

---

## 6. Mathematical Formulas

Let sorted instances have true labels $y_{(1)}, y_{(2)}, \dots, y_{(N)}$ ordered so $\hat{p}_{(1)} \ge \dots \ge \hat{p}_{(N)}$. For top $k$ instances ($f = k/N$):

$$
G(f) = \frac{\sum_{i=1}^{k} y_{(i)}}{\sum_{i=1}^{N} y_{(i)}}
$$

$$
L_{\text{cum}}(f) = \frac{G(f)}{f} = \frac{\frac{1}{k}\sum_{i=1}^{k} y_{(i)}}{\frac{1}{N}\sum_{i=1}^{N} y_{(i)}}
$$

Connection to ROC-AUC (**Gini Coefficient**):

$$
\text{Gini} = 2 \cdot \text{AUC-ROC} - 1
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** A Lorenz-curve-style concentration diagnostic measuring inequality of positive incidence across predicted risk quantiles.
- **Machine Learning view:** A ranking and resource-allocation curve directly translating `predict_proba` ordering into top-$k$ operational yield.

---

## 8. Assumptions

1. Records are strictly ordered descending by model score (ties broken deterministically or averaged).
2. Evaluation data represents the true target population and class prevalence $\pi$.
3. Targeting actions yield uniform value per positive (otherwise compute profit-weighted gain).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Crystal-clear business ROI communication | Ignores **probability calibration** (only uses ranking order) |
| Tailored to fixed-capacity / top-$k$ campaigns | Does not encode explicit dollar cost per contact/FN |
| Instantly spots diminishing returns across deciles | Sensitive to noisy top-1% bins on small test sets |

---

## 🔗 Official Documentation & References

- [Pandas `qcut` (Decile Binning)](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html)
- [Scikit-learn `predict_proba` & Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
