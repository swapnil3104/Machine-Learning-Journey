# 📚 Calibration Curve — Theory & Foundations

![Calibration Curve](../../assets/19_calibration_curve.png)

## 1. Definition

A **Calibration Curve** (or **Reliability Diagram**) partitions predicted probabilities $\hat{p} \in [0, 1]$ into $M$ bins $B_1, \dots, B_M$ and plots the average predicted probability in each bin against the empirical positive event rate in that bin.

---

## 2. Why It Matters

- **Separates ranking from realism:** A classifier can have `AUC = 0.92` and still output wildly wrong risk estimates (e.g., predicting `0.95` when the real probability is `0.60`).
- **Enables expected-value decision theory:** Financial pricing, bidding, and Bayes-optimal thresholding ($t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$) all assume well-calibrated probabilities.
- **Improves model ensembling:** Blending probabilities from diverse models works best when all models share a true probability scale.

---

## 3. Information Represented

- **Diagonal line $y = x$:** Perfect calibration.
- **Points above diagonal:** Empirical rate exceeds predicted probability (under-forecasting).
- **Points below diagonal:** Predicted probability exceeds empirical rate (over-forecasting).
- **Paired histogram (sharpness):** Shows how spread out predictions are toward `0` and `1` (a dummy model predicting the base rate $\pi$ everywhere is perfectly calibrated *yet useless*!).

---

## 4. Axes & Layout

- **X-Axis:** Mean predicted probability $\bar{p}_m = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$ in `[0, 1]`.
- **Y-Axis:** Observed fraction of positives $\bar{y}_m = \frac{1}{|B_m|} \sum_{i \in B_m} y_i$ in `[0, 1]`.

---

## 5. Components & Terminology

| Term | Description |
| :--- | :--- |
| **Binning Strategy** | `uniform` (equal-width bins) vs. `quantile` (equal sample count per bin). |
| **Brier Score** | Mean squared error between predicted probabilities and binary labels. |
| **ECE (Expected Calibration Error)** | Weighted average absolute gap between confidence and observed accuracy. |
| **Platt Scaling (`sigmoid`)** | Fits a logistic sigmoid $P(y=1 \mid s) = \sigma(As + B)$ on uncalibrated scores. |
| **Isotonic Regression** | Fits a non-parametric piecewise-constant monotonic function. |
| **Sharpness** | Tendency of predictions to be confident (close to `0` or `1`) rather than constant. |

---

## 6. Mathematical Formulas

**Brier Score Decomposition** (Murphy, 1973):

$$
\text{Brier} = \underbrace{\text{Reliability}}_{\text{calibration error }(\downarrow)} - \underbrace{\text{Resolution}}_{\text{separation }(\uparrow)} + \underbrace{\pi(1-\pi)}_{\text{uncertainty}}
$$

**Platt Scaling:**

$$
\hat{p}_{\text{cal}} = \frac{1}{1 + \exp(A \cdot f(x) + B)}
$$

**Expected Calibration Error (ECE):**

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \bigl|\bar{y}_m - \bar{p}_m\bigr|
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** A goodness-of-fit diagnostic checking whether conditional event probabilities match theoretical expectation (closely related to the Hosmer–Lemeshow test).
- **Machine Learning view:** A post-processing verification step ensuring probabilistic outputs (`predict_proba`) can be safely plugged into downstream pricing, risk scoring, or multi-model averaging pipelines.

---

## 8. Assumptions

1. Calibration is evaluated on **held-out data** (never the same data used to fit the base model or calibrator).
2. Each probability bin has enough samples to estimate $\bar{y}_m$ reliably.
3. Deployment class prevalence matches evaluation prevalence (prior shift shifts calibration intercept).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Directly diagnoses over/under-confidence | Sensitive to choice of bin count $M$ and strategy |
| Intuitive diagonal target ($y = x$) | Constant base-rate predictor looks "perfect" without histogram |
| Guides exact choice of calibration method | Does not measure ranking quality by itself |

---

## 🔗 Official Documentation & References

- [Scikit-learn `calibration_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
- [Scikit-learn `CalibrationDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibrationDisplay.html)
- [Scikit-learn `CalibratedClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
- [Scikit-learn `brier_score_loss`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)
