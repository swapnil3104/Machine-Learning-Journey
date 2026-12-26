# 📚 F1 Score Comparison — Theory & Foundations

![F1 Score Comparison](../../assets/17_f1_score_comparison.png)

## 1. Definition

The **F1 Score Comparison** visualization is a comparative bar (or dot/interval) chart summarizing the $F_1$ score across multiple classification models, pipeline variants, or hyperparameter settings. The $F_1$ score is the **harmonic mean** of Precision ($P$) and Recall ($R$).

---

## 2. Why It Matters

- **Prevents extreme metric gaming:** Unlike accuracy or arithmetic averaging, $F_1$ cannot be inflated by predicting only the majority class or flagging everything positive.
- **Fair multi-model benchmarking:** Placing models on a common axis (ideally with CV standard deviations) clarifies whether differences are meaningful or pure noise.
- **Supports flexible cost weighting:** Generalizes cleanly to $F_\beta$ when Recall or Precision is more valuable.

---

## 3. Information Represented

- **Bar length / height:** Mean $F_1$ score in `[0, 1]`.
- **Error bars (recommended):** Standard deviation or 95% confidence interval across cross-validation folds.
- **Category labels:** Model family, preprocessing variant, or averaging method (`macro`, `micro`, `weighted`).

---

## 4. Axes & Layout

- **Category Axis:** Model names or experimental configurations (sorted by performance).
- **Metric Axis:** $F_1$ score ranging `[0, 1]` (or zoomed carefully with clear axis labeling).

---

## 5. Components & Terminology

| Term | Meaning |
| :--- | :--- |
| **Harmonic Mean** | $\frac{2}{\frac{1}{P} + \frac{1}{R}}$; dominated by the smaller of $P$ and $R$. |
| **$F_1$ (Balanced)** | Equal weight ($\beta = 1$) on Precision and Recall. |
| **$F_2$** | Weights Recall 2× more heavily than Precision. |
| **$F_{0.5}$** | Weights Precision 2× more heavily than Recall. |
| **Dice Coefficient** | Mathematically identical to $F_1$ (widely used in image segmentation). |

---

## 6. Mathematical Formulas

$$
F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}} = \frac{2PR}{P + R} = \frac{2TP}{2TP + FP + FN}
$$

Relationship between **Micro-F1** and Accuracy in single-label multi-class classification:

$$
F_{1,\text{micro}} = \frac{2 \sum_k TP_k}{2 \sum_k TP_k + \sum_k FP_k + \sum_k FN_k} = \text{Accuracy}
$$

*(Because every single-label misclassification counts as both one FP for the predicted class and one FN for the true class.)*

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** A composite measure balancing positive predictive value and sensitivity without requiring a count of true negatives (useful in retrieval where `TN` is huge or ill-defined).
- **Machine Learning view:** A concise single-number selection criterion used inside cross-validation, AutoML leaderboards, and hyperparameter tuning (`scoring="f1_macro"`).

---

## 8. Assumptions

1. All compared models are evaluated on the **exact same CV splits / test set**.
2. Decision thresholds are consistent or each model's threshold is tuned strictly on validation folds.
3. Precision and Recall carry equal importance (if not, switch to $F_\beta$ or a cost matrix).

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Simple, single-number model comparison | Hides exact FP vs. FN trade-off |
| Resistant to majority-class accuracy paradox | Ignores True Negatives (`TN`) completely |
| Works for binary, multi-class, and multi-label | Depends on a fixed classification threshold |
| Easy to pair with CV variance error bars | Sensitive to arbitrary equal weighting of P & R |

---

## 🔗 Official Documentation & References

- [Scikit-learn `f1_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Scikit-learn `fbeta_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)
