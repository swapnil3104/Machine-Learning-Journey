# 📚 Classification Report Heatmap — Theory & Foundations

![Classification Report Heatmap](../../assets/18_classification_report_heatmap.png)

## 1. Definition

A **Classification Report Heatmap** is a structured 2D matrix visualization encoding per-class **Precision**, **Recall**, and **F1-score** (plus `macro avg` and `weighted avg`) as color-coded cells derived from a One-vs-Rest decomposition of a discrete classifier's confusion matrix.

---

## 2. Why It Matters

- **Scalable multi-class triage:** Summarizes 5–30 classes cleanly without requiring quadratic $K^2$ confusion matrix cells.
- **Instant bottleneck spotting:** Human pre-attentive visual perception catches low-contrast outlier cells much faster than scanning raw floating-point numbers.
- **Separates precision vs. recall failures:** Shows whether a weak class suffers from *missed detections* (low Recall) or *false alarms* (low Precision).

---

## 3. Information Represented

- **Rows:** Individual classes plus aggregate summary rows (`macro avg`, `weighted avg`).
- **Columns:** Evaluation metrics (`precision`, `recall`, `f1-score`).
- **Cell color & text:** Exact metric score in `[0, 1]`.
- **Optional row label / side column:** Class `support` (true count $n_k$).

---

## 4. Axes & Layout

- **Y-Axis:** Class names (optionally annotated with `(n=support)`), followed by aggregate rows separated by a horizontal divider.
- **X-Axis:** `precision`, `recall`, `f1-score`.

---

## 5. Components & Terminology

| Term | Formula / Meaning |
| :--- | :--- |
| **Per-Class Precision** | $TP_k / (TP_k + FP_k)$ |
| **Per-Class Recall** | $TP_k / (TP_k + FN_k)$ |
| **Per-Class F1-Score** | Harmonic mean of class Precision and Recall |
| **Support ($n_k$)** | Number of true occurrences of class $k$ in `y_true` |
| **Macro Avg** | Unweighted arithmetic mean across all $K$ classes |
| **Weighted Avg** | Support-weighted mean across all $K$ classes |

---

## 6. Mathematical Formulas

One-vs-Rest transformation for class $k$ from the $K \times K$ confusion matrix $C$:

$$
TP_k = C_{k,k}, \qquad FP_k = \sum_{i \ne k} C_{i,k}, \qquad FN_k = \sum_{j \ne k} C_{k,j}
$$

Support of class $k$:

$$
n_k = TP_k + FN_k = \sum_{j=1}^{K} C_{k,j}
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** A compact multi-outcome contingency summary showing class-conditional Positive Predictive Value and Sensitivity across strata.
- **Machine Learning view:** A post-prediction audit table checking fairness/consistency across classes before promotion to production.

---

## 8. Assumptions

1. Single fixed decision rule / argmax prediction (`y_pred`).
2. Mutually exclusive classes (or clearly labeled multi-label mode with `samples avg` / `micro avg`).
3. Color scale locked to `[0, 1]` with `support` excluded from color mapping.

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Instantly highlights failing classes | Does **not** show *which* classes are confused with each other |
| Cleaner than raw text tables for reports/slides | Reflects only one threshold / argmax rule |
| Directly reveals macro vs. weighted imbalance | Gets tall/cramped when $K > 40$ classes |

---

## 🔗 Official Documentation & References

- [Scikit-learn `classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
- [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
