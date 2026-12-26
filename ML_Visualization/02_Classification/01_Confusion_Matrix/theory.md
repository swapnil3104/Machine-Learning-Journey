# 📚 Confusion Matrix — Theory & Foundations

![Confusion Matrix](../../assets/13_confusion_matrix.png)

## 1. Definition

A **Confusion Matrix** (also called an **error matrix**) is a contingency table that summarizes the performance of a supervised classification algorithm by counting how often instances of true class $i$ are predicted as class $j$. For $K$ distinct classes, the matrix $C \in \mathbb{N}^{K \times K}$ has entries:

$$
C_{i, j} = \sum_{n=1}^{N} \mathbb{I}(y_n = i \;\wedge\; \hat{y}_n = j)
$$

where $y_n$ is the ground-truth label, $\hat{y}_n$ is the predicted label, and $\mathbb{I}(\cdot)$ is the indicator function.

---

## 2. Why It Matters

- **Decomposes overall error:** Accuracy treats every mistake identically. A confusion matrix separates false alarms from missed detections and reveals asymmetric failure modes.
- **Grounds downstream metrics:** Nearly every discrete classification metric—precision, recall, specificity, F1, MCC, Cohen's kappa, and balanced accuracy—is a deterministic function of the confusion matrix cells.
- **Supports cost-sensitive decisions:** Multiplying $C$ element-wise by a business cost matrix $M$ computes total expected misclassification cost:

$$
\text{Total Cost} = \sum_{i=1}^{K} \sum_{j=1}^{K} C_{i,j} \cdot M_{i,j}
$$

---

## 3. Information Represented

- **Row sums** ($\sum_j C_{i,j}$): Actual class support (ground-truth frequency of each class).
- **Column sums** ($\sum_i C_{i,j}$): Predicted class support (how often the model predicts each class).
- **Diagonal entries** ($C_{i,i}$): Correctly classified instances.
- **Off-diagonal entries** ($C_{i,j},\; i \ne j$): Specific confusion counts (actual $i$ misclassified as $j$).

---

## 4. Axes & Layout

- **Y-Axis (Rows):** Actual / True Class labels (`y_true`).
- **X-Axis (Columns):** Predicted Class labels (`y_pred`).
- **Color Intensity:** Encodes either raw counts (`normalize=None`) or proportions (`normalize="true"`, `"pred"`, or `"all"`).

In Scikit-learn binary classification with labels `[0, 1]`:
- $C_{0,0} = TN$ (True Negative)
- $C_{0,1} = FP$ (False Positive)
- $C_{1,0} = FN$ (False Negative)
- $C_{1,1} = TP$ (True Positive)

---

## 5. Components & Terminology

| Term | Symbol | Synonym | Meaning |
| :--- | :---: | :--- | :--- |
| **True Positive** | $TP$ | Hit | Positive instance correctly predicted positive |
| **True Negative** | $TN$ | Correct rejection | Negative instance correctly predicted negative |
| **False Positive** | $FP$ | Type I error / False alarm | Negative instance incorrectly predicted positive |
| **False Negative** | $FN$ | Type II error / Miss | Positive instance incorrectly predicted negative |
| **Row Normalization** | `normalize='true'` | Recall view | Fraction of each true class predicted as each column |
| **Column Normalization** | `normalize='pred'` | Precision view | Fraction of each predicted class belonging to each true row |

---

## 6. Mathematical Formulas

Derived binary metrics:

$$
\text{TPR (Recall)} = \frac{TP}{TP + FN}, \qquad \text{FNR (Miss Rate)} = \frac{FN}{TP + FN} = 1 - \text{TPR}
$$

$$
\text{TNR (Specificity)} = \frac{TN}{TN + FP}, \qquad \text{FPR (Fall-out)} = \frac{FP}{TN + FP} = 1 - \text{TNR}
$$

$$
\text{Balanced Accuracy} = \frac{1}{2}(\text{TPR} + \text{TNR})
$$

$$
\text{Matthews Correlation Coefficient (MCC)} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
$$

---

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical view:** A $K \times K$ contingency table testing association between observed categorical outcomes and model classifications (analogous to hypothesis testing with Type I error $\alpha = \text{FPR}$ and Type II error $\beta = \text{FNR}$).
- **Machine Learning view:** A fixed-threshold diagnostic snapshot of a classifier's decision boundary on a held-out evaluation split, guiding feature engineering, resampling, label cleanup, and threshold tuning.

---

## 8. Assumptions

1. Ground-truth labels (`y_true`) are accurate and mutually exclusive (single-label classification).
2. Predicted labels (`y_pred`) are produced at a single fixed decision rule or threshold.
3. Evaluation samples are independent and representative of the deployment distribution.

---

## 9. Advantages & Limitations

| Advantages | Limitations |
| :--- | :--- |
| Intuitive, lossless summary of discrete errors | Reflects only **one** classification threshold |
| Works seamlessly for both binary and multi-class tasks | Unreadable for very high class counts (e.g., $K > 30$) |
| Directly supports custom business cost matrices | Ignores predicted probability confidence/calibration |
| Reveals class-pair confusions hidden by scalar metrics | Raw counts visually mask minority-class failures |

---

## 🔗 Official Documentation & References

- [Scikit-learn `confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- [Scikit-learn `ConfusionMatrixDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html)
- [Seaborn `heatmap`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
