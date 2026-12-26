# 📘 Theory: Cross-Validation Score Plot

![Cross-Validation Score Plot](../../assets/32_cross_validation_score_plot.png)

## 1. Definition

A **Cross-Validation Score Plot** displays the individual out-of-fold evaluation scores obtained during $K$-fold (or repeated/grouped/time-series) cross-validation—typically visualized as a fold-by-fold bar chart with mean/std bands or as boxplots/violin plots with individual fold points overlaid across multiple models.

## 2. Why It Is Important

A single train/test split is sensitive to **split luck**: changing `random_state` can easily shift accuracy by several percentage points on small-to-medium datasets. Cross-validation averages over $K$ rotating validation folds, and plotting the **full distribution** of fold scores exposes **variance, skewness, and outlier folds** that a single scalar summary conceals.

## 3. Information Represented

| Element | Meaning |
|---|---|
| **Individual bar / dot** | Exact out-of-sample metric $S^{(k)}$ on fold $k$. |
| **Horizontal line / median** | Central tendency across folds. |
| **Shaded band / IQR box** | Inter-fold spread (estimation variance & split sensitivity). |
| **Outlier fold dot** | Potentially difficult, corrupted, or distribution-shifted subset of rows. |
| **Vertical ordering (multi-model)** | Relative performance ranking across candidate algorithms. |

## 4. Axes Definition

- **Single-Model Fold Plot:**
  - **X-Axis:** Fold index $k \in \{1, 2, \dots, K\}$ (or chronological window for `TimeSeriesSplit`).
  - **Y-Axis:** Evaluation metric (Accuracy, ROC-AUC, F1, $R^2$, RMSE, Log-Loss).
- **Multi-Model Comparison Plot:**
  - **X-Axis:** Model / pipeline name (often sorted by median or mean score).
  - **Y-Axis:** Distribution of fold scores across identical CV splits.

## 5. Key Components & Terminology

- **K-Fold CV:** Dataset partitioned into $K$ disjoint equal-sized folds; each fold serves once as validation.
- **Stratified K-Fold:** Preserves class label proportions inside every fold (essential for imbalanced classification).
- **Group K-Fold:** Guarantees all rows from the same entity/user/patient reside strictly in either train or val.
- **TimeSeriesSplit:** Expanding/rolling window preventing future-to-past leakage.
- **Repeated K-Fold:** Repeats K-fold $R$ times with different random shuffles ($R \times K$ total scores).

## 6. Mathematical Formulation

Given dataset $\mathcal{D}$ partitioned into $K$ disjoint folds $\{\mathcal{D}_1, \dots, \mathcal{D}_K\}$, fold $k$ trains estimator $\hat{h}^{(-k)}$ on $\mathcal{D} \setminus \mathcal{D}_k$ and evaluates on $\mathcal{D}_k$:

$$S^{(k)} = \text{Metric}\!\left(\mathcal{D}_k, \; \hat{h}^{(-k)}\right)$$

The CV mean and sample standard deviation are:

$$\bar{S}_{\text{CV}} = \frac{1}{K} \sum_{k=1}^{K} S^{(k)}, \qquad s_{\text{CV}} = \sqrt{\frac{1}{K - 1} \sum_{k=1}^{K} \big(S^{(k)} - \bar{S}_{\text{CV}}\big)^2}$$

For **paired model comparison** on identical folds, note that standard independent $t$-tests are invalid because training sets overlap by $(K-2)/(K-1)$. Nadeau & Bengio's **corrected resampled $t$-statistic** accounts for correlation across folds:

$$t_{\text{corr}} = \frac{\bar{d}}{\sqrt{\left(\frac{1}{K} + \frac{n_{\text{val}}}{n_{\text{train}}}\right) s_d^2}}$$

where $d^{(k)} = S_A^{(k)} - S_B^{(k)}$ are paired fold differences.

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical Perspective:** Cross-validation scores are **dependent random variables** (since training sets overlap heavily across folds), so naive confidence intervals underestimate true variance. Plotting the empirical fold distribution avoids over-claiming statistical certainty.
- **ML Perspective:** Tests **robustness to data perturbation** and provides a fair, leak-free leaderboard across diverse model families.

## 8. Assumptions

1. **Independence across split units** (rows, groups, or time blocks depending on CV scheme).
2. **All preprocessing** (imputation, scaling, feature selection, oversampling like SMOTE) occurs strictly inside each training fold via `Pipeline`.
3. **Identical CV splits** are used when comparing multiple models.
4. For `TimeSeriesSplit`, fold-to-fold scores are expected to vary naturally with concept drift and expanding sample size.

## 9. Advantages & Limitations

### Advantages
- Exposes **variance and outlier folds** hidden by scalar averages.
- Supports intuitive **multi-model comparisons** with zero extra math.
- Works for every supervised learning task and metric.

### Limitations
- **Folds are NOT independent**, so standard error bars can look artificially narrow.
- Computational cost scales linearly with $K$ (or $R \times K$).
- In **time-series CV**, early folds have much less training data than late folds, making raw fold averages harder to interpret without inspecting chronological order.

---

## 🔗 Official Documentation & References

- [Scikit-learn: cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- [Scikit-learn: RepeatedStratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RepeatedStratifiedKFold.html)
- [Scikit-learn User Guide: Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)
