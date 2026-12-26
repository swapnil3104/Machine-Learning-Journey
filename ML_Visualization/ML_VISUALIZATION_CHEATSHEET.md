# ⚡ ML Visualization Cheat Sheet

A rapid-revision reference for formulas, Python APIs, and good vs bad diagnostic patterns across all 7 categories.

---

## 1. 📐 Core Formulas

### Data Exploration
- **Kernel Density Estimator**:
$$
\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)
$$
- **Interquartile Range (IQR) Outlier Fences**:
$$
\text{Lower} = Q_1 - 1.5 \cdot \text{IQR}, \quad \text{Upper} = Q_3 + 1.5 \cdot \text{IQR}
$$
- **Pearson Correlation**:
$$
r_{xy} = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2}\sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
$$

### Classification
- **Precision, Recall, F1**:
$$
\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$
- **ROC Coordinates**:
$$
\text{TPR} = \frac{TP}{TP + FN}, \quad \text{FPR} = \frac{FP}{FP + TN}
$$

### Regression
- **Residual**:
$$
e_i = y_i - \hat{y}_i
$$
- **Coefficient of Determination ($R^2$) & RMSE**:
$$
R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}
$$

### Clustering & Dimensionality Reduction
- **K-Means Inertia (WCSS)**:
$$
J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|^2
$$
- **Silhouette Coefficient**:
$$
s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}
$$
- **PCA Explained Variance Ratio**:
$$
\text{EVR}_k = \frac{\lambda_k}{\sum_{j=1}^{p} \lambda_j}
$$

---

## 2. 🛠️ Quick Python API Reference

| Graph | Primary Call |
| :--- | :--- |
| Histogram | `sns.histplot(data=df, x="col", bins=30, kde=True)` |
| KDE Plot | `sns.kdeplot(data=df, x="col", hue="cls", fill=True)` |
| Box / Violin | `sns.boxplot(...)` / `sns.violinplot(..., inner="quartile")` |
| Scatter / Pair / Heatmap | `sns.scatterplot(...)` / `sns.pairplot(...)` / `sns.heatmap(df.corr(), annot=True)` |
| ECDF / Q-Q | `sns.ecdfplot(...)` / `scipy.stats.probplot(x, dist="norm", plot=ax)` |
| Confusion Matrix | `ConfusionMatrixDisplay.from_predictions(y_true, y_pred)` |
| ROC / PR Curve | `RocCurveDisplay.from_predictions(...)` / `PrecisionRecallDisplay.from_predictions(...)` |
| Calibration Curve | `CalibrationDisplay.from_predictions(y_true, y_prob, n_bins=10)` |
| Learning / Validation Curve | `sklearn.model_selection.learning_curve(...)` / `validation_curve(...)` |
| Elbow / Silhouette | `KMeans.inertia_` / `sklearn.metrics.silhouette_samples(X, labels)` |
| Dendrogram | `scipy.cluster.hierarchy.dendrogram(linkage(X, method="ward"))` |
| PCA / t-SNE / UMAP | `PCA()` / `TSNE()` / `umap.UMAP()` |
| Permutation / PDP / ICE | `permutation_importance(...)` / `PartialDependenceDisplay.from_estimator(...)` |
| SHAP / LIME | `shap.summary_plot(...)` / `lime_tabular.LimeTabularExplainer(...)` |

---

## 3. ✅ Good vs ❌ Bad Visual Signals

| Graph | ✅ Healthy Pattern | ❌ Warning Sign |
| :--- | :--- | :--- |
| Residual Plot | Random cloud around $0$ | Funnel shape (heteroscedasticity) or curve (non-linearity) |
| Loss Curves | Train & Val drop and converge closely | Train drops while Val rises (overfitting) |
| ROC Curve | Hugs top-left corner ($\text{AUC} \gg 0.5$) | Diagonal line (random guessing) |
| Calibration Curve | Follows $y = x$ diagonal | S-curve (underconfident) or flat extremes (overconfident) |
| Silhouette Plot | Wide, uniform blades above average | Negative spikes or uneven cluster widths |
| Q-Q Plot | Points tightly along the 45° line | Heavy S-curve (skew) or splayed tails (outliers) |
