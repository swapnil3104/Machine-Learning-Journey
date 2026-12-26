# 🧭 Graph Selection Guide

Choosing the wrong plot wastes time and hides real bugs. Use the decision flowchart and lookup tables below to select the right graph for your ML task.

---

## 1. 🌳 Visual Decision Flowchart

```mermaid
flowchart TD
    START["What is your ML goal?"] --> EDA["Explore Raw Data"]
    START --> EVAL["Evaluate a Model"]
    START --> OPT["Tune & Diagnose Training"]
    START --> UNS["Cluster / Reduce Dimensions"]
    START --> XAI["Explain Model Predictions"]

    EDA --> EDA1["1 Numerical Feature:\nHistogram, KDE, ECDF, Box, Q-Q"]
    EDA --> EDA2["1 Categorical Feature:\nCount Plot, Bar Chart"]
    EDA --> EDA3["2+ Numerical Features:\nScatter, Pair Plot, Heatmap"]

    EVAL --> CLF["Classification:\nConfusion Matrix, ROC, PR,\nThreshold, Calibration, Lift/Gain"]
    EVAL --> REG["Regression:\nActual vs Pred, Residual Plot,\nResidual Dist, Error Dist"]

    OPT --> OPT1["Loss/Accuracy Curves\nLearning & Validation Curves\nCV Scores & Hyperparam Heatmap"]

    UNS --> UNS1["Clustering: Elbow, Silhouette, Dendrogram\nDim Reduction: Scree, PCA, t-SNE, UMAP"]

    XAI --> XAI1["Global: Feature Imp, Perm Imp, SHAP Summary, PDP\nLocal: SHAP Dependence, ICE, LIME"]
```

---

## 2. 📋 Task-to-Graph Lookup Table

| Your Question | Best Graph(s) | Avoid Instead |
| :--- | :--- | :--- |
| "Is my feature skewed or multimodal?" | Histogram, KDE Plot, Violin Plot | Bar Chart, Single Mean Value |
| "Do I have extreme outliers?" | Box Plot, Scatter Plot | Mean-only summary |
| "Is my data normally distributed?" | Q-Q Plot, Residual Distribution | Pie Chart |
| "Which numeric features are collinear?" | Correlation Heatmap, Pair Plot | Separate Histograms |
| "Is my binary dataset balanced?" | Count Plot | Accuracy alone |
| "How well does my classifier work on rare positives (e.g., 1% fraud)?" | Precision-Recall Curve, Lift & Gain, Confusion Matrix | ROC Curve alone, Accuracy |
| "Are my predicted probabilities trustworthy?" | Calibration Curve | ROC Curve alone |
| "Which probability threshold should I pick?" | Precision vs Recall vs Threshold | Default 0.5 blindly |
| "Is my regression model heteroscedastic or biased?" | Residual Plot, Actual vs Predicted | $R^2$ alone |
| "Are my regression errors normally distributed?" | Residual Distribution, Q-Q Plot | Error bar of mean only |
| "Am I overfitting or underfitting?" | Training vs Validation Loss, Learning Curve | Single test score |
| "Would collecting more data help?" | Learning Curve | Validation Curve |
| "Which hyperparameter value works best?" | Validation Curve, Hyperparameter Heatmap | Single trial |
| "Is Model A stably better than Model B?" | Cross-Validation Score Plot | Single train/test split |
| "How many clusters $k$ should I use?" | Elbow Method, Silhouette Plot, Silhouette Score Comparison | Random guess |
| "How many PCA components should I keep?" | PCA Explained Variance, Scree Plot | Always keeping 2 blindly |
| "How do high-dimensional clusters separate locally?" | t-SNE, UMAP | Linear PCA 2D alone |
| "Which features matter most globally (unbiased)?" | Permutation Importance, SHAP Summary Plot | Tree MDI alone on high-cardinality features |
| "Why did the model predict X for *this* single customer?" | LIME Explanation, SHAP Waterfall/Force (see SHAP docs) | Global Feature Importance |
| "Does a feature affect all instances the same way?" | ICE Plot, SHAP Dependence Plot | PDP alone (hides heterogeneity) |
