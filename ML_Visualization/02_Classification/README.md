# 🎯 Category 02: Classification Visualizations

Welcome to **Category 02: Classification** of the ML Visualization Guide. Classification models predict discrete class labels or class probabilities—from spam detection and medical diagnosis to fraud screening and customer churn targeting. Evaluating these models requires looking far beyond a single accuracy score.

This category covers **8 essential classification visualizations** that help you diagnose error types, tune decision thresholds, handle class imbalance, verify probability calibration, and quantify business targeting value.

---

## 📑 Table of Contents

- [🗺️ Navigation Table](#️-navigation-table)
- [🧭 Evaluation Workflow Diagram](#-evaluation-workflow-diagram)
- [📚 Summary of All 8 Classification Graphs](#-summary-of-all-8-classification-graphs)
- [⚡ Quick Graph Selection Guide](#-quick-graph-selection-guide)
- [🔗 Cross-Category Connections](#-cross-category-connections)

---

## 🗺️ Navigation Table

| # | Visualization | Documentation | Theory | Interpretation | Notebook | Asset |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 13 | **Confusion Matrix** | [README](./01_Confusion_Matrix/README.md) | [Theory](./01_Confusion_Matrix/theory.md) | [Interpretation](./01_Confusion_Matrix/interpretation.md) | [Notebook](./01_Confusion_Matrix/confusion_matrix.ipynb) | [`13_confusion_matrix.png`](../assets/13_confusion_matrix.png) |
| 14 | **ROC Curve** | [README](./02_ROC_Curve/README.md) | [Theory](./02_ROC_Curve/theory.md) | [Interpretation](./02_ROC_Curve/interpretation.md) | [Notebook](./02_ROC_Curve/roc_curve.ipynb) | [`14_roc_curve.png`](../assets/14_roc_curve.png) |
| 15 | **Precision-Recall Curve** | [README](./03_Precision_Recall_Curve/README.md) | [Theory](./03_Precision_Recall_Curve/theory.md) | [Interpretation](./03_Precision_Recall_Curve/interpretation.md) | [Notebook](./03_Precision_Recall_Curve/precision_recall_curve.ipynb) | [`15_precision_recall_curve.png`](../assets/15_precision_recall_curve.png) |
| 16 | **Precision vs Recall** | [README](./04_Precision_vs_Recall/README.md) | [Theory](./04_Precision_vs_Recall/theory.md) | [Interpretation](./04_Precision_vs_Recall/interpretation.md) | [Notebook](./04_Precision_vs_Recall/precision_vs_recall.ipynb) | [`16_precision_vs_recall.png`](../assets/16_precision_vs_recall.png) |
| 17 | **F1 Score Comparison** | [README](./05_F1_Score_Comparison/README.md) | [Theory](./05_F1_Score_Comparison/theory.md) | [Interpretation](./05_F1_Score_Comparison/interpretation.md) | [Notebook](./05_F1_Score_Comparison/f1_score_comparison.ipynb) | [`17_f1_score_comparison.png`](../assets/17_f1_score_comparison.png) |
| 18 | **Classification Report Heatmap** | [README](./06_Classification_Report_Heatmap/README.md) | [Theory](./06_Classification_Report_Heatmap/theory.md) | [Interpretation](./06_Classification_Report_Heatmap/interpretation.md) | [Notebook](./06_Classification_Report_Heatmap/classification_report_heatmap.ipynb) | [`18_classification_report_heatmap.png`](../assets/18_classification_report_heatmap.png) |
| 19 | **Calibration Curve** | [README](./07_Calibration_Curve/README.md) | [Theory](./07_Calibration_Curve/theory.md) | [Interpretation](./07_Calibration_Curve/interpretation.md) | [Notebook](./07_Calibration_Curve/calibration_curve.ipynb) | [`19_calibration_curve.png`](../assets/19_calibration_curve.png) |
| 20 | **Lift and Gain Charts** | [README](./08_Lift_and_Gain_Charts/README.md) | [Theory](./08_Lift_and_Gain_Charts/theory.md) | [Interpretation](./08_Lift_and_Gain_Charts/interpretation.md) | [Notebook](./08_Lift_and_Gain_Charts/lift_and_gain_charts.ipynb) | [`20_lift_and_gain_charts.png`](../assets/20_lift_and_gain_charts.png) |

---

## 🧭 Evaluation Workflow Diagram

```mermaid
flowchart TD
    A["Trained Classifier (Hard Labels & Probabilities)"] --> B{"What do you need to evaluate?"}
    B -->|"Exact Error Counts"| C["01. Confusion Matrix"]
    B -->|"Multi-Class Per-Class Metrics"| D["06. Classification Report Heatmap"]
    B -->|"Model Ranking (Balanced Data)"| E["02. ROC Curve & AUC"]
    B -->|"Model Ranking (Imbalanced Data)"| F["03. Precision-Recall Curve & AP"]
    B -->|"Threshold Tuning"| G["04. Precision vs Recall vs Threshold"]
    B -->|"Model Selection Summary"| H["05. F1 Score Comparison"]
    B -->|"Probability Reliability"| I["07. Calibration Curve"]
    B -->|"Business Targeting & ROI"| J["08. Lift and Gain Charts"]

    E --> G
    F --> G
    G --> C
    C --> D
    I --> J
```

---

## 📚 Summary of All 8 Classification Graphs

### 1. [Confusion Matrix](./01_Confusion_Matrix/README.md)
Cross-tabulates actual class labels against predicted class labels into True Positives (`TP`), True Negatives (`TN`), False Positives (`FP`), and False Negatives (`FN`)—or full $K \times K$ grids for multi-class problems. It is the atomic building block from which accuracy, precision, recall, specificity, and F1 are derived.

### 2. [ROC Curve](./02_ROC_Curve/README.md)
Plots the True Positive Rate (Recall) against the False Positive Rate across every possible classification threshold. Summarized by **AUC-ROC**, it measures a classifier's threshold-independent ranking ability—best suited for reasonably balanced datasets where both classes matter.

### 3. [Precision-Recall Curve](./03_Precision_Recall_Curve/README.md)
Plots Precision against Recall across thresholds and is summarized by **Average Precision (AP)**. Unlike ROC curves, it ignores True Negatives, making it the gold standard for **highly imbalanced** tasks like fraud detection, rare disease screening, and anomaly detection.

### 4. [Precision vs Recall](./04_Precision_vs_Recall/README.md)
Displays Precision and Recall explicitly as functions of the **decision threshold** $t \in [0, 1]$ (or directly contrasts their trade-off). Essential for picking an operating point that aligns with asymmetric error costs (e.g., minimizing missed cancer cases vs. minimizing false spam flags).

### 5. [F1 Score Comparison](./05_F1_Score_Comparison/README.md)
Compares multiple classifiers (or hyperparameter/threshold variants) using the harmonic mean of Precision and Recall. Ideal for concise side-by-side model selection when comparing algorithms on imbalanced or multi-class benchmarks.

### 6. [Classification Report Heatmap](./06_Classification_Report_Heatmap/README.md)
Visualizes Scikit-learn's `classification_report` (Precision, Recall, F1-score, and Support) as a color-coded matrix across every class plus macro and weighted averages. Instantly reveals weak minority classes in multi-class pipelines.

### 7. [Calibration Curve](./07_Calibration_Curve/README.md)
Also known as a reliability diagram, it compares predicted probabilities against observed positive event frequencies across probability bins. Crucial whenever predicted probabilities feed directly into expected-value decisions, risk scoring, or insurance pricing.

### 8. [Lift and Gain Charts](./08_Lift_and_Gain_Charts/README.md)
Translates classifier rankings into business impact: **Cumulative Gain** shows the share of all positives captured by targeting the top $p\%$ of scored records, while **Lift** shows how many times better the model is than random selection at each decile.

---

## ⚡ Quick Graph Selection Guide

| Scenario / Question | Best Graph(s) |
| :--- | :--- |
| "Are we making more False Positives or False Negatives?" | Confusion Matrix |
| "Which classes are failing in a 10-class classifier?" | Classification Report Heatmap |
| "How well does my model rank balanced binary outcomes?" | ROC Curve |
| "Positive class is only 1% of the data—which model is best?" | Precision-Recall Curve |
| "What probability threshold should I deploy in production?" | Precision vs Recall |
| "Which of 5 candidate models has the best balance of P & R?" | F1 Score Comparison |
| "When the model predicts 0.80 probability, does it happen 80% of the time?" | Calibration Curve |
| "If marketing can only contact the top 20% of leads, how many buyers do we reach?" | Lift and Gain Charts |

---

## 🔗 Cross-Category Connections

- **Before Classification Evaluation:** Check class imbalance with [Count Plot](../01_Data_Exploration/08_Count_Plot/README.md) and feature distributions with [Histogram](../01_Data_Exploration/01_Histogram/README.md) and [Correlation Heatmap](../01_Data_Exploration/07_Correlation_Heatmap/README.md).
- **Alongside Training:** Monitor overfitting and convergence using [Training vs Validation Accuracy](../04_Model_Training_and_Optimization/02_Training_vs_Validation_Accuracy/README.md) and [Training vs Validation Loss](../04_Model_Training_and_Optimization/01_Training_vs_Validation_Loss/README.md).
- **After Model Selection:** Explain why the model makes specific classifications with [SHAP Summary Plot](../07_Feature_Importance_and_Explainability/03_SHAP_Summary_Plot/README.md) and [Feature Importance Plot](../07_Feature_Importance_and_Explainability/01_Feature_Importance_Plot/README.md).
- **Full Repository Index:** Return to [ML Visualization Index](../INDEX.md).
