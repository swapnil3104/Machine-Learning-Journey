# 🌐 Best Websites for Interactive ML Graph Simulations

<div align="center">

![Interactive ML](https://img.shields.io/badge/Interactive-ML_Playgrounds-2563EB?style=for-the-badge)
![Visual Learning](https://img.shields.io/badge/Focus-Graph_Simulations-059669?style=for-the-badge)
![Resources](https://img.shields.io/badge/Curated_Sites-5-F59E0B?style=for-the-badge)

**A curated guide to the best browser-based interactive simulators for exploring Confusion Matrices, ROC/PR Curves, Calibration, Clustering, Dimensionality Reduction, Explainable AI, and end-to-end ML workflows.**

</div>

---

## 📑 Table of Contents

- [1. ⚡ Quick Comparison Table](#1--quick-comparison-table)
- [2. 🗺️ Which Simulator Should You Use?](#2-️-which-simulator-should-you-use)
- [3. 🏆 Top 5 ML Graph Simulation Websites](#3--top-5-ml-graph-simulation-websites)
  - [3.1 EngineersOfAI – Interactive ML Playground](#31-engineersofai--interactive-ml-playground)
  - [3.2 Insper ML Playground](#32-insper-ml-playground)
  - [3.3 PREDICTOR Dashboard](#33-predictor-dashboard)
  - [3.4 Confusion Matrix Threshold Lab](#34-confusion-matrix-threshold-lab)
  - [3.5 Google Teachable Machine](#35-google-teachable-machine)
- [4. 🎯 Recommended Learning Workflow](#4--recommended-learning-workflow)
- [5. 🔗 Related Repository Guides](#5--related-repository-guides)

---

## 1. ⚡ Quick Comparison Table

| # | Website | Best For | Key Interactive Graphs & Tools | Skill Level | Link |
| :-: | :--- | :--- | :--- | :-: | :-: |
| **1** | **EngineersOfAI – Interactive ML Playground** | Best overall concept learning | Confusion Matrix, ROC, Logistic Reg, SVM, Trees, K-Means, t-SNE, UMAP, SHAP, LIME, Neural Nets | Beginner – Advanced | [Open Site](https://engineersofai.com/playground) |
| **2** | **Insper ML Playground** | End-to-end ML workflow | EDA plots, Confusion Matrix, ROC / PR Curves, Feature Importance, PCA, Evaluation | Beginner – Intermediate | [Open Site](https://insper.github.io/ML/playground/) |
| **3** | **PREDICTOR Dashboard** | Deep classification curve analysis | Interactive ROC, Precision-Recall, Confusion Matrix, Calibration Curve, Threshold Slider | Intermediate | [Open Site](https://apps.datasciencedynamics.com/predictor/) |
| **4** | **Confusion Matrix Threshold Lab** | Mastering threshold trade-offs | Dynamic TP/FP/TN/FN counts, live Precision, Recall, F1 & Accuracy updates | Beginner | [Open Site](https://www.mysimulator.uk/machine-learning/model-evaluation-metrics/) |
| **5** | **Google Teachable Machine** | Hands-on data & model experiments | Image, Audio, and Pose training, live prediction confidence testing | Beginner | [Open Site](https://teachablemachine.withgoogle.com/) |

---

## 2. 🗺️ Which Simulator Should You Use?

```mermaid
flowchart TD
    Q["What do you want to visualize interactively?"] --> A["Thresholds & TP/FP/TN/FN basics"]
    Q --> B["ROC, PR & Calibration curves"]
    Q --> C["Full ML workflow (EDA → PCA → Eval)"]
    Q --> D["All-in-one (Models, Clustering, XAI)"]
    Q --> E["No-code image/audio/pose training"]

    A --> A1["Confusion Matrix Threshold Lab"]
    B --> B1["PREDICTOR Dashboard"]
    C --> C1["Insper ML Playground"]
    D --> D1["EngineersOfAI Playground"]
    E --> E1["Google Teachable Machine"]
```

---

## 3. 🏆 Top 5 ML Graph Simulation Websites

### 3.1 EngineersOfAI – Interactive ML Playground

![EngineersOfAI – Interactive ML Playground](https://images.openai.com/static-rsc-4/zAUW937XBRJsHAZJvPCKd_90T-2_R9i_zqvvNnOZSiCBJdbXxiQDj9montuhYpRuNWIHtbx61QBErGQbkW3FQcjFuCK_5UND8szdIFojdCyLtEVZbp5CAnXKm-vzX0oascPTulHc0gBefFMDphBcg26MST2WQ3Tdt5XT_0qeJD0?purpose=inline)

- **URL:** [https://engineersofai.com/playground](https://engineersofai.com/playground)
- **Badge:** 🏆 Best Overall
- **Key Features:**
  - Confusion Matrix and ROC Curve
  - Logistic Regression, SVM, and Decision Trees
  - K-Means Clustering, t-SNE, and UMAP
  - SHAP, LIME, and Neural Networks
- **Why It's Great:** Covers almost every core pillar of Machine Learning in one interactive playground—ideal for building visual intuition before diving into code.
- **Pair With Repo Guides:** [Classification](./02_Classification/README.md) • [Clustering](./05_Clustering/README.md) • [Dimensionality Reduction](./06_Dimensionality_Reduction/README.md) • [Explainability](./07_Feature_Importance_and_Explainability/README.md)

---

### 3.2 Insper ML Playground

![Insper ML Playground](https://images.openai.com/static-rsc-4/5HaYsKv_Jn3GSVBoK1XSvdXrkawaX--UHuETzuG7CvKzPt70XeYXqCHyEOAR-0k9xBLBbsE9xLRWpy88H3W4rEt2joWEjEZfDsM1lQe_VVPUEoiIAsMtArwn-jZeqIYuJtjzug5EqQcGFzb_EIV0NiHvCEt_-aHg_jtzrDjtBrQ?purpose=inline)

- **URL:** [https://insper.github.io/ML/playground/](https://insper.github.io/ML/playground/)
- **Badge:** 🔄 Best for Complete ML Workflows
- **Key Features:**
  - Exploratory Data Analysis (EDA) and data visualization
  - Confusion Matrix and ROC / Precision-Recall curves
  - Feature Importance visualization
  - PCA projection and model evaluation
- **Why It's Great:** Lets you step through an entire ML pipeline interactively so you can see how preprocessing, dimensionality reduction, and evaluation connect together.
- **Pair With Repo Guides:** [Data Exploration](./01_Data_Exploration/README.md) • [PCA 2D Visualization](./06_Dimensionality_Reduction/03_PCA_2D_Visualization/README.md) • [Feature Importance](./07_Feature_Importance_and_Explainability/01_Feature_Importance_Plot/README.md)

---

### 3.3 PREDICTOR Dashboard

![PREDICTOR Dashboard](https://images.openai.com/static-rsc-4/0eCVcaMUDld-ODjwQh3JgNyjyHU0V5_TMkBDyqAPC27dk6JvFFDZrDTZNh5jVnASFs0U9K5RXh4LIbec_gpN303I2s1SQ_0VxyYMaRPDYXQ8s4NBJ3d__fL3x4UyEIwJCbo8cnxU1DCUVrcerPqfBfh3kr58KBDrhOIk2fl60vs?purpose=inline)

- **URL:** [https://apps.datasciencedynamics.com/predictor/](https://apps.datasciencedynamics.com/predictor/)
- **Badge:** 📈 Best for Classification Graph Analysis
- **Key Features:**
  - Interactive ROC Curve
  - Precision-Recall (PR) Curve
  - Confusion Matrix
  - Calibration Curve (Reliability Diagram)
  - Real-time decision threshold adjustment
- **Why It's Great:** Combines ranking metrics (ROC/PR), probability quality (Calibration), and threshold tuning in a single diagnostic dashboard—great for imbalanced and high-stakes classification problems.
- **Pair With Repo Guides:** [ROC Curve](./02_Classification/02_ROC_Curve/README.md) • [Precision-Recall Curve](./02_Classification/03_Precision_Recall_Curve/README.md) • [Calibration Curve](./02_Classification/07_Calibration_Curve/README.md)

---

### 3.4 Confusion Matrix Threshold Lab

![Confusion Matrix Threshold Lab](https://images.openai.com/static-rsc-4/jMHgXNapQqHQxn50Kq6C3SnkMpqOl9ctA56_nSNZVYdj8x6qSZKLEGz6BsJuxqBXnqC634PudmMPNJfM4wVRD5FQB6UJMdxzyWWBwrdgbQa13z3aVefwVFBLOAqEK7diCCswBQKXgWl912pnmtWsSRoNNksqLE1KlrbgtDUfDII?purpose=inline)

- **URL:** [https://www.mysimulator.uk/machine-learning/model-evaluation-metrics/](https://www.mysimulator.uk/machine-learning/model-evaluation-metrics/)
- **Badge:** 🎚️ Best for Metric & Threshold Intuition
- **Key Features:**
  - Drag to change the classification probability threshold
  - Live updates to **TP**, **FP**, **TN**, and **FN**
  - Instant recalculation of **Precision**, **Recall**, **F1 Score**, and **Accuracy**
- **Why It's Great:** Makes the exact trade-off between false positives and false negatives effortless to grasp in seconds—perfect for beginners and interview prep.
- **Pair With Repo Guides:** [Confusion Matrix](./02_Classification/01_Confusion_Matrix/README.md) • [Precision vs Recall](./02_Classification/04_Precision_vs_Recall/README.md) • [F1 Score Comparison](./02_Classification/05_F1_Score_Comparison/README.md)

---

### 3.5 Google Teachable Machine

![Google Teachable Machine](https://images.openai.com/static-rsc-4/nFl_waMBR58thpidjHCkXHtSTp1rOBL0IwWu3tARgNEEEXf7pxa9VjSB3ojQQeRtDlLII7CcAszC-W2FaA4iuzDeiro6TlvbmImmkoRYjaqghWeCXOH5lVTOnUbETmRkmLz6EnM7sA7jHBWCXVYkUUgdL3-dTaFUAacKJ_cdk9Y?purpose=inline)

- **URL:** [https://teachablemachine.withgoogle.com/](https://teachablemachine.withgoogle.com/)
- **Badge:** 🚀 Best for Beginner Model Experiments
- **Key Features:**
  - Train **image**, **audio**, and **pose** classification models directly in the browser
  - Test live predictions with confidence bars
  - Experiment with how data quantity, balance, and lighting/noise affect predictions
- **Why It's Great:** Zero code required to experience overfitting, class imbalance, and data-quality effects firsthand.
- **Pair With Repo Guides:** [Count Plot](./01_Data_Exploration/08_Count_Plot/README.md) • [Training vs Validation Loss](./04_Model_Training_and_Optimization/01_Training_vs_Validation_Loss/README.md)

---

## 4. 🎯 Recommended Learning Workflow

1. **Start with intuition:** Train a quick model in **Google Teachable Machine** to see how training data drives predictions.
2. **Master classification metrics:** Move a threshold slider in **Confusion Matrix Threshold Lab** until Precision, Recall, and F1 trade-offs click.
3. **Analyze probability curves:** Inspect ROC, PR, and Calibration curves together in **PREDICTOR Dashboard**.
4. **Connect the full pipeline:** Walk through EDA → PCA → Evaluation in **Insper ML Playground**.
5. **Explore advanced models & XAI:** Experiment with SVMs, t-SNE, UMAP, SHAP, and LIME in **EngineersOfAI Playground**.
6. **Practice in code:** Open the matching `.ipynb` notebooks inside [`ML_Visualization/`](./README.md) to reproduce every graph in Python.

---

## 5. 🔗 Related Repository Guides

- [ML Visualization Home](./README.md)
- [Complete Index of 52 Graphs](./INDEX.md)
- [Graph Selection Guide](./GRAPH_SELECTION_GUIDE.md)
- [ML Visualization Cheat Sheet](./ML_VISUALIZATION_CHEATSHEET.md)

---

<div align="center">
  <b><a href="./README.md">⬅️ Back to ML Visualization README</a></b>
</div>
