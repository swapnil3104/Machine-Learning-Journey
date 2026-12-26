# 🏋️ Category 04: Model Training and Optimization

> Diagnose how your model learns, generalize beyond the training set, tune hyperparameters rigorously, and understand optimization dynamics.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Navigation Table](#-navigation-table)
- [Diagnostic Workflow](#-diagnostic-workflow)
- [Summary of All 7 Graphs](#-summary-of-all-7-graphs)
- [Quick Comparison: Which Graph Should I Use?](#-quick-comparison-which-graph-should-i-use)
- [Common Prerequisites](#-common-prerequisites)

---

## 🎯 Overview

Training a machine learning model is not just about calling `.fit()` and inspecting a single test score. To build reliable, generalizable models, practitioners must observe **how loss and accuracy evolve over iterations**, **whether more data will help**, **how sensitive the model is to hyperparameters**, **how stable performance is across data splits**, and **how the optimizer navigates the loss landscape**.

This category brings together the **7 core diagnostic visualizations** used throughout model training, hyperparameter tuning, and optimization.

---

## 🧭 Navigation Table

| # | Visualization | Folder | Notebook | Primary Question Answered |
|---|---|---|---|---|
| 01 | **Training vs Validation Loss** | [01_Training_vs_Validation_Loss](./01_Training_vs_Validation_Loss/README.md) | [training_vs_validation_loss.ipynb](./01_Training_vs_Validation_Loss/training_vs_validation_loss.ipynb) | Is the model converging, overfitting, or underfitting across epochs? |
| 02 | **Training vs Validation Accuracy** | [02_Training_vs_Validation_Accuracy](./02_Training_vs_Validation_Accuracy/README.md) | [training_vs_validation_accuracy.ipynb](./02_Training_vs_Validation_Accuracy/training_vs_validation_accuracy.ipynb) | How does classification accuracy progress and generalize per epoch? |
| 03 | **Learning Curve** | [03_Learning_Curve](./03_Learning_Curve/README.md) | [learning_curve.ipynb](./03_Learning_Curve/learning_curve.ipynb) | Will collecting more training data improve model performance? |
| 04 | **Validation Curve** | [04_Validation_Curve](./04_Validation_Curve/README.md) | [validation_curve.ipynb](./04_Validation_Curve/validation_curve.ipynb) | What is the sweet spot for a single hyperparameter (bias vs variance)? |
| 05 | **Hyperparameter Comparison** | [05_Hyperparameter_Comparison](./05_Hyperparameter_Comparison/README.md) | [hyperparameter_comparison.ipynb](./05_Hyperparameter_Comparison/hyperparameter_comparison.ipynb) | Which combination of hyperparameters performs best and most robustly? |
| 06 | **Cross-Validation Score Plot** | [06_Cross_Validation_Score_Plot](./06_Cross_Validation_Score_Plot/README.md) | [cross_validation_score_plot.ipynb](./06_Cross_Validation_Score_Plot/cross_validation_score_plot.ipynb) | How consistent is model performance across different folds/splits? |
| 07 | **Gradient Descent Convergence** | [07_Gradient_Descent_Convergence](./07_Gradient_Descent_Convergence/README.md) | [gradient_descent_convergence.ipynb](./07_Gradient_Descent_Convergence/gradient_descent_convergence.ipynb) | Is the learning rate and optimizer converging smoothly to a minimum? |

---

## 🔄 Diagnostic Workflow

```mermaid
flowchart TD
    A["Start Model Training"] --> B["07 Gradient Descent Convergence<br/>Check optimizer & learning rate"]
    B --> C["01 Training vs Validation Loss<br/>& 02 Accuracy Curves"]
    C --> D{"Generalization Gap?"}
    D -- "Both curves poor (High Bias)" --> E["03 Learning Curve<br/>Confirm underfitting"]
    E --> F["Increase capacity / features"]
    D -- "Train >> Val (High Variance)" --> G["03 Learning Curve<br/>More data or regularization?"]
    G --> H["04 Validation Curve<br/>Tune single hyperparameter"]
    H --> I["05 Hyperparameter Comparison<br/>Grid / Random search"]
    I --> J["06 Cross-Validation Score Plot<br/>Verify stability across folds"]
    D -- "Small gap & strong Val" --> J
    J --> K["Final Holdout Evaluation"]
```

---

## 📊 Summary of All 7 Graphs

### 1. [Training vs Validation Loss](./01_Training_vs_Validation_Loss/README.md)
Tracks the objective function (e.g., Log-Loss, MSE, Cross-Entropy) on both training and validation splits over training epochs or boosting rounds. It is the **primary early-stopping and overfitting detector**.

### 2. [Training vs Validation Accuracy](./02_Training_vs_Validation_Accuracy/README.md)
Monitors the proportion of correct classifications on training and validation sets over epochs. Paired with loss curves, it highlights **calibration drift**—when accuracy plateaus while loss continues to rise.

### 3. [Learning Curve](./03_Learning_Curve/README.md)
Plots training and cross-validation scores as a function of **training set size**. Distinguishes between **high bias** (both curves converge at a low score) and **high variance** (wide persistent gap), guiding whether to collect more data or change model complexity.

### 4. [Validation Curve](./04_Validation_Curve/README.md)
Plots training and cross-validation scores against values of a **single hyperparameter** (e.g., `max_depth`, `C`, `alpha`, `gamma`). Reveals the exact bias-variance trade-off boundary and the optimal complexity region.

### 5. [Hyperparameter Comparison](./05_Hyperparameter_Comparison/README.md)
Compares performance across **multiple hyperparameter configurations** simultaneously using heatmaps, bar charts with error bars, or parallel coordinates. Helps identify not just the single highest-scoring setting, but **broad, stable plateaus** of high performance.

### 6. [Cross-Validation Score Plot](./06_Cross_Validation_Score_Plot/README.md)
Displays fold-by-fold scores alongside the mean and standard deviation for one or more models. Surfaces **high variance across splits**, outlier folds, data leakage hints, and supports fair statistical model comparison.

### 7. [Gradient Descent Convergence](./07_Gradient_Descent_Convergence/README.md)
Visualizes the loss trajectory and parameter path over optimization steps for different **learning rates or optimizers** (GD, SGD, Momentum, Adam). Diagnoses slow convergence, oscillation, divergence, and saddle-point stagnation.

---

## ⚡ Quick Comparison: Which Graph Should I Use?

| X-Axis | Primary Use Case | Graph |
|---|---|---|
| Epoch / Iteration | Detect overfitting & pick early stopping epoch | Training vs Validation Loss / Accuracy |
| Training Set Size | Decide if gathering more data is worthwhile | Learning Curve |
| Single Hyperparameter | Tune one complexity/regularization knob | Validation Curve |
| Multi-Param Grid / Configs | Compare search results & stability regions | Hyperparameter Comparison |
| Fold Index / Model Name | Check split variance & compare models | Cross-Validation Score Plot |
| Gradient Step / $\theta$ | Debug learning rate & optimizer dynamics | Gradient Descent Convergence |

---

## 🧰 Common Prerequisites

All code examples and Jupyter notebooks in this category use standard Python data science packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Every topic folder contains:
- `README.md` — Complete learning guide with code, visuals, tables, use cases, and interview prep.
- `theory.md` — Mathematical foundations, axes, terminology, assumptions, and trade-offs.
- `interpretation.md` — Step-by-step reading guide, pattern catalog, debugging tips, and mistakes to avoid.
- `<slug>.ipynb` — Self-contained, runnable Jupyter notebook with synthetic and real datasets.
