# 📈 Category 03: Regression Visualization

![Category: Regression](https://img.shields.io/badge/Category-03%20Regression-2563EB?style=for-the-badge)
![Graphs: 6](https://img.shields.io/badge/Graphs-6-10B981?style=for-the-badge)
![Level: Beginner to Advanced](https://img.shields.io/badge/Level-Beginner%20to%20Advanced-F59E0B?style=for-the-badge)

> **Regression visualizations** turn raw error metrics like RMSE, MAE, and $R^2$ into diagnostic evidence. While a single number tells you *how big* the error is, these six plots tell you **where**, **why**, and **how** a regression model fails.

---

## 🧭 Category Navigation

| # | Graph | Primary Question Answered | Documentation | Theory | Interpretation | Notebook | Preview |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 21 | **Actual vs Predicted** | How closely do predictions track ground truth across the full target range? | [README](./01_Actual_vs_Predicted/README.md) | [theory.md](./01_Actual_vs_Predicted/theory.md) | [interpretation.md](./01_Actual_vs_Predicted/interpretation.md) | [notebook](./01_Actual_vs_Predicted/actual_vs_predicted.ipynb) | ![Actual vs Predicted](../assets/21_actual_vs_predicted.png) |
| 22 | **Residual Plot** | Are errors randomly scattered around zero, or is there curvature / heteroscedasticity? | [README](./02_Residual_Plot/README.md) | [theory.md](./02_Residual_Plot/theory.md) | [interpretation.md](./02_Residual_Plot/interpretation.md) | [notebook](./02_Residual_Plot/residual_plot.ipynb) | ![Residual Plot](../assets/22_residual_plot.png) |
| 23 | **Residual Distribution** | Are residuals centered at zero, symmetric, and approximately normal? | [README](./03_Residual_Distribution/README.md) | [theory.md](./03_Residual_Distribution/theory.md) | [interpretation.md](./03_Residual_Distribution/interpretation.md) | [notebook](./03_Residual_Distribution/residual_distribution.ipynb) | ![Residual Distribution](../assets/23_residual_distribution.png) |
| 24 | **Prediction Error Plot** | How does the regression fit deviate from the ideal identity line ($y = \hat{y}$) alongside $R^2$ and residual segments? | [README](./04_Prediction_Error_Plot/README.md) | [theory.md](./04_Prediction_Error_Plot/theory.md) | [interpretation.md](./04_Prediction_Error_Plot/interpretation.md) | [notebook](./04_Prediction_Error_Plot/prediction_error_plot.ipynb) | ![Prediction Error Plot](../assets/24_prediction_error_plot.png) |
| 25 | **Error Distribution** | What is the magnitude profile of errors (absolute, signed, percentage) and how severe are tail misses? | [README](./05_Error_Distribution/README.md) | [theory.md](./05_Error_Distribution/theory.md) | [interpretation.md](./05_Error_Distribution/interpretation.md) | [notebook](./05_Error_Distribution/error_distribution.ipynb) | ![Error Distribution](../assets/25_error_distribution.png) |
| 26 | **Regression Line Plot** | How does a fitted curve relate a predictor $x$ to the response $y$, including confidence bands? | [README](./06_Regression_Line_Plot/README.md) | [theory.md](./06_Regression_Line_Plot/theory.md) | [interpretation.md](./06_Regression_Line_Plot/interpretation.md) | [notebook](./06_Regression_Line_Plot/regression_line_plot.ipynb) | ![Regression Line Plot](../assets/26_regression_line_plot.png) |

---

## 🔄 Regression Diagnostic Workflow

```mermaid
flowchart TD
    A["Train Regression Model"] --> B["Plot Regression Line<br/>(for 1D / key feature relationships)"]
    A --> C["Compute Predictions & Residuals<br/>e = y - ŷ"]
    C --> D["Actual vs Predicted &<br/>Prediction Error Plot"]
    D --> E{"Tightly aligned<br/>around y = ŷ?"}
    E -- "Systematic bias / curve" --> F["Check Residual Plot<br/>for non-linearity & heteroscedasticity"]
    E -- "Looks strong" --> F
    F --> G{"Random cloud<br/>with constant variance?"}
    G -- "Curvature" --> H["Add polynomial terms, splines,<br/>or switch to tree/kernel model"]
    G -- "Funnel shape" --> I["Log/Box-Cox transform y<br/>or use WLS / Huber / quantile loss"]
    G -- "Yes" --> J["Inspect Residual & Error Distributions"]
    J --> K{"Centered, symmetric,<br/>no severe tail outliers?"}
    K -- "Heavy tails / skew" --> L["Check outliers, feature engineering,<br/>and MAE vs RMSE loss choice"]
    K -- "Yes" --> M["Validate with Cross-Validation<br/>& report metrics + uncertainty"]
```

---

## 📊 Summary Comparison of All 6 Graphs

| Graph | X-Axis | Y-Axis | Best Used For | Key Warning Signs |
| :--- | :--- | :--- | :--- | :--- |
| **Actual vs Predicted** | Actual $y$ (or Predicted $\hat{y}$) | Predicted $\hat{y}$ (or Actual $y$) | Quick overall accuracy check across models | Systematic bend, ceiling/floor clipping, large spread at extremes |
| **Residual Plot** | Predicted $\hat{y}$ (or feature $x$) | Residual $e = y - \hat{y}$ | Checking linearity, homoscedasticity, independence | U-shape (non-linearity), cone/funnel (heteroscedasticity), autocorrelation |
| **Residual Distribution** | Residual $e$ | Density / Count | Checking normality, zero-bias, and skewness | Mean $\neq 0$, heavy tails, multimodality, extreme skewness |
| **Prediction Error Plot** | Actual $y$ | Predicted $\hat{y}$ | Communicating fit quality with identity line + best-fit line + $R^2$ | Diverging best-fit vs $45^\circ$ line, systematic under/over-prediction |
| **Error Distribution** | Error ($e$, $|e|$, or $\text{APE}$) | Frequency / Density / CDF | Risk analysis, SLA thresholds, choosing RMSE vs MAE | Long right tail of $|e|$, high percentage error on small targets |
| **Regression Line Plot** | Single Feature $x$ | Target $y$ | Explaining feature-target trend with confidence intervals | High leverage points, curvature missed by straight line, wide bands |

---

## 🧮 Core Regression Metrics Used Across This Category

$$
e_i = y_i - \hat{y}_i, \qquad
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|e_i|, \qquad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}e_i^2}
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}, \qquad
\text{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|
$$

---

## 🔗 Cross-Category Connections

- **Before Regression Evaluation:** Explore relationships with [Scatter Plot](../01_Data_Exploration/05_Scatter_Plot/README.md), [Pair Plot](../01_Data_Exploration/06_Pair_Plot/README.md), and [Correlation Heatmap](../01_Data_Exploration/07_Correlation_Heatmap/README.md).
- **For Normality Verification:** Pair residual checks with [Q-Q Plot](../01_Data_Exploration/12_QQ_Plot/README.md) and [ECDF Plot](../01_Data_Exploration/11_ECDF_Plot/README.md).
- **After Diagnostics:** Tune complexity using [Learning Curve](../04_Model_Training_and_Optimization/03_Learning_Curve/README.md) and [Validation Curve](../04_Model_Training_and_Optimization/04_Validation_Curve/README.md).
- **Return to Root:** [ML Visualization Home](../README.md) | [Complete Index (52 Graphs)](../INDEX.md)
