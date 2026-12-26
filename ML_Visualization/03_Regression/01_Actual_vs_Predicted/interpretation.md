# 🔍 Interpretation: Actual vs Predicted Plot

## 1. Step-by-Step Reading Guide

1. **Verify axes and units first.** Confirm whether Actual $y$ is on the X-axis or Y-axis, and verify both axes share identical limits and units.
2. **Locate the $45^\circ$ identity line.** Imagine a band of acceptable error ($\pm \delta$) around the diagonal.
3. **Check overall tightness (variance).** Narrow band = high precision; wide dispersed cloud = high unexplained variance.
4. **Check global alignment (bias).** Are points centered symmetrically on the line across the *entire* range, or shifted up/down?
5. **Inspect the extremes.** Look closely at the lowest 5% and highest 5% of values — this is where regression models most often fail.
6. **Look for structural artifacts.** Check for horizontal/vertical flat edges (censoring or tree extrapolation caps), discrete stripes (rounded targets), or separate clusters (missing categorical feature).

## 2. Pattern Catalog

| Visual Pattern | Diagnosis | Likely Cause | Recommended Action |
| :--- | :--- | :--- | :--- |
| Tight symmetric band along $y = \hat{y}$ | Well-calibrated, accurate model | Good signal & model capacity | Confirm on residuals and cross-validation |
| Entire cloud shifted above/below diagonal | Constant additive bias | Missing intercept, distribution shift, post-hoc offset | Check train/test target shift or recalibrate bias |
| Flatter slope than $45^\circ$ (high $y$ under-predicted, low $y$ over-predicted) | Regression to the mean / shrinkage | Over-regularization, high noise, missing key features | Lower regularization, engineer stronger predictors |
| Curved S-shape or banana shape | Non-linear relationship | Linear model fit to curved data | Add polynomial/spline features or use GBDT/RF |
| Fan / cone expanding from left to right | Heteroscedasticity | Error variance grows with target magnitude | Apply `log1p(y)` or Box-Cox transform |
| Hard flat ceiling on $\hat{y}$ | Extrapolation limit | Tree-based model cannot extrapolate beyond train max | Use linear/hybrid model or target trend decomposition |
| Vertical wall on $y$ | Target censoring / cap | Dataset top-coding (e.g., prices capped at `$500k`) | Document cap, exclude, or use censored regression |
| Two distinct parallel clouds | Unmodeled subgroup | Missing categorical interaction (e.g., region, tier) | Color points by category to uncover missing feature |

## 3. Good vs Bad Patterns

- **Good:** On test data, points hug the diagonal from min to max with uniform vertical scatter, no visible bend, and similar spread to training data.
- **Bad:** Training plot is razor-sharp along the diagonal while the test plot explodes into a wide cloud → **severe overfitting**.

## 4. When to Use / When NOT to Use

- **Use when:** Evaluating any regressor, comparing candidate models, or explaining error magnitude in original business units.
- **Do NOT use alone when:**
  - Checking formal Gauss-Markov assumptions (use [Residual Plot](../02_Residual_Plot/README.md) & [Residual Distribution](../03_Residual_Distribution/README.md)).
  - $n > 50{,}000$ without switching to `hexbin`, `hist2d`, or subsampling.
  - Predicting strictly discrete binary outcomes (use [Confusion Matrix](../../02_Classification/01_Confusion_Matrix/README.md) or [Calibration Curve](../../02_Classification/07_Calibration_Curve/README.md)).

## 5. Common Mistakes & Debugging Tips

- **Plotting training predictions only:** Always plot **out-of-fold** or **test** predictions to assess real generalization.
- **Ignoring overplotting:** Use `alpha=0.3`, smaller marker sizes (`s=15`), or `plt.hexbin()` when points stack densely.
- **Forgetting axis conventions:** If you switch between `y_true` on X (common in engineering) and `y_pred` on X (scikit-learn default), always label axes clearly.
- **Over-interpreting a single outlier:** Highlight the top 5 largest errors and inspect their raw rows — data entry mistakes often masquerade as model errors.

## 6. Interview Q&A

**Q1. Why do Random Forests often show a flat horizontal cap on Actual vs Predicted plots for unseen high values?**  
Tree ensembles predict weighted averages of training target values inside each leaf. They **cannot extrapolate** beyond the range $[\min(y_{\text{train}}), \max(y_{\text{train}})]$, so test points above the training max collapse to a flat ceiling.

**Q2. How would you handle a dataset of 1 million points in an Actual vs Predicted plot?**  
Use a 2D hexbin/density heatmap (`ax.hexbin(y, y_pred, gridsize=60, bins='log')`) overlaid with the $45^\circ$ diagonal and binned median/IQR error curves.

## 7. Cross-References

- [Back to Overview](./README.md) · [Theory](./theory.md) · [Interactive Notebook](./actual_vs_predicted.ipynb)
- [Residual Plot](../02_Residual_Plot/README.md) · [Prediction Error Plot](../04_Prediction_Error_Plot/README.md) · [Error Distribution](../05_Error_Distribution/README.md)
