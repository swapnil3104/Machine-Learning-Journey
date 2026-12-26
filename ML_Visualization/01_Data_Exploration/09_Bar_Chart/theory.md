# 📘 Bar Chart — Theory & Mathematical Foundations

![Bar Chart](../../assets/09_bar_chart.png)

## 1. Definition & Introduction

A **Bar Chart** represents aggregated numerical values across discrete categories using separated rectangular bars aligned to a common zero baseline.

---

## 2. Why Bar Charts Are Important

Human visual perception (Cleveland & McGill's hierarchy) judges **position along a common scale** and **length** far more accurately than angles (pie charts) or areas (bubble charts). Bar charts are the gold standard for accurate categorical comparisons.

---

## 3. Mathematical Explanation & Formulas

Group mean estimator and standard error:

$$\hat{\mu}_g = \frac{1}{n_g}\sum_{i=1}^{n_g} y_{g,i}, \qquad \widehat{\mathrm{SE}}(\hat{\mu}_g) = \frac{s_g}{\sqrt{n_g}}$$

**Bootstrap CI (non-parametric):** Resample group $g$ with replacement $B$ times (e.g., $B = 1{,}000$), compute $\hat{\mu}_g^{(b)}$ each time, and take the 2.5th and 97.5th percentiles.

---

## 4. Assumptions & Limitations

1. **Zero baseline rule:** Bar length must encode magnitude relative to 0.
2. **Hides internal distribution:** Two groups with identical bar heights (`mean=50`) can have completely different spreads or outliers ("within-the-bar invisibility").
3. **Avoid pie-chart pitfalls:** Prefer horizontal sorted bar charts over pie charts whenever comparing > 3 categories.

---

## 5. Statistical vs. ML-Specific Interpretation

| Perspective | Focus | Action |
| :--- | :--- | :--- |
| **Statistics** | Comparing group means/medians with confidence intervals | Check overlap; run $t$-test/ANOVA |
| **Machine Learning** | Model comparison leaderboards, group target rates, feature importances | Select best model, prune weak features |

---

## 6. Advantages & Limitations

**Advantages:** Highest perceptual accuracy for categorical comparisons; clean labeling; easy stakeholder communication.

**Limitations:** Hides raw distributions/outliers; misleading if Y-axis is truncated; cramped for > 20 categories.

---

## 🔗 Official Documentation & References

- [Category](https://img.shields.io/badge/Category-01_Data_Exploration-3776AB?style=for-the-badge)
- [Graph](https://img.shields.io/badge/Graph-09_%2F_52-00C853?style=for-the-badge)
- [Type](https://img.shields.io/badge/Variable-Categorical_%2B_Numeric-F7931E?style=for-the-badge)
- [Seaborn `barplot`](https://seaborn.pydata.org/generated/seaborn.barplot.html)
- [Matplotlib `bar`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.bar.html)
