# Theory: Elbow Method

![Elbow Method](../../assets/35_elbow_method.png)

## 1. Definition
The **Elbow Method** is a visual model-selection diagnostic for choosing the number of clusters $k$ in centroid-based clustering (most commonly K-Means). It plots the total **Within-Cluster Sum of Squares (WCSS / inertia)** as a function of $k$ and identifies the inflection point ("elbow") where marginal variance reduction diminishes sharply.

## 2. Importance
K-Means requires $k$ as an input hyperparameter. Picking $k$ too small merges distinct subpopulations (high bias / underfitting); picking $k$ too large splits natural groups into noisy fragments (high variance / overfitting). The Elbow Method makes the bias-complexity tradeoff explicit.

## 3. Information Represented
- **Absolute compactness** at each value of $k$ (height of the curve).
- **Marginal gain** of adding the $k$-th cluster (slope between $k-1$ and $k$).
- **Rate of slope change** (curvature / second finite difference), revealing the elbow.

## 4. X / Y Axes
- **X-axis**: Candidate cluster count $k \in \{1, 2, \dots, K_{\max}\}$ (integers).
- **Y-axis**: WCSS / Inertia (non-negative float), or optionally **Explained Variance Ratio** $\text{BCSS}(k)/\text{TSS} = 1 - \text{WCSS}(k)/\text{WCSS}(1)$.

## 5. Components & Terminology
| Term | Meaning |
|---|---|
| **WCSS / Inertia** | Sum of squared Euclidean distances from points to their assigned cluster centroid |
| **Marginal Gain ($\Delta_k$)** | $\text{WCSS}(k-1) - \text{WCSS}(k)$, the variance reduction gained by adding cluster $k$ |
| **Second Difference ($\Delta^2_k$)** | Approximation to curvature; peaks near sharp elbows |
| **Knee / Elbow** | Point of maximum curvature where the curve pivots from steep drop to shallow tail |
| **Secant Line Method** | Geometric heuristic maximizing perpendicular distance from curve to line $(1, y_1)\text{–}(K_{\max}, y_K)$ |

## 6. Mathematical Formulas

**Within-Cluster Sum of Squares (Inertia):**
$$
\text{WCSS}(k) = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|_2^2
$$

**Percentage of Total Variance Explained:**
$$
R^2(k) = \frac{\text{TSS} - \text{WCSS}(k)}{\text{TSS}} = 1 - \frac{\text{WCSS}(k)}{\text{WCSS}(1)}
$$

**Discrete First and Second Differences:**
$$
\Delta_k = \text{WCSS}(k-1) - \text{WCSS}(k), \qquad \Delta^2_k = \Delta_k - \Delta_{k+1}
$$

## 7. Statistical vs. ML Interpretation
- **Statistical view**: Analogous to a **scree plot** in PCA/Factor Analysis, tracking unexplained residual variance as degrees of freedom increase. Unlike AIC/BIC, inertia has no explicit complexity penalty term—the user supplies it visually.
- **ML view**: It visualizes the reconstruction-error vs. model-capacity curve (loss on unlabeled data vs. number of prototypes $k$).

## 8. Key Assumptions
1. Data contains relatively well-separated, globular clusters suited to Euclidean WCSS.
2. Features are properly scaled prior to clustering.
3. Each $k$ is evaluated with `k-means++` and multiple restarts (`n_init >= 10`) so the curve is monotonic and free of initialization jitter.
4. $K_{\max}$ is large enough to include both the steep drop and the flat plateau (typically 2–3× the expected $k$).

## 9. Advantages & Limitations

| Advantages | Limitations |
|---|---|
| Simple, fast, and universally understood | Often ambiguous or smooth on real-world noisy data |
| Works directly with K-Means `inertia_` output | Cannot evaluate $k=1$ vs. $k \ge 2$ separation quantitatively |
| Naturally communicates diminishing returns | Inherently tied to Euclidean/spherical cluster assumption |
| Easy to automate approximately with knee-finding | Sensitive to the chosen range $K_{\max}$ in secant-line heuristics |

---

## 🔗 Official Documentation & References

- [scikit-learn `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [scikit-learn Clustering Evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)
