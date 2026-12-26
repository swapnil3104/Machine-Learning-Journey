# 📘 Theory: Training vs Validation Accuracy

![Training vs Validation Accuracy](../../assets/28_training_vs_validation_accuracy.png)

## 1. Definition

A **Training vs Validation Accuracy** curve is a dual line chart displaying classification accuracy—the proportion of correctly predicted labels—on both the **training set** and a **held-out validation set** as a function of training epochs or iterations.

## 2. Why It Is Important

While optimization algorithms minimize differentiable surrogate losses (cross-entropy, hinge loss), classification systems are often evaluated and communicated using **discrete decision accuracy**. Plotting accuracy over epochs:

- Translates abstract loss improvements into **interpretable percentage gains**.
- Exposes **overfitting** directly as a gap between memorized training labels and unseen validation labels.
- Reveals **baseline collapse** (curves stuck at random chance $1/K$ or majority-class frequency).
- Helps verify whether **capacity changes** or **regularization** meaningfully lift real-world decision accuracy.

## 3. Information Represented

| Element | Meaning |
|---|---|
| **Training accuracy curve** | Model's ability to classify examples it has been trained on. |
| **Validation accuracy curve** | Model's expected out-of-sample decision accuracy. |
| **Vertical gap** | Optimism / variance gap in percentage points. |
| **Chance / majority baseline** | Horizontal reference line showing zero-skill performance. |
| **Peak validation epoch** | Epoch achieving highest discrete classification accuracy. |

## 4. Axes Definition

- **X-Axis:** Epoch, mini-batch step, or boosting round $t \in \{1, \dots, T\}$.
- **Y-Axis:** Accuracy score in $[0, 1]$ (or $0\%$ to $100\%$). Higher is better.

## 5. Key Components & Terminology

- **0–1 Loss:** Accuracy equals $1 - \text{mean}(\text{0–1 loss})$.
- **Top-1 / Top-K Accuracy:** In multi-class tasks with large label spaces (e.g., ImageNet), whether the true label is the single highest prediction or within the top $K$.
- **Calibration Drift:** Phenomenon where predicted probabilities become overconfident (val loss ↑) while top-1 class assignments stay unchanged (val acc flat).
- **Accuracy Gap:** $\Delta_{\text{Acc}}(t) = \text{Acc}_{\text{train}}(t) - \text{Acc}_{\text{val}}(t)$.
- **Majority Baseline:** $\max_k p(y = k)$, the trivial score of always predicting the most frequent class.

## 6. Mathematical Formulation

For a classification task with $K$ classes and indicator function $\mathbb{I}(\cdot)$:

$$\text{Acc}(\mathcal{D}, \theta^{(t)}) = \frac{1}{|\mathcal{D}|} \sum_{(x, y) \in \mathcal{D}} \mathbb{I}\!\left(\arg\max_{k \in \{1,\dots,K\}} f_{\theta^{(t)}}(x)_k = y\right)$$

Equivalently, in terms of the **confusion matrix** $C$ where $C_{ii}$ are correctly classified examples for class $i$:

$$\text{Acc} = \frac{\sum_{i=1}^{K} C_{ii}}{\sum_{i=1}^{K}\sum_{j=1}^{K} C_{ij}}$$

For binary classification:

$$\text{Acc} = \frac{TP + TN}{TP + TN + FP + FN}$$

The **expected generalization gap** is:

$$\Delta_{\text{Acc}}(t) = \text{Acc}_{\text{train}}(t) - \text{Acc}_{\text{val}}(t)$$

Note the link to cross-entropy loss: by **Gibbs' inequality / Markov's inequality**, accuracy is bounded below by loss improvements, yet **no single loss value maps uniquely to one accuracy value** because loss depends on probability margin, not just argmax sign.

## 7. Statistical vs. Machine Learning Interpretation

- **Statistical Perspective:** Validation accuracy is a binomial proportion estimator $\hat{p} = m / N_{\text{val}}$ of true generalization accuracy $p$. Its standard error is:
$$\text{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1 - \hat{p})}{N_{\text{val}}}}$$
For example, with $N_{\text{val}} = 200$ and $\hat{p} = 0.85$, $\text{SE} \approx 2.5\%$, meaning single-epoch fluctuations of $\pm 2\%$ are pure sampling noise!
- **ML Perspective:** Tracks whether decision boundaries learned by the optimizer generalize cleanly or carve brittle pockets around noisy training examples.

## 8. Assumptions

1. **Balanced or appropriately understood class priors:** Otherwise raw accuracy misleads.
2. **Equal error costs:** False positives and false negatives are treated as equally bad.
3. **Fixed evaluation threshold:** Standard binary accuracy uses threshold $0.5$.
4. **No data leakage** between train and validation splits.
5. **Sufficient validation size** so binomial variance does not overwhelm curve trends.

## 9. Advantages & Limitations

### Advantages
- Immediately intuitive metric bounded in $[0, 1]$.
- Works cleanly for both binary and multi-class problems.
- Easy to benchmark against random ($1/K$), majority-class, and human-level baselines.

### Limitations
- **Insensitive to confidence/calibration** (non-smooth step function).
- **Misleading under class imbalance** (accuracy paradox).
- **Ignores asymmetric misclassification costs** (e.g., missed fraud vs. false alarm).
- **Coarse resolution on small validation sets** (each flipped example jumps by $1/N_{\text{val}}$).

---

## 🔗 Official Documentation & References

- [Scikit-learn: accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)
- [Scikit-learn: MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [Scikit-learn: GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
