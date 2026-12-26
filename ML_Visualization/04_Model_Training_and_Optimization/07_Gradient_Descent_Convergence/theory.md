# 📘 Theory: Gradient Descent Convergence

![Gradient Descent Convergence](../../assets/33_gradient_descent_convergence.png)

## 1. Definition

A **Gradient Descent Convergence** plot visualizes the optimization trajectory of an objective function $J(\theta^{(t)})$ over iterations $t$ (loss-vs-step curve) and/or the movement of parameters $\theta^{(t)}$ over a 2D contour plot of the loss surface.

## 2. Why It Is Important

Most modern ML models—logistic regression, SVMs, neural networks, matrix factorization, and gradient boosting—rely on first-order iterative optimization. Understanding convergence curves lets you:

- Verify mathematically whether the optimizer is **decreasing the objective**.
- Select an appropriate **learning rate $\eta$** and **decay schedule**.
- Diagnose **ill-conditioning** (missing feature scaling), **oscillation**, **divergence**, and **saddle-point plateaus**.
- Compare optimization algorithms (**Batch GD**, **SGD**, **Momentum**, **Adam**) on equal footing.

## 3. Information Represented

| Visual Feature | Meaning |
|---|---|
| **Vertical drop rate** | Convergence speed per update step. |
| **Oscillations / zig-zagging** | Overshooting across steep curvature directions. |
| **Upward blow-up** | Instability from $\eta > 2/L$ or exploding gradients. |
| **Flat plateau** | Either global/local minimum, saddle point, or vanished gradient. |
| **Elliptical vs. circular contours** | High vs. low Hessian condition number $\kappa$. |

## 4. Axes Definition

- **Loss vs. Iteration Curve:**
  - **X-Axis:** Optimization step / iteration $t \in \{0, 1, \dots, T\}$.
  - **Y-Axis:** Objective value $J(\theta^{(t)})$ (often plotted on a **log scale** to reveal exponential decay and blow-ups clearly).
- **2D Parameter Contour Plot:**
  - **X-Axis:** Parameter $\theta_1$.
  - **Y-Axis:** Parameter $\theta_2$.
  - **Contour lines:** Level sets $\{(\theta_1, \theta_2) : J(\theta_1, \theta_2) = c\}$.

## 5. Key Components & Terminology

- **Learning Rate ($\eta$):** Scalar step size multiplying the negative gradient.
- **Gradient ($\nabla_\theta J$):** Vector pointing in the direction of steepest ascent.
- **Hessian ($\nabla^2 J$):** Matrix of second derivatives describing local curvature.
- **Condition Number ($\kappa$):** Ratio $\lambda_{\max} / \lambda_{\min}$ of largest to smallest eigenvalues of the Hessian. Higher $\kappa$ slows plain GD.
- **Lipschitz Constant ($L$):** Upper bound on gradient smoothness ($\|\nabla J(x) - \nabla J(y)\| \le L \|x - y\|$).
- **Batch GD vs. SGD vs. Mini-Batch GD:** Full dataset vs. 1 sample vs. batch of $B$ samples per gradient step.

## 6. Mathematical Formulation

### Vanilla Gradient Descent
$$\theta^{(t+1)} = \theta^{(t)} - \eta \, \nabla_\theta J\big(\theta^{(t)}\big)$$

### Convergence Rate (Convex, $L$-smooth, $\mu$-strongly convex)
With optimal constant step size $\eta = \frac{2}{L + \mu}$, the distance to the optimum $\theta^*$ shrinks geometrically at rate:

$$\|\theta^{(t)} - \theta^*\|_2 \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^t \|\theta^{(0)} - \theta^*\|_2, \qquad \kappa = \frac{L}{\mu}$$

### Polyak Momentum
$$v^{(t+1)} = \beta v^{(t)} - \eta \, \nabla_\theta J\big(\theta^{(t)}\big), \qquad \theta^{(t+1)} = \theta^{(t)} + v^{(t+1)}$$

### Adam (Adaptive Moment Estimation)
$$m^{(t)} = \beta_1 m^{(t-1)} + (1-\beta_1) g^{(t)}, \qquad v^{(t)} = \beta_2 v^{(t-1)} + (1-\beta_2) (g^{(t)})^2$$

$$\hat{m}^{(t)} = \frac{m^{(t)}}{1-\beta_1^t}, \qquad \hat{v}^{(t)} = \frac{v^{(t)}}{1-\beta_2^t}, \qquad \theta^{(t+1)} = \theta^{(t)} - \eta \frac{\hat{m}^{(t)}}{\sqrt{\hat{v}^{(t)}} + \epsilon}$$

## 7. Statistical vs. Machine Learning Interpretation

- **Optimization / Numerical Analysis View:** Minimizes the empirical objective $J(\theta)$ with guarantees determined by convexity, smoothness ($L$), and conditioning ($\kappa$).
- **Statistical / ML View:** **Exact zero-loss convergence is NOT the final goal!** In noisy datasets, stopping slightly early (implicit regularization) often achieves better out-of-sample risk than driving $J(\theta) \to 0$.

## 8. Assumptions

1. Objective $J(\theta)$ is differentiable (or sub-differentiable almost everywhere, e.g., ReLU).
2. Feature scales are reasonably normalized (otherwise $\kappa$ explodes).
3. Step-size stability requires $\eta < 2/L$ for smooth convex losses.
4. For SGD/mini-batch, gradients are **unbiased estimates** of the full-batch gradient (requiring random shuffling).

## 9. Advantages & Limitations

### Advantages
- Directly visualizes optimizer health, step-size stability, and feature-scaling impact.
- Clearly exposes slow convergence, zig-zagging, and divergence within a handful of steps.
- Essential pedagogical and debugging tool for linear models and neural networks alike.

### Limitations
- **Training-loss only:** A pristine gradient descent convergence curve does **not** guarantee good generalization—pair it with [Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md).
- 2D contour plots only illustrate **2 parameters** directly (high-dimensional neural networks require loss-only curves or PCA-projected trajectories).
- Non-convex surfaces contain multiple local minima and saddle points where flat plateaus can mimic convergence.

---

## 🔗 Official Documentation & References

- [Scikit-learn: SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html)
- [Scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Matplotlib: contour()](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.contour.html)
