# ⛰️ Gradient Descent Convergence

> Visualize how the loss function and parameter trajectory evolve over optimization steps for different **learning rates** and **optimizers** to diagnose slow convergence, oscillation, divergence, and saddle-point stagnation.

---

## 📑 Table of Contents

- [Visual Example](#-visual-example)
- [Diagnostic Flowchart](#-diagnostic-flowchart)
- [What It Shows](#-what-it-shows)
- [Mathematical Formulation](#-mathematical-formulation)
- [Learning Rate Behavior Table](#-learning-rate-behavior-table)
- [Executable Python Example](#-executable-python-example)
- [Practical ML Example: 2D Contour Trajectory (GD vs. Momentum)](#-practical-ml-example-2d-contour-trajectory-gd-vs-momentum)
- [Real-World Use Cases](#-real-world-use-cases)
- [Interview Q&A](#-interview-qa)
- [Quick Revision](#-quick-revision)
- [Cross-References](#-cross-references)
- [Official Documentation](#-official-documentation)

---

## 🖼️ Visual Example

![Gradient Descent Convergence](../../assets/33_gradient_descent_convergence.png)

---

## 🔄 Diagnostic Flowchart

```mermaid
flowchart TD
    A["Inspect Loss vs. Iteration Curve"] --> B{"Loss decreasing?"}
    B -- "No: Explodes / NaN" --> C["Divergence (LR too HIGH)<br/>Lower LR by 5×–10× & scale features"]
    B -- "Yes, but painfully slow & linear" --> D["Too-Small LR / Unscaled Features<br/>Increase LR or use StandardScaler / Adam"]
    B -- "Yes, zig-zags / oscillates sharply" --> E["LR Slightly Too High / Ill-Conditioned<br/>Add LR decay, Momentum, or normalize"]
    B -- "Yes, steep drop then flat low plateau" --> F["Optimal Convergence!<br/>Verify on validation loss curve"]
```

---

## 🎯 What It Shows

A **Gradient Descent Convergence** plot tracks the objective value $J(\theta^{(t)})$ (and optionally the parameter path $\theta^{(t)}$ over a 2D contour loss surface) at each optimization step $t$. It makes abstract optimization hyperparameters—**learning rate $\eta$**, **feature scaling**, **momentum $\beta$**, and **adaptive optimizers**—immediately tangible.

---

## 📐 Mathematical Formulation

The vanilla gradient descent parameter update rule at step $t$ is:

$$\theta^{(t+1)} = \theta^{(t)} - \eta \, \nabla_\theta J\big(\theta^{(t)}\big)$$

With **Classical Momentum** ($\beta \in [0, 1)$, typically $0.9$):

$$v^{(t+1)} = \beta v^{(t)} + (1 - \beta) \nabla_\theta J\big(\theta^{(t)}\big)$$

$$\theta^{(t+1)} = \theta^{(t)} - \eta \, v^{(t+1)}$$

For a convex $L$-smooth loss (where $\|\nabla^2 J(\theta)\| \le L$), gradient descent is guaranteed to converge without diverging when:

$$0 < \eta < \frac{2}{L}$$

In **linear regression** with design matrix $X$, $L = \frac{2}{N} \lambda_{\max}(X^\top X)$—which is why **feature scaling** dramatically lowers the condition number $\kappa = \lambda_{\max} / \lambda_{\min}$ and accelerates convergence!

---

## 📊 Learning Rate Behavior Table

| Learning Rate Regime | Loss Curve Shape | Parameter Path | Action |
|---|---|---|---|
| **Too Small ($\eta \ll 1/L$)** | Slow, tiny downward creep | Crawls painfully toward minimum | Increase $\eta$ by 3×–10× |
| **Just Right ($\eta \approx 1/L$)** | Rapid exponential drop to flat minimum | Smooth direct path to optimum | Keep & consider gentle LR decay |
| **Slightly Too High** | Drops fast then bounces/oscillates | Zig-zags across valley walls | Decay $\eta$ or add momentum |
| **Far Too High ($\eta > 2/L$)** | Climbs steeply / explodes to `Inf`/`NaN` | Jumps wider on every step | Reduce $\eta$ drastically & check scaling |

---

## 💻 Executable Python Example

This example runs gradient descent on linear regression with standardized features and compares **four learning rates** on a log-scale loss plot:

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
np.random.seed(42)

# 1. Generate synthetic regression data
N = 200
X = np.random.randn(N, 2)
true_w = np.array([3.5, -2.0])
y = X @ true_w + np.random.randn(N) * 0.5

def run_gd(X, y, lr, steps=60):
    w = np.array([-4.0, 4.0])
    losses = []
    for _ in range(steps):
        pred = X @ w
        err = pred - y
        losses.append(np.mean(err ** 2))
        grad = (2.0 / len(y)) * (X.T @ err)
        w = w - lr * grad
    return np.array(losses)

learning_rates = {
    "Too Small (lr=0.01)": 0.01,
    "Good (lr=0.1)": 0.1,
    "Oscillating (lr=0.85)": 0.85,
    "Diverging (lr=1.15)": 1.15,
}

plt.figure(figsize=(9.5, 5.2))
for label, lr in learning_rates.items():
    loss_hist = run_gd(X, y, lr, steps=50)
    plt.semilogy(loss_hist, label=label, linewidth=2.2)

plt.title("Gradient Descent Convergence Across Learning Rates", fontsize=14, fontweight="bold")
plt.xlabel("Iteration (Step t)")
plt.ylabel("MSE Loss (Log Scale)")
plt.ylim(1e-1, 1e6)
plt.legend()
plt.tight_layout()
plt.show()
```

---

## 🧪 Practical ML Example: 2D Contour Trajectory (GD vs. Momentum)

On an **ill-conditioned elliptical valley** (similar to unscaled features), vanilla GD zig-zags wildly across steep walls while Momentum damps oscillations and races toward the minimum:

```python
import numpy as np
import matplotlib.pyplot as plt

# Ill-conditioned quadratic loss: J(w1, w2) = 0.5 * (w1^2 + 12 * w2^2)
def grad(w):
    return np.array([w[0], 12.0 * w[1]])

def optimize(lr, beta=0.0, steps=40):
    w = np.array([-4.0, 1.5])
    v = np.zeros_like(w)
    path = [w.copy()]
    for _ in range(steps):
        g = grad(w)
        v = beta * v + (1 - beta) * g if beta > 0 else g
        w = w - lr * v
        path.append(w.copy())
    return np.array(path)

path_gd = optimize(lr=0.14, beta=0.0, steps=35)
path_mom = optimize(lr=0.14, beta=0.8, steps=35)

w1 = np.linspace(-4.5, 2.5, 200)
w2 = np.linspace(-2.0, 2.0, 200)
W1, W2 = np.meshgrid(w1, w2)
Z = 0.5 * (W1 ** 2 + 12.0 * W2 ** 2)

plt.figure(figsize=(9, 5))
plt.contour(W1, W2, Z, levels=np.logspace(-0.5, 2.0, 18), cmap="viridis", alpha=0.7)
plt.plot(path_gd[:, 0], path_gd[:, 1], "o-", color="crimson", markersize=3.5, label="Vanilla GD (zig-zag)")
plt.plot(path_mom[:, 0], path_mom[:, 1], "s-", color="dodgerblue", markersize=3.5, label="Momentum (β=0.8)")
plt.scatter([0], [0], color="gold", edgecolor="black", s=140, zorder=5, label="Minimum (0, 0)")
plt.title("Optimization Path on Ill-Conditioned Loss Surface", fontsize=13, fontweight="bold")
plt.xlabel("w₁ (flat direction)")
plt.ylabel("w₂ (steep direction)")
plt.legend()
plt.tight_layout()
plt.show()
```

---

## 🌍 Real-World Use Cases

1. **Learning-Rate Finder (LR Range Test):** Exponentially sweeps $\eta$ over a few hundred batches and plots loss vs. $\eta$ to pick the steepest downward slope automatically.
2. **Debugging Unscaled Tabular Inputs:** Shows why `StandardScaler` turns a narrow oscillating canyon into a circular bowl that converges 10× faster.
3. **Choosing Optimizer & Schedule:** Compares SGD, Momentum, RMSprop, and Adam convergence speed during neural network prototyping.
4. **Exploding Gradient Triage:** Identifies exact iteration where numerical overflow (`NaN`) starts so you can add gradient clipping or warmup.

---

## 🎤 Interview Q&A

**Q1: Why does feature scaling speed up gradient descent convergence?**  
**A:** Without scaling, features with large variance create steep curvature in one direction and flat curvature in another—producing an elongated **ill-conditioned contour**. Gradient descent bounces across the steep walls while crawling slowly along the valley floor. Scaling makes contours more spherical (lower condition number $\kappa$), enabling a larger, faster, smoother learning rate.

**Q2: What causes loss to oscillate around a minimum without ever settling cleanly?**  
**A:** Typically a **learning rate that is slightly too large** (overshooting the valley bottom on every step), **mini-batch gradient noise** in SGD, or **ill-conditioning**. Applying learning-rate decay (step/cosine schedule) or momentum resolves it.

**Q3: How does Momentum help on narrow valleys and saddle points?**  
**A:** Momentum maintains an exponentially weighted moving average of past gradients. Perpendicular oscillating components cancel each other out, while consistent components along the valley floor accumulate speed—accelerating convergence and helping roll through shallow saddle points.

---

## ⚡ Quick Revision

- **Update rule:** $\theta^{(t+1)} = \theta^{(t)} - \eta \nabla J(\theta^{(t)})$
- **Stability bound ($L$-smooth convex):** $0 < \eta < 2/L$
- **Too small $\eta$:** Painfully slow drop. **Too large $\eta$:** Oscillation / explosion (`NaN`).
- **Always scale features** before gradient-based optimization!

---

## 🔗 Cross-References

- **Previous:** [06 Cross-Validation Score Plot](../06_Cross_Validation_Score_Plot/README.md)
- **Related:** [01 Training vs Validation Loss](../01_Training_vs_Validation_Loss/README.md)
- **Related:** [02 Training vs Validation Accuracy](../02_Training_vs_Validation_Accuracy/README.md)

---

## 📚 Official Documentation

- [Scikit-learn: SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html)
- [Scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Matplotlib: contour()](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.contour.html)
