# 🔍 Interpretation: Scree Plot

## 1. Step-by-Step Reading Guide
1. **Verify the Y-axis units**: Confirm whether you are reading **raw eigenvalues** ($\lambda_j$, sum = $d$) or **explained variance ratios** (sum = 1). Do not draw a $\lambda = 1$ line on a ratio plot!
2. **Find the steepest drop**: Scan from left (`PC1`) to right until the line suddenly turns nearly horizontal.
3. **Count components before the elbow**: Classic Cattell rule keeps components strictly **before** the flat tail starts (though practitioners also test including the elbow point itself).
4. **Cross-check with Kaiser ($\lambda = 1$) & Parallel Analysis**: Where all three agree, confidence in $k$ is very high.
5. **Inspect the tail**: A truly flat tail near zero suggests exact redundancy or low white noise.

## 2. Pattern Catalog

| Pattern | Visual Signature | Meaning | Action |
|---|---|---|---|
| **Sharp Single Elbow** | Steep drop for 2–4 PCs, then flat horizontal shelf | Clear low-rank latent structure | Retain components up to the elbow |
| **Multiple Elbows** | Two distinct drops (e.g., at $k=2$ and $k=6$) | Hierarchical structure (coarse global factors + fine sub-factors) | Evaluate both cutoffs on downstream task |
| **No Elbow (Smooth Decay)** | Exponential-looking smooth curve | Complex / continuous spectrum | Switch to cumulative variance threshold (e.g., 90%) |
| **Marchenko–Pastur Noise** | Gradual slope from >1 down to <1 with no cliff | Mostly noise or $n$ too small relative to $d$ | Collect more samples or use Parallel Analysis |
| **Immediate Cliff at PC1** | `PC1` huge, `PC2` onward tiny | Strong 1D factor OR unscaled dominant feature | Double-check `StandardScaler` first |

## 3. Good vs. Bad Patterns
- **Good**: Clear elbow supported by Parallel Analysis where eigenvalues clearly exceed the random baseline before dropping below it.
- **Bad / Misleading**:
  - Plotting $\lambda = 1.0$ when using *unstandardized* covariance PCA.
  - Drawing the elbow inconsistently or cherry-picking $k=2$ purely for convenience.
  - Ignoring that a small `n/d` ratio naturally creates a steep fake curve even for pure Gaussian noise.

## 4. When to Use / When NOT to Use
**Use When:**
- Exploring latent factor counts in PCA or Factor Analysis.
- Communicating signal-vs-noise separation to technical or analytical teams.
- Comparing observed eigenvalues against random baselines (Parallel Analysis).

**Do NOT Use When:**
- You specifically need a strict retention guarantee like "keep at least 95% of variance" (use Cumulative Explained Variance Plot).
- Features are unscaled and have vastly different magnitudes.

## 5. Common Mistakes & Debugging Tips
| Mistake | Why It Breaks Interpretation | Fix |
|---|---|---|
| **Drawing Kaiser line on EVR** | EVR values are $\le 1.0$, so nothing passes | Use `pca.explained_variance_`, not `explained_variance_ratio_` |
| **Ignoring sample-to-feature ratio** | High $d/n$ spreads random eigenvalues upward | Always run Horn's Parallel Analysis |
| **Confusing elbow retention** | Unsure whether to keep $k_{\text{elbow}}$ or $k_{\text{elbow}}-1$ | Cross-validate both with your downstream estimator |

## 6. Interview Q&A
- **Q: What if there is no clear elbow in the scree plot?**
  Use objective criteria: Horn's Parallel Analysis, the Broken-Stick model, cumulative explained variance thresholds (e.g., 90–95%), or directly tune `n_components` via cross-validation.
- **Q: Should you keep the elbow component itself?**
  Traditional Cattell advice keeps components *to the left* of the elbow (where variance rises above the scree line), though testing both `k-1` and `k` empirically is best practice.

## 7. Cross-References
- [Back to Scree Plot README](./README.md)
- [Previous: PCA Explained Variance](../01_PCA_Explained_Variance/README.md)
- [Next: PCA 2D Visualization](../03_PCA_2D_Visualization/README.md)
