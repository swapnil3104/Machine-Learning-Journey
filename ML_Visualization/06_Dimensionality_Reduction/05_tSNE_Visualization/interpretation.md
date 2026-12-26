# 🔍 Interpretation: t-SNE Visualization

## 1. Step-by-Step Reading Guide
1. **Ignore axis numbers and rotations**: Flipping or rotating a t-SNE plot changes nothing.
2. **Focus on local neighborhood purity**: Do points of the same color group tightly together?
3. **Do NOT compare cluster sizes**: A sparse high-variance class and a tight low-variance class can end up the **same visual size** because t-SNE equalizes local densities via per-point $\sigma_i$.
4. **Do NOT measure gaps between distant clusters**: A gap that looks twice as wide does *not* mean those clusters are twice as dissimilar.
5. **Re-run with different perplexities** (e.g., `5, 15, 30, 50`) to confirm clusters are real structure, not hyperparameter artifacts.

## 2. Pattern Catalog

| Pattern | Visual Signature | Meaning | Action |
|---|---|---|---|
| **Tight Distinct Islands** | Well-separated colored groups | Strong local similarity structure | Verify across multiple perplexities |
| **Over-Fragmented Confetti** | Hundreds of tiny broken sub-clusters | `perplexity` is **too low** | Increase `perplexity` (e.g., 30–50) |
| **Single Merged Blob** | Points mashed together without structure | `perplexity` too high, learning rate too low, OR truly random noise | Lower `perplexity`; check `learning_rate="auto"` |
| **Random Noise Looking Clustered** | Artificial swirls even on Gaussian noise | Classic low-perplexity hallucination | Compare against PCA / higher perplexity |
| **Ring / Spiral Artifact** | Points pushed into artificial rim | Low learning rate or poor initialization | Use `init="pca"` and increase `max_iter` |

## 3. Good vs. Bad Patterns
- **Good**: Consistent clusters appearing across a range of perplexities (`15–50`) with `init="pca"`, matching known domain groupings or neural representations.
- **Bad / Misinterpretation**:
  - Claiming "Cluster A is bigger than Cluster B so A has higher variance." (**FALSE** in t-SNE!)
  - Claiming "Cluster A is closer to B than C so A is more similar to B." (**FALSE** in t-SNE!)
  - Declaring clusters real after running only a single low `perplexity=3`.

## 4. When to Use / When NOT to Use
**Use When:**
- Exploring high-dimensional nonlinear data (images, embeddings, single-cell omics).
- Visually auditing classification errors or label noise.

**Do NOT Use When:**
- You need fast embeddings on 100k+ points (prefer [UMAP](../06_UMAP_Visualization/README.md)).
- You need to transform unseen test data (use PCA or UMAP).
- You want quantitative feature inputs for downstream clustering or regression.

## 5. Common Mistakes & Debugging Tips
| Mistake | Symptom | Fix |
|---|---|---|
| **Forgetting scaling** | Weird elongated strips driven by one feature | Apply `StandardScaler` first |
| **Feeding 5,000 raw features directly** | Extremely slow + noisy distances | Pre-reduce with `PCA(n_components=50)` first |
| **Too few iterations** | Unconverged ball/ring | Increase `max_iter=1000+` |
| **Misinterpreting white space** | False conclusions about inter-cluster similarity | Verify global distances with PCA |

## 6. Interview Q&A
- **Q: Why do all clusters in t-SNE often look roughly the same visual size?**
  Because t-SNE computes a separate bandwidth $\sigma_i$ for every point to match the target perplexity, effectively normalizing local density—dense clusters expand and sparse clusters contract.
- **Q: What happens if you run t-SNE on pure white noise?**
  At low perplexity, t-SNE can still produce deceptive small clumps and filaments. Always validate across multiple perplexities and compare with PCA.

## 7. Cross-References
- [Back to t-SNE README](./README.md)
- [Previous: PCA 3D Visualization](../04_PCA_3D_Visualization/README.md)
- [Next: UMAP Visualization](../06_UMAP_Visualization/README.md)
