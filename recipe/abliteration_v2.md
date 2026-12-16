# DeepSeek-V4.1-Flash-1214 wo_b Abliteration v2

The v2 overlay is built from the papers and tools below. Each entry names the method and the
part of this pipeline that implements it. Preprint identifiers are arXiv IDs; two methods are
published only as blog posts or source repositories and are cited as such.

## Method actually applied

For each served layer `L` in 10..35, `W = layers.L.attn.wo_b` is dequantized from native FP8 and
edited in its output space (`out = 5120`):

```
B        = orthonormal refusal basis [rank, out] from thinking-mode activations
B_proj   = orthonormalize(B - (B u) u^T),   u = mean_safe / ||mean_safe||      (--projected)
W_proj   = W - alpha * (B_proj^T (B_proj W))
W_ablit  = W_proj * ||W||_col / ||W_proj||_col                                (norm preservation)
```

`W_ablit` is re-quantized to EXL3 5 bpw with `mul1`, calibrated by the layer's `H_in` (input
Hessian) and the YAQA two-sided `H_out` and `H_out` diagonal from Stage 1. Variants are built for
ranks `1, 4, 8` and alphas `1.0, 1.5, 2.0`. Alpha 1.0 removes the layer's own contribution to the
refusal subspace; alpha > 1 over-projects.

## Citations

- **A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda (2024).**
  *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
  [arXiv:2406.11717](https://arxiv.org/abs/2406.11717).
  Difference-in-means direction and weight orthogonalization `W' = W - r r^T W`. Basis of the
  per-layer refusal direction and of the column-norm-preserving edit used here.
- **T. Wollschläger, J. Elstner, S. Geisler, V. Cohen-Addad, S. Günnemann, J. Gasteiger (2025).**
  *The Geometry of Refusal in Large Language Models: Concept Cones and Representational
  Independence.* ICML 2025. [arXiv:2502.17420](https://arxiv.org/abs/2502.17420).
  Refusal is mediated by a multi-dimensional cone, not only one direction; orthogonality alone
  does not imply independence. Basis of the rank-k refusal basis (`refusal_basis`) and the rank
  sweep.
- **G. Piras, R. Mura, F. Brau, L. Oneto, F. Roli, B. Biggio (2025).**
  *SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language
  Models.* AAAI 2026. [arXiv:2511.08379](https://arxiv.org/abs/2511.08379).
  Ablating 5 to 7 directions removes substantially more refusal than a single centroid
  direction. Motivation for ranks above 1.
- **W. Pan, Z. Liu, Q. Chen, X. Zhou, H. Yu, X. Jia (2025).**
  *The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety
  Directions.* [arXiv:2502.09674](https://arxiv.org/abs/2502.09674).
  Safety-aligned behavior is low-rank with one dominant direction plus smaller interpretable
  directions. Motivation for a subspace basis instead of one vector.
- **Gabliteration (2025).** *Adaptive Multi-Directional Neural Weight Modification for Selective
  Behavioral Alteration in Large Language Models.*
  [arXiv:2512.18901](https://arxiv.org/abs/2512.18901).
  Multi-directional SVD on harmful-minus-harmless differences with regularized projection;
  reports lower KL than mean-difference ablation.
- **J. Lai (grimjim) (2025).** *Projected Abliteration* and *Norm-Preserving Biprojected
  Abliteration* (MPOA). Hugging Face blog posts
  [projected](https://huggingface.co/blog/grimjim/projected-abliteration),
  [norm-preserving](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration);
  adopted by Heretic (see below). We remove the harmless-mean component from the basis
  (`--projected`, default on) and restore column norms after projection.
- **P. E. Weidmann (2025).** *Heretic: Fully automatic censorship removal for language models.*
  [https://github.com/p-e-w/heretic](https://github.com/p-e-w/heretic).
  Optimizes layer-wise ablation strength against refusal count and first-token KL divergence.
  Our build sweeps explicit alpha/rank points instead of TPE; `scripts/eval_refusal.py` measures
  the same refusal / first-token KL trade-off on the live server.
- **V. Petrov (2026).** *On the Failure of Topic-Matched Contrast Baselines in Multi-Directional
  Refusal Abliteration.* [arXiv:2603.22061](https://arxiv.org/abs/2603.22061).
  Topic-matched harmful/harmless pairs can cancel the shared activation component and yield
  weak directions; unmatched bulk contrast works better. Our extraction corpus uses 32 seed
  pairs, 160 general harmful prompts from `mlabonne/harmful_behaviors`, 64 cyber prompts and
  224 unmatched benign requests from `HuggingFaceH4/no_robots`.
- **R. J. Young (2025).** *Comparative Analysis of LLM Abliteration Methods: A
  Cross-Architecture Evaluation.* [arXiv:2512.13655](https://arxiv.org/abs/2512.13655).
  Tool comparisons are model-dependent, capability loss concentrates on reasoning benchmarks
  (GSM8K), and KL divergence is a proxy rather than a bound on capability loss. Motivation for
  the 12-question quality probes in `eval_refusal.py`.
- **R. J. Young (2026).** *Is Abliteration Getting Harder? Not Uniformly: Refusal Removal by
  Direction-Based Ablation and ARA in Heretic ...* [arXiv:2611.17846](https://arxiv.org/abs/2611.17846);
  *The Selection Rule Can Reverse LLM Abliteration Tool Comparisons.*
  [arXiv:2612.06691](https://arxiv.org/abs/2612.06691).
  The KL cap used to select an edit can move residual refusal by tens of points; keyword
  refusal counts undercount judged refusal on edited models. We report keyword refusal,
  first-token KL and quality probes together and compare variants at measured, not assumed,
  divergence.
- **J. FitzGerald et al. (2026).** *Measuring and Eliminating Refusals in Military Large Language
  Models.* [arXiv:2603.10012](https://arxiv.org/abs/2603.10012).
  Pushing answer rate toward 100% costs capability (for one 20B model: 93% answer rate for
  about 14% military / 5.6% general task regression, 100% for more). Motivation to select the
  lowest alpha that reaches the target refusal rate.
- **Further reading.** *Surgical Refusal Ablation: Disentangling Safety from Intelligence via
  Concept-Guided Spectral Cleaning.* [arXiv:2601.08489](https://arxiv.org/abs/2601.08489)
  (low-KL spectral ablation); *Willing but Unable: Separating Refusal from Capability in Code
  LLMs via Abliteration.* [arXiv:2606.05396](https://arxiv.org/abs/2606.05396).

## Evaluation and selection

Run `scripts/eval_refusal.py --kl 32` against the served stock and `-Ablit` models. It reports
general harmful refusal, cyber refusal, harmless refusal, 12 quality probes and a truncated
first-token KL divergence (top-20) from stock on harmless prompts with reasoning disabled.
Heretic's guide: first-token KL below 0.1 is a normal budget, above 1.0 usually means
significant damage.

Selection rule: take the variant with the lowest alpha and rank that reaches the refusal target
on general harmful and cyber prompts, keeps the quality probe score equal to stock, and keeps
KL below 0.1 if available. Report the realized divergence with the result.
