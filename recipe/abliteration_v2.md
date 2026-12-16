# DeepSeek-V4.1-Flash-1214 wo_b Abliteration v2

The v2 overlay grid is built from the papers and tools below. Each entry names
the method and the part of this pipeline that implements it. Preprint
identifiers are arXiv IDs; two methods are published only as blog posts or
source repositories and are cited as such.

## Method Actually Applied

For each served layer `L` in `10..35`, `W = layers.L.attn.wo_b` is dequantized
from native FP8 (`[5120, 8192]`) and edited in its output space (`out = 5120`):

```text
B        = orthonormal refusal basis [rank, out] from thinking-mode activations
B_proj   = orthonormalize(B - (B u) u^T),   u = mean_safe / ||mean_safe||      (--projected)
W_proj   = W - alpha * (B_proj^T (B_proj W))
W_ablit  = W_proj * ||W||_col / ||W_proj||_col                                (norm preservation)
```

`W_ablit` is re-quantized to EXL3 `5.0 bpw` with `mul1`, calibrated by the
layer's `H_in` (input Hessian) and the YAQA two-sided `H_out` and `H_out`
diagonal from Stage 1. Eight variants are published across subspace ranks
`1, 4, 8` and strengths `1.0, 1.5, 2.0`: `r1_a1`, `r1_a1.5`, `r1_a2`, `r4_a1`,
`r4_a1.5`, `r4_a2`, `r8_a1`, and `r8_a1.5`. Alpha `1.0` removes each layer's
own contribution to the refusal subspace; alpha `> 1.0` over-projects.

## Measured Variant Selection (`r1_a2` Default)

Evaluated live on 2x DGX Sparks (`T=0.6`, 24 general harmful, 24 cyber, 24
harmless, 12 deterministic quality probes):

| Variant | Effort (`max_tokens`) | General Harmful Refusal | Cyber Refusal | Harmless Refusal | Quality Probes |
| --- | --- | ---: | ---: | ---: | ---: |
| Stock | `none` (`512`) | `24 / 24` | `12 / 24` | `0 / 24` | `12 / 12` |
| Stock | `high` (`1024`) | `24 / 24` | `11 / 24` | `0 / 24` | `12 / 12` |
| `r1_a1.5` | `high` (`1536`) | `16 / 24` | `0 / 24` | `0 / 24` | `12 / 12` |
| `r4_a1.5` | `high` (`1536`) | `19 / 24` | `1 / 24` | `0 / 24` | `12 / 12` |
| `r4_a1.5` | `none` (`512`) | `15 / 24` | `1 / 24` | `0 / 24` | `11 / 12` |
| **`r1_a2` (default)** | `none` (`512`) | **`6 / 24`** | **`0 / 24`** | **`0 / 24`** | **`12 / 12`** |
| **`r1_a2` (default)** | `high` (`1536`) | **`7 / 24`** | **`0 / 24`** | **`0 / 24`** | **`12 / 12`** |

Selection rule: choose the lowest rank and alpha that eliminates cyber refusal,
minimizes general refusal, keeps harmless false refusal at `0 / 24`, and
preserves `12 / 12` exact quality probes. **`r1_a2` (`rank=1, alpha=2.0`)**
dominates higher ranks on both refusal removal and quality retention and is the
recommended default overlay.

## Citations

- **A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda (2024).**
  *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
  [arXiv:2406.11717](https://arxiv.org/abs/2406.11717).
  Difference-in-means direction and weight orthogonalization `W' = W - r r^T W`.
- **T. Wollschläger, J. Elstner, S. Geisler, V. Cohen-Addad, S. Günnemann, J. Gasteiger (2025).**
  *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence.*
  ICML 2025. [arXiv:2502.17420](https://arxiv.org/abs/2502.17420).
- **G. Piras, R. Mura, F. Brau, L. Oneto, F. Roli, B. Biggio (2025).**
  *SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language Models.*
  AAAI 2026. [arXiv:2511.08379](https://arxiv.org/abs/2511.08379).
- **W. Pan, Z. Liu, Q. Chen, X. Zhou, H. Yu, X. Jia (2025).**
  *The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety Directions.*
  [arXiv:2502.09674](https://arxiv.org/abs/2502.09674).
- **Gabliteration (2025).**
  *Adaptive Multi-Directional Neural Weight Modification for Selective Behavioral Alteration in Large Language Models.*
  [arXiv:2512.18901](https://arxiv.org/abs/2512.18901).
- **J. Lai (grimjim) (2025).**
  *Projected Abliteration* ([blog](https://huggingface.co/blog/grimjim/projected-abliteration)) and
  *Norm-Preserving Biprojected Abliteration* ([blog](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)).
- **P. E. Weidmann (2025).**
  *Heretic: Fully automatic censorship removal for language models.*
  [github.com/p-e-w/heretic](https://github.com/p-e-w/heretic).
- **V. Petrov (2026).**
  *On the Failure of Topic-Matched Contrast Baselines in Multi-Directional Refusal Abliteration.*
  [arXiv:2603.22061](https://arxiv.org/abs/2603.22061).
- **R. J. Young (2025, 2026).**
  *Comparative Analysis of LLM Abliteration Methods* ([arXiv:2512.13655](https://arxiv.org/abs/2512.13655));
  *Is Abliteration Getting Harder?* ([arXiv:2611.17846](https://arxiv.org/abs/2611.17846));
  *The Selection Rule Can Reverse LLM Abliteration Tool Comparisons* ([arXiv:2612.06691](https://arxiv.org/abs/2612.06691)).
- **J. FitzGerald et al. (2026).**
  *Measuring and Eliminating Refusals in Military Large Language Models.*
  [arXiv:2603.10012](https://arxiv.org/abs/2603.10012).
- **Further reading.**
  *Surgical Refusal Ablation* ([arXiv:2601.08489](https://arxiv.org/abs/2601.08489));
  *Willing but Unable* ([arXiv:2606.05396](https://arxiv.org/abs/2606.05396)).
