# DeepSeek-V3.2 kernels on a GTX 1650 (Turing, sm_75)

INT8 ports of the three FP8 TileLang kernels in [DeepSeek-V3.2-Exp `inference/kernel.py`](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/kernel.py),
written in Triton for a 4 GB laptop GPU that has no FP8, no BF16 converts and no tensor cores.

| Kernel | What it does in V3.2 |
|---|---|
| `act_quant` | Quantize activations, one scale per 128 values (optional power-of-two "ue8m0" scales) |
| `int8_gemm` | Block-scaled matmul: per-token x per-128-K activation scales, per 128x128 weight-block scales |
| `int8_index` | The lightning indexer of DeepSeek Sparse Attention: `score[m,n] = k_s[n] * sum_h w[m,h] * relu(q[m,h] . k[n])`, 64 heads x 128 dims |

## What this GPU can do (`roofline.py`)

| Path | Measured | vs FP32 |
|---|---|---|
| FP32 matmul | 1.74 TFLOP/s | 1x |
| FP16 matmul | 0.33 TFLOP/s | 5x slower |
| BF16 matmul | 1.54 TFLOP/s | emulated |
| INT8 (`torch._int_mm`) | 11.2 TOP/s | 6.4x faster |
| Memory copy | 155 GB/s | |

INT8 = 512 ops / clock / SM, which is the `dp4a` peak. That decided the design.

## Versions

- **v0**: DeepSeek's tiling, INT8 instead of FP8 (`kernels.py`).
- **v1**: autotuned tiles + grouped program order; indexer stacks several queries per tile; causal tile skipping.
- **v2**: `dp4a` through inline PTX over K-major operands (`kernels_v2.py`). v0 and v1 sat at ~1.28 TOP/s on every
  shape because Triton's int8 `tl.dot` has no fast path on sm_75. Plain dp4a GEMM went 2.0 -> 6.7 TOP/s when the
  operands were stored K-major, and the best tiles hold ~128 int32 accumulators per thread (256 spill: 95x slower).

## Results (`python bench.py`, full table in `results/bench.md`)

| Kernel, shape | PyTorch baseline | v0 | best | Speedup vs baseline |
|---|---|---|---|---|
| act_quant 2048x7168 fp32 | 3.83 ms (eager) | 0.55 ms | 0.55 ms (134 GB/s) | **7.0x** |
| act_quant 2048x7168 bf16 | 4.47 ms | 0.39 ms | 0.39 ms | **11.5x** |
| GEMM expert up 7168->2048, M=4096 | 42.6 ms (fp32, unquantized) | 94.0 ms | 24.6 ms (v2) | **1.7x** (3.8x vs v0) |
| GEMM expert down 2048->7168, M=32 | 1.05 ms (fp32) | 0.75 ms | 0.22 ms (v2) | **4.7x**, beats unscaled cuBLAS INT8 (0.31 ms) |
| Indexer decode, 4 x 32k keys | 2.76 ms (fp32 eager) | 1.70 ms | 0.34 ms (v2) | **8.1x** |
| Indexer prefill causal 4096 x 4096 | 304 ms (fp32 eager), 220 ms (cuBLAS INT8) | 214 ms | 21.2 ms (v2 + causal skip) | **14.4x** (10.4x vs cuBLAS INT8) |

Every speedup keeps DeepSeek's block scales. `torch._int_mm` (cuBLAS INT8, 11.8 TOP/s) has no block scales, so it is a
ceiling and not a usable layer. The v2 GEMM reaches ~4.9 TOP/s, about 41% of that ceiling.

## Correctness (`python -m pytest -q`)

115 tests: 67 for v0/v1 in `test_kernels.py`, 48 for v2 in `test_kernels_v2.py`.
- `act_quant` equals the PyTorch reference bit for bit (fp32, fp16, bf16 inputs; both scale formats; outliers, zeros).
- GEMM and indexer within 1e-5 relative error of a float64 reference on the same integers; odd shapes, batches, bf16 out.
- Causal masks match exactly; the indexer's top-k set matches the reference.

## Accuracy: how much does the number format change what the indexer selects? (`experiments/`)

V3.2 rotates the indexer's q and k with a Hadamard transform, then stores them in FP8 with one scale per vector.
V3.2 itself cannot run here, so the proxy indexer uses real post-RoPE q/k from Qwen2.5-1.5B (128-dim heads, as V3.2)
and Qwen2.5-0.5B (64-dim), from a forward pass written out from the weights (`experiments/proxy.py`; next-token loss
1.3 / 1.5 on code, 2.9 / 3.2 on prose for 1.5B / 0.5B, as expected). Query heads of each key group act as indexer heads with uniform
weights; 4 texts x 8,192 tokens; 256 queries in the second half of each. "Lost" = share of selected keys outside the
full-precision top-k (tie-aware). Averages over layers where top-2048 is not trivial (13 of 28 and 12 of 24 layers;
in the rest, fewer than 2,048 keys score above 0).

| Top-2048 keys lost | 1.5B | 0.5B | 1.5B, keys centered |
|---|---|---|---|
| FP8 | 3.03% | 2.55% | 0.54% |
| FP8 + Hadamard (V3.2) | **2.87%** | **3.90%** | 0.49% |
| INT8 | 1.29% | 1.53% | 0.20% |
| INT8 + Hadamard | **0.62%** | **0.75%** | 0.12% |
| INT4 + Hadamard | 6.73% | 10.03% | 2.14% |

**1. INT8 + Hadamard loses 4-5x fewer keys than FP8 + Hadamard.** It is better in every one of the 119 non-trivial
(text, layer, key group) cells across both models. The gap holds with the outlier layer 0 removed (0.20% vs 0.93% on
1.5B, 0.48% vs 2.50% on 0.5B). With no offset at all (synthetic Gaussian keys) FP8 still loses ~4x more: 3 mantissa
bits give a step of up to 1/16 of each value, while INT8's step is 1/254 of the largest.

**2. Centering the keys helps every format.** Subtract a mean key (from the first 1,024 tokens) before quantizing,
keep it in fp32 and add `q . mean` back per query: the score function is unchanged and the cost is one dot product
per query and head. Lost keys fall 3-6x on 1.5B (better in 54 of 56 cells). Most of that is layer 0, whose keys share
an offset 40x the size of their spread; without layer 0 the gain is ~2x.

**3. Mechanism.** The size of the shared key offset predicts how much Hadamard helps INT8 (Spearman 0.92 on 1.5B,
0.89 on 0.5B) and how much centering helps (0.96, 0.93). In a synthetic test with the offset in one channel
(`indexer_mechanism.py`, chart 7), FP8 without rotation is unaffected, FP8 + Hadamard and INT8 degrade, and INT8 +
Hadamard barely moves: INT8's step is set by the largest value, FP8's by each value, and rotation spreads the offset
into every coordinate.

**Did not replicate:** on 0.5B, Hadamard made FP8 worse (2.55% -> 3.90%). On 1.5B it helps slightly (3.03% -> 2.87%,
CI crosses 0). The offset does not predict FP8's rotation penalty on real layers (Spearman 0.38 and -0.14).

**Practical size:** dropped keys are near-ties. The share of the model's real attention inside the selection moves
by at most 0.5 points (1.5B, FP8: 85.9% vs 86.4% full precision; a last-2,048-tokens window keeps 72.3%).

**Limits:** a proxy, not DeepSeek's trained indexer (its learned head weights may behave differently, and it may be
trained with FP8 in the loop); two small models from one family; 4 texts; no end-to-end quality measurement.

### Check on DeepSeek-V3.2-Exp's real weights (`ds_knorm.py`, `ds_layer0.py`, chart 8)

`ds_fetch.py` reads single tensors from the released checkpoint with HTTP range requests (safetensors headers give
each tensor's byte range), so about 100 MB is downloaded instead of the ~690 GB checkpoint.

**The key offset is a Qwen effect.** V3.2's indexer keys are `LayerNorm(wk x)`, so the LayerNorm bias would be a
shared offset. In all 61 layers plus the MTP layer it is ~1% of the key spread (|beta| / |gamma| on the no-RoPE dims:
median 0.009, max 0.026; gamma is ~1.0 everywhere).

**Real layer-0 indexer.** Layer 0's input is `RMSNorm(embedding)`, so its indexer (queries, keys, real per-head
weights, YaRN RoPE) is computed exactly in fp32 from the weights, on the same 4 windows (2 texts x 2) and queries:

| Top-2048 tokens lost, DeepSeek-V3.2-Exp layer 0 | all texts | per text |
|---|---|---|
| FP8 + Hadamard, ue8m0 scales (V3.2's setup) | **0.64%** | 0.58-0.69 |
| FP8 + Hadamard | 0.61% | 0.55-0.66 |
| INT8 | 0.20% | 0.18-0.22 |
| INT8 + Hadamard | **0.16%** | 0.14-0.17 |
| INT8 + Hadamard, keys centered | 0.14% | 0.13-0.14 |
| BF16 | 0.04% | |

INT8 + Hadamard loses 4x fewer than V3.2's own format, in every text. The key offset here is 0.7 (Qwen2.5-1.5B layer
0: 40), so centering gains only ~15%. Limits: layer 0 only; the fp32 reference follows DeepSeek's inference code but is
not checked against a run of their stack; no attention-mass metric (it would need layer 0's main attention).

### Layers 0-3, with the main attention (`ds_layers.py`, chart 9)

Layers 0-2 of V3.2 are dense, so the residual stream into layers 1-3 is computed exactly from ~1.8 GB of fp8 weights
(MLA attention over the fp32 indexer's top-2048, fp8 KV-cache simulation, dense SwiGLU MLP; RoPE and dequantization
checked against DeepSeek's code). Each window now starts with BOS. Mean over the same 4 windows, 256 queries each:

| | Layer 0 | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|---|
| **Top-2048 tokens lost** | | | | |
| FP8 + Hadamard, ue8m0 (V3.2's setup) | 0.64% | 1.79% | 1.63% | 1.10% |
| INT8 + Hadamard | 0.16% | 0.43% | 0.39% | 0.27% |
| BF16 | 0.04% | 0.12% | 0.11% | 0.08% |
| **Attention output error** (real sparse attention vs fp32-indexer selection) | | | | |
| FP8 + Hadamard, ue8m0 | 0.21% | 0.40% | 1.03% | 0.59% |
| INT8 + Hadamard | 0.11% | 0.18% | 0.44% | 0.27% |
| BF16 | 0.05% | 0.08% | 0.21% | 0.13% |
| **Dense attention weight held by the 2048 selected tokens** | | | | |
| fp32 indexer | 97.2% | 94.4% | 71.4% | 84.0% |
| oracle (top-2048 by attention, per head) | 99.8% | 98.1% | 85.1% | 91.4% |
| last 2048 tokens | 41.7% | 54.2% | 65.0% | 55.4% |

- INT8 + Hadamard loses 3.9-4.3x fewer tokens than V3.2's format in all 16 layer-windows; the gap from layer 0 holds
  deeper in the model, where both lose about 2.5x more than at layer 0.
- The output error is about 2x lower with INT8 (lower in 15 of 16 layer-windows). The swapped tokens are near the
  cut-off: every format keeps the attention weight within 0.02 points of fp32.
- Context: all of this is small next to the indexer's own approximation. The fp32 indexer misses 3-14 points of
  attention weight that the oracle keeps, and using the last 2048 tokens instead costs 3.5-18% output error.
  So V3.2's FP8 choice costs little in absolute terms; INT8 is a cheaper format (on GPUs with fast INT8) that costs less.
- Sanity check of the forward pass: at every layer the fp32 indexer's selection holds far more attention weight than the
  last 2048 tokens, as an indexer trained to match the attention should; a wrong residual stream would collapse this.
- Limits: 4 of 61 layers (layer 4 on needs the 256 experts); fp32 activations in the linear layers (V3.2 serves them in
  fp8); one sequence length (8,192); output error before `o_proj`.

## The full INT8 indexer step, Hadamard rotation included (`bench_indexer_e2e.py`, `hadamard_quant.py`)

The accuracy results above use V3.2's Hadamard rotation before quantizing; the speed results timed the indexer kernel
alone. Here a whole indexer step is timed from float inputs: rotate and quantize the queries, fold their scales into
the head weights, rotate and quantize the new key(s) into the K-major cache, then `int8_index_v2`. V3.2 shapes
(64 heads x 128 dims); keys have a few outlier channels.

| Step | fp32 indexer | INT8 kernel only | INT8 + rotation (full step) | Speedup vs fp32 | Rotation share |
|---|---|---|---|---|---|
| decode, 4 sequences x 32k keys | 2.14 ms | 0.34 ms | 0.39 ms | **5.6x** | 9% |
| decode, 1 sequence x 131k keys | 1.94 ms | 0.34 ms | 0.37 ms | **5.2x** | 9% |
| prefill 4,096 tokens, causal | 304 ms | 21.2 ms | 26.1 ms | **11.7x** | 19-25% |

- The rotation costs 9% of a decode step and about a fifth of a prefill step; INT8 stays 5-12x faster than fp32.
- Rotation kernels (all match an fp64 reference: scales within 1e-6, INT8 values identical except ~1 in 250,000 off by
  one at a rounding tie; `test_hadamard.py`). For 262k query vectors (prefill): quantization alone 1.81 ms; cuBLAS fp32
  matmul then our quantizer **4.91 ms**; fused Triton kernel with the matrix (as a 64-point product after one butterfly:
  the 128x128 matrix does not fit next to the tile in 64 KB of shared memory) 6.78 ms; fused butterfly (fast
  Walsh-Hadamard, 18x fewer operations) 6.83 ms. On this GPU the butterfly's data shuffles between threads cost more
  than the arithmetic it saves, so the fastest path is the unfused one. The memory floor is 1.08 ms.
- Wiring check: the full INT8 path selects 99.8-99.9% of fp32's top-2048 keys in decode (prefill 93.9% on these
  synthetic scores, which tie heavily around the cut-off; the accuracy on real weights is in the sections above).
- Not covered: V3.2's FP8 path itself cannot run on this GPU, so this compares INT8 with fp32, not with FP8.

## INT8 vs FP8 by tail weight: Qualcomm's Figure 5, then DeepSeek's real vectors (`fmt_tails.py`, `ds_tails.py`, charts 10-11)

van Baalen et al. 2023 ([FP8 versus INT8 for efficient deep learning inference](https://arxiv.org/abs/2303.17951))
argue "it's all about the outliers": INT8 is more accurate on well-behaved data, and FP8-E4M3 on heavy tails. These
are the paper's formats (Appendix A: sign + magnitude, subnormals, 255 values, free scale). Accuracy is log2(sigma / RMSE).

**Replication (chart 10, one absmax scale per 100,000 samples).**

| | INT8 | E2M5 | E3M4 | E4M3 | E5M2 | Lloyd-Max (best 255 levels) |
|---|---|---|---|---|---|---|
| Uniform | 7.99 | 7.38 | 6.38 | 5.35 | 4.30 | 7.99 (paper 8.0) |
| Gaussian | 6.50 | 7.06 | 6.25 | 5.25 | 4.25 | 7.28 (paper 7.2) |
| Student-t, 3 d.o.f. | 3.82 | 4.80 | 6.25 | 5.27 | 4.24 | 5.92 (paper 5.85) |

- **Uniform and Gaussian:** within 0.2 bits of the paper's bars.
- **Student-t:** the qualitative result holds: INT8 is worst, and FP8 formats beat it. The exact INT8 / E2M5 / E3M4 bars
  depend on the largest value in the sample, which the paper doesn't state. Going from 10^4 to 10^7 samples, INT8
  falls from 4.8 to 0.5 bits.
- **The two bars that replicate exactly:** E4M3 (5.25) and E5M2 (4.25), which don't depend on the sample size.

**V3.2's setting: one scale per 128 values.** V3.2's `act_quant` and our INT8 indexer use this, and it changes the answer.
- A 128-value vector's peak can be at most sqrt(128) = 11.3 times its RMS, which caps INT8's error.
- On Student-t vectors, E4M3 only catches INT8 at about 1.3 degrees of freedom, a kurtosis near 49. For comparison, a
  Gaussian has kurtosis 3 and Student-t with 3 degrees of freedom about 12.

**DeepSeek-V3.2-Exp's real vectors (chart 11).**
- **Data:** layers 0-3, 2 texts × 2,048 tokens, 512 positions.
- **Reading the numbers:** kurtosis before → after the Hadamard rotation, then each format's bits before → after.
  E4M3 stays at 5.3-5.9 bits before rotating and 5.3 after.

| Vectors (layers 0-3) | Kurtosis | INT8 bits | E4M3 bits |
|---|---|---|---|
| Indexer queries | 4.0-5.4 → 2.9 | 6.8-7.0 → 7.3 | 5.3 → 5.3 |
| Indexer keys | 3.5-5.5 → 2.9-3.1 | 6.8-7.2 → 7.2-7.3 | 5.3 → 5.3 |
| Attention input (RMSNorm(h)) | 26-31 → 2.5-2.6 | 6.0-6.1 → 7.4 | 5.5-5.6 → 5.3 |
| MLP `down_proj` input (layers 0-2) | 47-65 → 2.0-2.3 | 5.7-5.8 → 7.5-7.7 | 5.7-5.9 → 5.3 |

- **The real vectors lie on the synthetic Student-t curve.** At this block size, tail weight alone predicts which
  format wins.
- **The indexer's q and k** (the vectors V3.2 rotates) favour INT8 by 1.4-1.9 bits *before* rotating. Rotating widens
  the lead to about 2 bits. So the rotation isn't what makes INT8 win in the indexer; it helps INT8 a little and leaves
  E4M3 unchanged.
- **Only the MLP's `down_proj` input crosses the line, against E4M3 with an exact scale.**
  - At layer 2, E4M3 is ahead by 0.28 bits. At layers 0-1, INT8 is ahead by just 0.04-0.11.
  - A rotation moves it to INT8 by 2.4 bits.
  - In V3.2 this input is quantized FP8 without a rotation.
- **Correction (2026-11-19): V3.2's own FP8 is weaker than exact-scale E4M3 on heavy tails.**
  - V3.2's power-of-2 (ue8m0) scales give 5.24 bits on every tensor here.
  - Exact-scale E4M3 gives 5.3 on Gaussian-like vectors but up to 5.94 on heavy-tailed ones (the MLP input). An exact
    scale lands the vector's largest value exactly on FP8's maximum, and in a heavy-tailed vector that one value is most
    of the signal. A power-of-2 scale leaves it at an arbitrary point in [224, 448].
  - So against V3.2's actual FP8, INT8 wins on every tensor, including the MLP input (layer 2: 5.67 vs 5.24 bits). An
    earlier version of this section said the two FP8 variants agree within 0.06 bits; that holds only for the near-Gaussian
    indexer vectors.
  - Checked on Student-t vectors: the paper's E4M3 grid matches torch's `float8_e4m3fn` with an exact scale within
    0.02 bits (5.79 vs 5.78 at 1.3 degrees of freedom); with ue8m0 it is 5.24.
- **With one scale per tensor (the paper's setting),** FP8 wins on most of these tensors before rotating. A per-vector
  rotation only partly helps there, because per-tensor error is dominated by vectors of very different sizes, which
  this 128-point rotation doesn't change. The numbers are in `results/ds_tails.json`.

## QuaRot's rotations: Qwen2.5-1.5B at W4A4, then DeepSeek's MLP input (`quarot.py`, `ds_rot_mlp.py`, charts 12-13)

[QuaRot](https://arxiv.org/abs/2404.00456) (Ashkboos et al. 2024) uses Hadamard rotations throughout the model so
weights, activations and the KV cache can go to 4 bits. DeepSeek-V3.2 uses the same trick only in its indexer. Where
QuaRot puts the rotations:
- **R1, the residual stream:** fused into the weights, so free at inference. The RMSNorm scales are folded into the
  next linear layers first ("computational invariance").
- **R2, per head on V / O:** fused into the weights, free.
- **R4, the `down_proj` input:** fused into W_down offline, but the activation side runs online at inference.
- **R3, on Q / K after RoPE:** online, for a 4-bit KV cache. Not used here.

**Replication: Qwen2.5-1.5B-Instruct, WikiText-2 test (146 × 2,048 tokens), round-to-nearest (chart 12).** The setup
follows the paper's RTN setting:
- INT4 weights per output channel, with the clipping ratio found by search.
- INT4 activations per token, with clipping at 0.9.
- KV cache, embeddings and lm_head kept in full precision.

Rotation sizes: R1 = H12 ⊗ H128 with random signs (1536 = 12·128), R2 = H128, R4 = H140 ⊗ H64 (8960 = 140·64). H12
and H140 come from the Paley construction. Rotating in full precision changes nothing: perplexity is 10.743 both ways
on 4 sequences, which checks the rotations are exact.

| | Perplexity |
|---|---|
| Full precision | 9.65 |
| W4A4, no rotation | 7,528 |
| W4A4, only R4 (the online `down_proj` Hadamard, as one would add to V3.2) | 2,579 |
| W4A4, QuaRot without R4 (the online `down_proj` Hadamard) | 153 |
| W4A4, full QuaRot | **16.4** |

For reference, the paper's Llama-2-7B with RTN weights goes from 5.47 to 8.37 (Table 9). A 1.5B model loses more at
4 bits, and GPTQ weights would close part of the gap. Removing R4, the one rotation that costs time at inference,
takes perplexity from 16.4 to 153. R4 alone isn't enough at 4 bits (2,579): the rotations work together. One seed of
the random signs only; a second-seed run was stopped by the machine running low on memory.

**DeepSeek-V3.2-Exp: the online Hadamard on the `down_proj` input (chart 13).**
- **Setup:** dense layers 0-2, exact fp32 forward from the released weights, 2 texts × 2,048 tokens. The input is
  quantized inside the forward pass, so errors carry from layer to layer.
- **Measured:** the error in the down_proj output (mean over layers 0-2) and in the residual stream after each layer.

| Input quantization | down_proj output error | with W·H re-stored in FP8 | Bits of accuracy | Residual-stream error |
|---|---|---|---|---|
| FP8, power-of-2 scales per 128 (V3.2's setup) | 1.60% | – | 5.24 | 0.34-0.42% |
| INT8 per 128 | 0.29% | – | 5.67-5.83 | 0.05-0.08% |
| FP8 + Hadamard per 128 | 0.70% | 0.78% | 5.24 | 0.28-0.32% |
| INT8 + Hadamard per 128 | **0.032%** | 0.29% | 7.52-7.65 | 0.009-0.016% |
| FP8 + full Hadamard (18432 = H12 ⊗ H12 ⊗ H128) | 0.25% | 0.36% | 5.23-5.24 | 0.07-0.08% |
| INT8 + full Hadamard | 0.050% | 0.25% | 7.38-7.62 | 0.011-0.026% |

- **INT8 already beats V3.2's FP8 here without a rotation:** 5.6× less output error. A Hadamard per 128 values cuts
  INT8's error another 9×, to 1/50 of V3.2's FP8.
- **The rotation also helps FP8's output error (2.3-6.5×) without changing its bits.** FP8's error is relative to each
  value, so unrotated it lands on the few huge channels, and those carry the most weight in the output. The rotation
  spreads the error over all channels.
- **The catch is the weights.** The released W_down is already FP8, so a rotated W·H has to be quantized a second time.
  That adds about 0.25% and erases most of INT8's rotation gain (0.29% vs 0.29% without rotating). Rotating the master
  weights before the one FP8 conversion would avoid the double rounding, but this repo only has the released FP8 weights.
- **Cost on our INT8 down_proj (K = 18432, N = 7168, GTX 1650):** a Hadamard per 128 values, done as a cuBLAS product,
  adds 2% at 1 token and 3% at 2,048 tokens. The full 18432-point transform adds 2%, 9% and 14% at 1, 16 and 2,048
  tokens. That's cheaper than in the indexer (9-20%, post 5), because this matmul is much larger.

## Known limits

- The K-major `act_quant` (v2) is 25-55% slower than the row-major one because its stores are scattered.
- One GPU, one driver; Triton 3.2 (triton-windows), PyTorch 2.6, CUDA 12.4.
- The Hadamard rotation is ported (`hadamard_quant.py`), but the fused kernels are slower than cuBLAS + quantization here.
- Timings are kernel-only (`triton.testing.do_bench`), not a full model.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "triton-windows<3.3" pytest
python roofline.py
python -m pytest -q
python bench.py
python -m pytest -q test_hadamard.py
python bench_indexer_e2e.py

# accuracy experiments (need: pip install safetensors tokenizers pyarrow huggingface_hub transformers)
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct
huggingface-cli download Yelp/yelp_review_full --repo-type dataset
cd experiments
python indexer_quant.py Qwen2.5-0.5B-Instruct
python indexer_quant.py Qwen2.5-1.5B-Instruct
python indexer_mechanism.py 0.5b 1.5b
# DeepSeek-V3.2-Exp checks: weight index and tokenizer first (~17 MB), then tensors are fetched on demand
mkdir -p ds_weights && for f in model.safetensors.index.json:index.json tokenizer.json:tokenizer.json; do
  curl -sL -o ds_weights/${f#*:} https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/resolve/main/${f%%:*}; done
python ds_knorm.py
python ds_layer0.py
python ds_layers.py      # downloads ~1.8 GB of fp8 weights once; ~7 min on a GTX 1650
python fmt_tails.py      # Qualcomm Fig. 5 replication + Student-t sweep (CPU, ~3 min)
python ds_tails.py       # real V3.2 vectors before / after rotation (~30 s, after ds_layers.py fetched the weights)
python ds_rot_mlp.py     # online Hadamard on V3.2's down_proj input: errors + cost (~3 min)
# QuaRot on Qwen2.5-1.5B-Instruct (needs: huggingface-cli download Salesforce/wikitext --repo-type dataset)
python quarot.py fp w4a4 w4a4_R4only w4a4_rot_noR4 w4a4_rot   # ~13 min per config on a GTX 1650
cd .. && python make_charts.py
```

The code text is `transformers/modeling_utils.py` from the installed package (read as a file, not imported), so exact
numbers depend on the transformers version (5.22.1 here).

## License

MIT. The kernels follow the structure of DeepSeek's TileLang kernels in DeepSeek-V3.2-Exp (MIT).
