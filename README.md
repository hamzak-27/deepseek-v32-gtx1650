# DeepSeek-V3.2's sparse-attention indexer in INT8, on a GPU without FP8

DeepSeek-V3.2 picks which 2,048 past tokens each query attends to with a small "lightning indexer", and it runs that
indexer in **FP8**. Most GPUs in use (T4, A10, A100, RTX 20/30 series, this GTX 1650) have no FP8. This repo ports
the indexer and V3.2's two other FP8 kernels to **INT8** in Triton, then measures two things on V3.2's released
weights: how fast INT8 is, and how much it changes which tokens are selected.

**Short answer:** on a GTX 1650 the INT8 indexer step is 5-12x faster than fp32. On V3.2's real layers 0-3 it loses
about 4x fewer of the right tokens than V3.2's own FP8 setup, and halves the attention output error. Why: with one
scale per 128 values, INT8 is the more accurate 8-bit format unless the data is extremely heavy-tailed, and V3.2's
indexer vectors are not.

The full write-up of every experiment, with all tables and caveats, is in [`docs/details.md`](docs/details.md).

## Question

Can DeepSeek-V3.2's FP8 sparse attention run in INT8 on GPUs without FP8, and what does that cost in speed and
accuracy compared with the FP8 design DeepSeek ships?

## Method

1. **Kernels.** INT8 ports, in Triton, of the three FP8 TileLang kernels in
   [DeepSeek-V3.2-Exp `inference/kernel.py`](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/kernel.py),
   keeping DeepSeek's block scales:

   | Kernel | What it does in V3.2 |
   |---|---|
   | `act_quant` | Quantize activations, one scale per 128 values |
   | `int8_gemm` | Block-scaled matmul: per-128 activation scales x per-128x128 weight-block scales |
   | `int8_index` | The lightning indexer: `score[m,n] = k_s[n] * sum_h w[m,h] * relu(q[m,h] . k[n])`, 64 heads x 128 dims |

   This GPU (sm_75) has no tensor-core path Triton can use for INT8, so the fast version (`kernels_v2.py`) issues
   `dp4a` instructions through inline PTX on K-major operands. 115 tests check the kernels against an fp64 reference.
2. **Accuracy on V3.2's real weights.** The checkpoint is ~690 GB, so `experiments/ds_fetch.py` reads single tensors
   with HTTP range requests (~1.8 GB in total). Layers 0-2 are dense, so the input to layers 0-3 can be computed
   exactly in fp32. Each format quantizes the indexer's queries and keys; the metric is the share of the fp32
   indexer's top-2048 tokens it loses, plus the resulting error in the real sparse attention output.
   Earlier rounds used Qwen2.5 as a stand-in (results in the details).
3. **Why INT8 wins.** A replication of Figure 5 of
   [van Baalen et al. 2023, "FP8 versus INT8 for efficient deep learning inference"](https://arxiv.org/abs/2303.17951),
   extended to per-128-value scaling and to V3.2's measured vectors.
4. **Rotations.** A replication of [QuaRot](https://arxiv.org/abs/2404.00456)'s W4A4 result on Qwen2.5-1.5B, and its
   online Hadamard applied to V3.2's MLP `down_proj` input.

## Results

**Speed (GTX 1650, `bench.py`, `bench_indexer_e2e.py`).**

| | fp32 PyTorch | INT8 (this repo) | Speedup |
|---|---|---|---|
| Indexer kernel, prefill 4,096 tokens, causal | 304 ms | 21.2 ms | **14.4x** (10.4x vs cuBLAS INT8) |
| Indexer kernel, decode 4 x 32k keys | 2.76 ms | 0.34 ms | **8.1x** |
| Full indexer step with V3.2's Hadamard rotation, prefill | 304 ms | 26.1 ms | **11.7x** |
| Full indexer step with rotation, decode | 1.94-2.14 ms | 0.37-0.39 ms | **5.2-5.6x** |
| Block-scaled GEMM, expert down-projection, 32 tokens | 1.05 ms | 0.22 ms | **4.7x** |

**Accuracy on DeepSeek-V3.2-Exp layers 0-3 (`experiments/ds_layers.py`).**

| | FP8 + Hadamard, power-of-2 scales (V3.2's setup) | INT8 + Hadamard | BF16 |
|---|---|---|---|
| Top-2048 tokens lost | 0.64-1.79% | **0.16-0.43%** | 0.04-0.12% |
| Attention output error | 0.21-1.03% | **0.11-0.44%** | 0.05-0.21% |

INT8 loses 3.9-4.3x fewer tokens in all 16 layer-text windows. The tokens either format swaps are near the cut-off:
the attention weight held by the selection stays within 0.02 points of fp32 for both.

**Why (`experiments/fmt_tails.py`, `ds_tails.py`).** With one scale per 128 values, a vector's peak is at most
sqrt(128) times its RMS. Under that cap, FP8-E4M3 only beats INT8 on Student-t data with kurtosis above ~49.
V3.2's indexer queries and keys have kurtosis 3.5-5.5 and favour INT8 by 1.4-1.9 bits even before rotation
(about 2 bits after). V3.2's power-of-2 FP8 scales give 5.24 bits on every tensor measured; INT8 gives 5.7-7.7.

**Rotations (`experiments/quarot.py`, `ds_rot_mlp.py`).**
- QuaRot on Qwen2.5-1.5B, WikiText-2: perplexity 9.65 in full precision, 7,528 at W4A4 without rotation, **16.4**
  with QuaRot, 153 with all rotations except the online one on the `down_proj` input.
- V3.2's `down_proj` input (the most heavy-tailed tensor measured, kurtosis 47-65): output error 1.60% with V3.2's
  FP8, 0.29% with INT8, 0.032% with INT8 + a Hadamard per 128 values, which costs +2-3% on the INT8 matmul. But
  the released weights are already FP8, so re-storing W·H in FP8 brings the rotated error back to ~0.29%.

![Indexer prefill speed](charts/2_indexer_prefill.png)
![Tokens lost on DeepSeek-V3.2 layers 0-3](charts/9_deepseek_layers.png)
![DeepSeek's vectors by tail weight](charts/11_deepseek_tails.png)

## Limits

- **Layers 0-3 of 61.** Layer 4 onwards needs the 256 routed experts. No end-to-end quality number (perplexity or
  benchmarks) for V3.2.
- **FP8 is simulated.** This GPU cannot run FP8, so V3.2's FP8 is reproduced with PyTorch's `float8_e4m3fn` casts and
  its scale rules. Speed is INT8 vs fp32, not INT8 vs native FP8 on an H100.
- **One GPU.** All timings are on a GTX 1650 (sm_75), kernel-only, not a full model. On Ampere and newer, INT8 would
  go through tensor cores (`mma`) rather than `dp4a`, so these kernels are a proof of the path, not tuned for those GPUs.
- **Linear layers run in fp32** in the accuracy runs (V3.2 serves them in FP8), and one sequence length (8,192).
- **The fused rotation kernels** (`hadamard_quant.py`) are exact but slower than cuBLAS + quantization on this GPU.
- **QuaRot:** one seed of the random signs, round-to-nearest weights (no GPTQ).
- DeepSeek's indexer may have been trained with FP8 in the loop; these results don't test retraining.

## Next

Propose the INT8 indexer path to vLLM / SGLang so DeepSeek-V3.2 sparse attention can run on GPUs without FP8.

## Repo map

| Path | What |
|---|---|
| `kernels.py`, `kernels_v2.py` | v0/v1 Triton kernels; v2 with `dp4a` inline PTX |
| `hadamard_quant.py` | Hadamard rotation + quantization (matrix and butterfly kernels) |
| `test_*.py` | 115 kernel tests + rotation tests |
| `bench.py`, `bench_indexer_e2e.py`, `roofline.py` | speed benchmarks and the GPU's measured peaks |
| `experiments/` | accuracy experiments (Qwen stand-in, V3.2 real weights, FP8 vs INT8 tails, QuaRot) |
| `experiments/prefill_decode.py`, `kv_cache.py` | side measurements: prefill vs decode timing, KV-cache size at 128K |
| `results/`, `charts/` | raw JSON results; `python make_charts.py` redraws every chart |
| `docs/details.md` | the full write-up of each experiment |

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
python kv_cache.py
python prefill_decode.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32 --batches 1,2,4,8,16   # 1.5B fp16: notebooks/prefill_decode_colab.ipynb
cd .. && python make_charts.py
```

## License

MIT. The kernels follow the structure of DeepSeek's TileLang kernels in DeepSeek-V3.2-Exp (MIT).
