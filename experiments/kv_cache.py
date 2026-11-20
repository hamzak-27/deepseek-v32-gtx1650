"""KV-cache size per sequence at 128K tokens: Llama 3 (GQA), DeepSeek-V3 / V3.2 (MLA), Kimi Linear (hybrid KDA + MLA).
python experiments/kv_cache.py -> results/kv_cache.json, results/kv_cache.csv

Configs (Hugging Face config.json; Llama 3.1 405B from the Llama 3 paper, Table 3):
  Llama 3.1 8B / 70B / 405B   32 / 80 / 126 layers, 8 KV heads (GQA), head dim 128
  DeepSeek-V3                 61 layers of MLA: cache the 512-d latent + the 64-d RoPE key, shared by all 128 heads
  DeepSeek-V3.2               the same latent in FP8: 656 bytes (512 fp8 + 4 fp32 scales + 64 bf16), plus the
                              lightning indexer's key cache (128 fp8 + 1 fp32 scale = 132 bytes)
  Kimi-Linear-48B-A3B         27 layers: 7 MLA (latent 512 + 64, as DeepSeek; config full_attn_layers) and 20 KDA
                              (Kimi Delta Attention, linear): a fixed state per sequence, 32 heads x 128 x 128 (fp32 in
                              the fla kernels) + short-convolution states for q, k, v (3 x 4096 channels x 3 steps, bf16)
Bytes per token are for the cache as a serving engine stores it (vLLM / SGLang: MLA caches the latent, not per-head K, V).
For comparison, the per-head K / V a naive implementation would store (transformers' reference code does this for MLA).
"""
import csv, json, os

T = 128 * 1024; GiB = 2 ** 30; BF16 = 2
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def gqa(layers, kv_heads, hd, b=BF16): return 2 * layers * kv_heads * hd * b             # K and V
def mla(layers, b=BF16, latent=512, rope=64): return layers * (latent + rope) * b


rows = [  # name, attention type, bytes per token, fixed bytes per sequence, weights (GiB, bf16 / fp8 as released), note
    ("Llama 3.1 8B", "GQA, 8 KV heads", gqa(32, 8, 128), 0, 8.03e9 * 2 / GiB, "32 layers x 8 KV heads x 128 x (K, V) x bf16"),
    ("Llama 3.1 70B", "GQA, 8 KV heads", gqa(80, 8, 128), 0, 70.6e9 * 2 / GiB, "80 layers"),
    ("Llama 3.1 405B", "GQA, 8 KV heads", gqa(126, 8, 128), 0, 405.9e9 * 2 / GiB, "126 layers"),
    ("Llama 3.1 8B if MHA", "MHA, 32 heads", gqa(32, 32, 128), 0, None, "no GQA: what GQA saves (4x)"),
    ("DeepSeek-V3 (671B)", "MLA", mla(61), 0, 671e9 / GiB, "61 layers x (512 latent + 64 RoPE) x bf16"),
    ("DeepSeek-V3.2 (671B)", "MLA, FP8 cache + indexer", 61 * (656 + 132), 0, 671e9 / GiB, "656 B latent (FP8) + 132 B indexer key per layer"),
    ("DeepSeek-V3 if MHA", "MHA, 128 heads", 61 * 128 * (192 + 128) * BF16, 0, None, "per-head K (128 nope + 64 rope) and V (128)"),
    ("Kimi Linear (48B-A3B)", "hybrid: 7 MLA + 20 KDA", mla(7), 20 * (32 * 128 * 128 * 4 + 3 * 4096 * 3 * BF16), 48e9 * 2 / GiB,
     "7 MLA layers grow with length; 20 KDA layers hold a fixed 2 MiB state each"),
]
res = []
for name, kind, per_tok, fixed, wts, note in rows:
    gib = (per_tok * T + fixed) / GiB
    res.append(dict(model=name, attention=kind, bytes_per_token=per_tok, fixed_state_MiB=fixed / 2 ** 20,
                    kv_GiB_at_128K=gib, weights_GiB=wts, kv_over_weights=gib / wts if wts else None,
                    seqs_in_80GB=int((80e9 / GiB) // gib), note=note,
                    by_length={str(n): (per_tok * n + fixed) / GiB for n in (1024, 8192, 32768, 131072, 1048576)}))
    print(f"{name:24s} {kind:28s} {per_tok / 1024:8.1f} KiB/token  fixed {fixed / 2**20:5.1f} MiB  -> {gib:7.2f} GiB at 128K"
          + (f"  ({gib / wts:.2f}x the weights)" if wts else ""))
os.makedirs(OUT, exist_ok=True)
json.dump(dict(tokens=T, rows=res), open(os.path.join(OUT, "kv_cache.json"), "w"), indent=1)
with open(os.path.join(OUT, "kv_cache.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "attention", "bytes per token", "fixed state (MiB)", "KV cache at 128K (GiB)",
                                   "weights (GiB)", "KV / weights", "sequences in 80 GB", "note"])
    for r in res: w.writerow([r["model"], r["attention"], r["bytes_per_token"], round(r["fixed_state_MiB"], 2), round(r["kv_GiB_at_128K"], 3),
                              round(r["weights_GiB"], 1) if r["weights_GiB"] else "", round(r["kv_over_weights"], 3) if r["kv_over_weights"] else "",
                              r["seqs_in_80GB"], r["note"]])
print("wrote results/kv_cache.json, results/kv_cache.csv")
