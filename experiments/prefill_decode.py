"""Prefill vs decode: time both phases of an LLM at growing batch sizes. Decode stays flat (memory-bound: every step reads
all the weights, whatever the batch); prefill grows with batch x prompt (compute-bound).

python experiments/prefill_decode.py [--model Qwen/Qwen2.5-1.5B-Instruct] [--dtype float16] [--prompt 512] [--steps 32]
Runs on a Colab / Kaggle T4 as is (needs torch >= 2.5, safetensors, huggingface_hub; no transformers). On the GTX 1650 here: Qwen2.5-0.5B in fp32
(1.5B does not fit next to the display in 4 GB; fp16 matmuls are 5x slower than fp32 on this card, see roofline.py).

Per batch size B (prompt of P random tokens, then `steps` greedy tokens; KV cache kept, as a server would):
  prefill   one forward over [B, P], only the last position's logits (full logits would be B x P x 152k floats)
  decode    mean time per step over `steps` single-token forwards with the cache
Floors from the hardware: decode >= bytes read per step (weights + KV cache so far) / memory bandwidth;
prefill >= 2 x params x B x P / peak FLOP/s. -> results/prefill_decode_<model>_<gpu>.json
"""
import argparse, json, os, re, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--dtype", default="float16")
ap.add_argument("--prompt", type=int, default=512); ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--batches", default="1,2,4,8,16,32,64,128")
ap.add_argument("--bw", type=float, default=None, help="memory bandwidth GB/s (default: by GPU name)")
ap.add_argument("--flops", type=float, default=None, help="peak TFLOP/s in this dtype (default: by GPU name)")
a = ap.parse_args()
import glob, math
import torch.nn.functional as Fn
from safetensors.torch import load_file
from huggingface_hub import snapshot_download

dev = "cuda"; dt = getattr(torch, a.dtype); gpu = torch.cuda.get_device_name(0)
# spec sheets: (GB/s, {dtype: TFLOP/s}); GTX 1650 fp32 = measured in roofline.py
SPECS = {"T4": (320, {"float16": 65.0, "float32": 8.1}), "GTX 1650": (128, {"float32": 3.0, "float16": 0.6}),
         "A100": (1555, {"float16": 312.0, "bfloat16": 312.0, "float32": 19.5}), "L4": (300, {"float16": 121.0, "float32": 30.3})}
spec = next((v for k, v in SPECS.items() if k in gpu), (None, {}))
BW = a.bw or spec[0]; PEAK = a.flops or spec[1].get(a.dtype)


class Qwen2:
    """Qwen2 forward with a preallocated KV cache, from the safetensors weights (no transformers needed): the same
    arithmetic as transformers' Qwen2 (RMSNorm, RoPE rotate-half, GQA attention via SDPA, SwiGLU, tied lm_head)."""
    def __init__(s, repo):
        d = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"]); s.c = json.load(open(os.path.join(d, "config.json")))
        W = {}
        for f in glob.glob(os.path.join(d, "*.safetensors")): W.update(load_file(f))
        s.W = {k: v.to(dev, dt) for k, v in W.items()}; del W
        c = s.c; s.L, s.NH, s.NKV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        s.HD = c["hidden_size"] // s.NH; s.eps = c["rms_norm_eps"]
        s.lm = s.W.get("lm_head.weight", s.W["model.embed_tokens.weight"])
        s.inv = 1.0 / c["rope_theta"] ** (torch.arange(0, s.HD, 2, device=dev).float() / s.HD)

    def rms(s, x, w): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + s.eps)).to(dt) * w

    def rope(s, x, pos):
        f = torch.outer(pos.float(), s.inv); e = torch.cat([f, f], -1); c, sn = e.cos().to(dt), e.sin().to(dt)
        x1, x2 = x[..., :s.HD // 2], x[..., s.HD // 2:]; return x * c + torch.cat([-x2, x1], -1) * sn

    def new_cache(s, B, T): return torch.empty(s.L, 2, B, s.NKV, T, s.HD, device=dev, dtype=dt)

    @torch.no_grad()
    def __call__(s, ids, cache, start):
        """ids [B, n] at positions start..start+n-1; fills the cache; returns the next token (greedy) per sequence."""
        B, n = ids.shape; pos = torch.arange(start, start + n, device=dev); h = s.W["model.embed_tokens.weight"][ids]
        for i in range(s.L):
            p = f"model.layers.{i}."; g = lambda k: s.W[p + k]
            x = s.rms(h, g("input_layernorm.weight"))
            q = (x @ g("self_attn.q_proj.weight").T + g("self_attn.q_proj.bias")).view(B, n, s.NH, s.HD).transpose(1, 2)
            k = (x @ g("self_attn.k_proj.weight").T + g("self_attn.k_proj.bias")).view(B, n, s.NKV, s.HD).transpose(1, 2)
            v = (x @ g("self_attn.v_proj.weight").T + g("self_attn.v_proj.bias")).view(B, n, s.NKV, s.HD).transpose(1, 2)
            q, k = s.rope(q, pos), s.rope(k, pos)
            cache[i, 0, :, :, start:start + n] = k; cache[i, 1, :, :, start:start + n] = v
            K, V = cache[i, 0, :, :, :start + n], cache[i, 1, :, :, :start + n]
            o = Fn.scaled_dot_product_attention(q, K, V, is_causal=n > 1, enable_gqa=True)
            h = h + o.transpose(1, 2).reshape(B, n, -1) @ g("self_attn.o_proj.weight").T
            x = s.rms(h, g("post_attention_layernorm.weight"))
            h = h + (Fn.silu(x @ g("mlp.gate_proj.weight").T) * (x @ g("mlp.up_proj.weight").T)) @ g("mlp.down_proj.weight").T
        return (s.rms(h[:, -1], s.W["model.norm.weight"]) @ s.lm.T).argmax(-1, keepdim=True)


model = Qwen2(a.model); cfg = model.c
nparam = sum(v.numel() for k, v in model.W.items() if ".layers." in k)  # matmul params per token (embedding is a lookup;
                                                                      # lm_head runs on one position per sequence)
wbytes = sum(v.numel() * v.element_size() for v in model.W.values())
kv_tok = 2 * model.L * model.NKV * model.HD * torch.finfo(dt).bits // 8   # bytes per token
print(f"{a.model} {a.dtype} on {gpu}: {nparam / 1e9:.2f}B params, {wbytes / 2**30:.2f} GiB weights, KV {kv_tok / 1024:.0f} KiB/token;"
      f" bandwidth {BW} GB/s, peak {PEAK} TFLOP/s", flush=True)


def sync_time(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, time.perf_counter() - t


def run(B, P, steps):
    ids = torch.randint(100, 20000, (B, P), device=dev); cache = model.new_cache(B, P + steps)
    tok, t_pre = sync_time(lambda: model(ids, cache, 0)); ts = []
    for j in range(steps):
        tok, t = sync_time(lambda: model(tok, cache, P + j)); ts.append(t)
    del cache; return t_pre, ts


run(1, 64, 4); run(2, a.prompt, 4)  # warm-up (kernels, allocator)
rows = []
for B in map(int, a.batches.split(",")):
    try:
        reps = [run(B, a.prompt, a.steps) for _ in range(2)]
    except torch.OutOfMemoryError:
        print(f"B={B}: out of memory, stopping", flush=True); torch.cuda.empty_cache(); break
    t_pre = min(r[0] for r in reps); t_dec = min(sorted(r[1])[len(r[1]) // 2] for r in reps)  # median step, best rep
    kv_read = B * (a.prompt + a.steps // 2) * kv_tok
    r = dict(B=B, prompt=a.prompt, prefill_ms=1e3 * t_pre, decode_ms_per_step=1e3 * t_dec,
             prefill_tok_s=B * a.prompt / t_pre, decode_tok_s=B / t_dec,
             decode_floor_ms=1e3 * (wbytes + kv_read) / (BW * 1e9) if BW else None,
             prefill_floor_ms=1e3 * 2 * nparam * B * a.prompt / (PEAK * 1e12) if PEAK else None,
             decode_bw_GBs=(wbytes + kv_read) / t_dec / 1e9, prefill_TFLOPs=2 * nparam * B * a.prompt / t_pre / 1e12)
    rows.append(r)
    print(f"B={B:4d}  prefill {r['prefill_ms']:9.1f} ms ({r['prefill_TFLOPs']:.2f} TFLOP/s)   decode {r['decode_ms_per_step']:7.2f} ms/step"
          f" ({r['decode_tok_s']:8.0f} tok/s, {r['decode_bw_GBs']:.0f} GB/s read)", flush=True)
    torch.cuda.empty_cache()

os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
name = re.sub(r"[^A-Za-z0-9.]+", "_", a.model.split("/")[-1] + "_" + gpu)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", f"prefill_decode_{name}.json")
json.dump(dict(model=a.model, dtype=a.dtype, gpu=gpu, params=nparam, weight_bytes=wbytes, kv_bytes_per_token=kv_tok,
               bandwidth_GBs=BW, peak_TFLOPs=PEAK, steps=a.steps, torch=torch.__version__, rows=rows), open(out, "w"), indent=1)
print("wrote", out)
