"""QuaRot (Ashkboos et al. 2024, arXiv 2404.00456) on Qwen2.5-1.5B-Instruct: WikiText-2 perplexity at W4A4, with and
without the rotations. python experiments/quarot.py [config ...] [--seqs N]

Rotations, as the paper (Sec. 4):
  R1  randomized Hadamard on the residual stream (d = 1536 = 12 x 128: H12 (x) H128, random signs), with the RMSNorm
      weights folded into the next linear layers first (computational invariance). Fused into the weights: free.
  R2  Hadamard per head (128) on v_proj outputs / o_proj inputs. Fused into the weights: free.
  R4  online Hadamard on the down_proj input (8960 = 140 x 64: H140 (x) H64), fused into W_down as well; the activation
      side is computed at inference time. The one rotation that costs time.
  (R3, the online Hadamard on q / k for a 4-bit KV cache, is not used: the KV cache stays full precision here.)
Quantization, as the paper's RTN setting: weights INT4 symmetric per output channel, clipping ratio per channel by a
linear search over squared error; activations (the input of every linear layer) INT4 symmetric per token, clipping 0.9.
lm_head and embeddings stay full precision. Everything runs in fp32, one layer at a time on the GPU (4 GB).
Configs: fp, fp_rot (rotations only: must equal fp), w4a4, w4a4_rot, w4a4_rot_noR4, w4a16, w4a16_rot, a4, a4_rot, w8a8, w8a8_rot
-> results/quarot.json (one entry per config, appended)
"""
import glob, json, math, os, sys, time
import torch, torch.nn.functional as Fn
from safetensors import safe_open
from tokenizers import Tokenizer

dev = "cuda"; HUB = os.path.expanduser("~/.cache/huggingface/hub")
SNAP = glob.glob(os.path.join(HUB, "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"))[0]
CFG = json.load(open(os.path.join(SNAP, "config.json")))
D, I, NH, NKV, L = CFG["hidden_size"], CFG["intermediate_size"], CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["num_hidden_layers"]
HD = D // NH; EPS = CFG["rms_norm_eps"]; T = 2048
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "quarot.json")


# ---------------------------------------------------------------- Hadamard matrices
def sylvester(n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def paley1(q):
    """Hadamard matrix of order q + 1 for a prime q = 3 mod 4 (Paley construction I)."""
    res = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = torch.tensor([[chi(j - i) for j in range(q)] for i in range(q)], dtype=torch.float64)
    C = torch.zeros(q + 1, q + 1, dtype=torch.float64); C[0, 1:] = 1; C[1:, 0] = -1; C[1:, 1:] = Qm
    return C + torch.eye(q + 1, dtype=torch.float64)


def kron_had(n):
    """Orthonormal Hadamard of order n = m * 2^k with m in {1, 12, 140}, as QuaRot's H_m (x) H_2^k; returned as factors."""
    for m, q in ((140, 139), (12, 11), (1, None)):
        if n % m == 0 and (n // m) & (n // m - 1) == 0:
            Hm = paley1(q) if q else torch.ones(1, 1, dtype=torch.float64); H2 = sylvester(n // m)
            for h in (Hm, H2): assert torch.allclose(h @ h.T, h.shape[0] * torch.eye(h.shape[0], dtype=torch.float64))
            return (Hm / math.sqrt(m)).float().to(dev), (H2 / math.sqrt(n // m)).float().to(dev)
    raise ValueError(n)


def had_apply(x, fac):
    """x [..., n] -> x @ (Hm (x) H2), without forming the n x n matrix."""
    Hm, H2 = fac; s = x.shape
    y = x.reshape(-1, Hm.shape[0], H2.shape[0]) @ H2
    return torch.einsum("bij,ik->bkj", y, Hm).reshape(s)


# ---------------------------------------------------------------- quantizers
def act_q(x, bits):
    if bits >= 16: return x
    qm = 2 ** (bits - 1) - 1; s = (0.9 * x.abs().amax(-1, keepdim=True)).clamp_min(1e-8) / qm
    return torch.clamp(torch.round(x / s), -qm, qm) * s


def w_q(w, bits):
    """Per output channel (row) symmetric RTN; clipping ratio per row from a linear search over squared error."""
    if bits >= 16: return w
    qm = 2 ** (bits - 1) - 1; am = w.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    best, berr = w.clone(), torch.full((w.shape[0], 1), float("inf"), device=w.device)
    for c in torch.linspace(1.0, 0.5, 51).tolist():
        s = am * c / qm; q = torch.clamp(torch.round(w / s), -qm, qm) * s
        err = (q - w).pow(2).sum(-1, keepdim=True); m = err < berr
        best = torch.where(m, q, best); berr = torch.where(m, err, berr)
    return best


# ---------------------------------------------------------------- model
class W:
    def __init__(s): s.f = safe_open(os.path.join(SNAP, "model.safetensors"), "pt", device="cpu")
    def __call__(s, n): return s.f.get_tensor(n).float().to(dev)


def rope_tables():
    inv = 1.0 / CFG["rope_theta"] ** (torch.arange(0, HD, 2, device=dev).float() / HD)
    f = torch.outer(torch.arange(T, device=dev).float(), inv); e = torch.cat([f, f], -1); return e.cos(), e.sin()


def rope(x, cs):
    c, s = cs; x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * c + torch.cat([-x2, x1], -1) * s


def rms(x, w=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS); return y if w is None else y * w


def layer_weights(get, i, rotQ=None, R2=None, R4=None):
    """One layer's weights; with rotQ (x -> x Q, Q = diag(s) H), the RMSNorm weights are folded in and R1, R2, R4 fused."""
    p = f"model.layers.{i}."; w = {}
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"): w[n + ".weight"] = get(p + "self_attn." + n + ".weight")
    for n in ("q_proj", "k_proj", "v_proj"): w[n + ".bias"] = get(p + "self_attn." + n + ".bias")
    for n in ("gate_proj", "up_proj", "down_proj"): w[n + ".weight"] = get(p + "mlp." + n + ".weight")
    a, m = get(p + "input_layernorm.weight"), get(p + "post_attention_layernorm.weight")
    if rotQ is None:
        w["input_layernorm"], w["post_attention_layernorm"] = a, m
        if R4 is not None: w["down_proj.weight"] = had_apply(w["down_proj.weight"], R4)  # R4 alone
        return w
    for n in ("q_proj", "k_proj", "v_proj"): w[n + ".weight"] = rotQ(w[n + ".weight"] * a)           # W diag(a) Q
    for n in ("gate_proj", "up_proj"): w[n + ".weight"] = rotQ(w[n + ".weight"] * m)
    w["o_proj.weight"] = rotQ(w["o_proj.weight"].T).T; w["down_proj.weight"] = rotQ(w["down_proj.weight"].T).T  # Q^T W
    H = R2[1]                                                                                      # R2, per head
    w["v_proj.weight"] = (H.T @ w["v_proj.weight"].view(NKV, HD, D)).reshape(NKV * HD, D)
    w["v_proj.bias"] = (w["v_proj.bias"].view(NKV, HD) @ H).reshape(-1)
    w["o_proj.weight"] = (w["o_proj.weight"].view(D, NH, HD) @ H).reshape(D, D)
    if R4 is not None: w["down_proj.weight"] = had_apply(w["down_proj.weight"], R4)                # W_d H
    return w


@torch.no_grad()
def layer_fwd(w, h, cs, ab, R4):
    x = rms(h, w.get("input_layernorm")); xq = act_q(x, ab); n = h.shape[0]
    q = (xq @ w["q_proj.weight"].T + w["q_proj.bias"]).view(n, NH, HD).transpose(0, 1)
    k = (xq @ w["k_proj.weight"].T + w["k_proj.bias"]).view(n, NKV, HD).transpose(0, 1)
    v = (xq @ w["v_proj.weight"].T + w["v_proj.bias"]).view(n, NKV, HD).transpose(0, 1)
    q, k = rope(q, cs), rope(k, cs)
    k, v = k.repeat_interleave(NH // NKV, 0), v.repeat_interleave(NH // NKV, 0)
    o = Fn.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0].transpose(0, 1).reshape(n, D)
    h = h + act_q(o, ab) @ w["o_proj.weight"].T
    x = act_q(rms(h, w.get("post_attention_layernorm")), ab)
    a = Fn.silu(x @ w["gate_proj.weight"].T) * (x @ w["up_proj.weight"].T)
    if R4 is not None: a = had_apply(a, R4)                                                                  # online
    return h + act_q(a, ab) @ w["down_proj.weight"].T


CONFIGS = {  # name: (weight bits, activation bits, rotate, R4)
    "fp": (16, 16, False, False), "fp_rot": (16, 16, True, True),
    "w4a4": (4, 4, False, False), "w4a4_rot": (4, 4, True, True), "w4a4_rot_noR4": (4, 4, True, False), "w4a4_R4only": (4, 4, False, True),
    "w4a16": (4, 16, False, False), "w4a16_rot": (4, 16, True, True), "a4": (16, 4, False, False), "a4_rot": (16, 4, True, True),
    "w8a8": (8, 8, False, False), "w8a8_rot": (8, 8, True, True),
}


def data(nseq):
    import pyarrow.parquet as pq
    p = glob.glob(os.path.join(HUB, "datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet"))[0]
    ids = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json")).encode("\n\n".join(pq.read_table(p).column("text").to_pylist())).ids
    n = len(ids) // T; ids = torch.tensor(ids[:n * T]).view(n, T); return ids[:nseq] if nseq else ids


@torch.no_grad()
def ppl(name, ids, seed=0):
    wb, ab, rot, r4 = CONFIGS[name]; get = W(); torch.manual_seed(seed)
    rotQ = R2 = R4 = None
    if rot:
        R1 = kron_had(D); sgn = (torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()        # Q = diag(s) (H12 (x) H128)
        rotQ = lambda x: had_apply(x * sgn, R1); R2 = kron_had(HD)
    R4 = kron_had(I) if r4 else None
    E = get("model.embed_tokens.weight")                   # tied: lm_head = embed
    lm = E * get("model.norm.weight") if rot else E.clone()
    if rot:
        E = torch.cat([rotQ(E[a:a + 8192]) for a in range(0, len(E), 8192)]); lm = torch.cat([rotQ(lm[a:a + 8192]) for a in range(0, len(lm), 8192)])
    hs = [E[s.to(dev)].cpu() for s in ids]; del E; torch.cuda.empty_cache(); cs = rope_tables(); t0 = time.time()
    for i in range(L):
        w = layer_weights(get, i, rotQ, R2, R4) if rot else layer_weights(get, i, R4=R4)
        for k in [k for k in w if k.endswith("weight") and "proj" in k]: w[k] = w_q(w[k], wb)
        for j in range(len(hs)): hs[j] = layer_fwd(w, hs[j].to(dev), cs, ab, R4).cpu()
        del w; torch.cuda.empty_cache()
        if i % 7 == 6: print(f"  {name}: layer {i + 1}/{L}  {time.time() - t0:.0f}s", flush=True)
    nll, cnt = 0.0, 0; fw = None if rot else get("model.norm.weight")
    for j, s in enumerate(ids):
        x = rms(hs[j].to(dev), fw); tgt = s[1:].to(dev)
        for a in range(0, T - 1, 512):
            lg = x[a:min(a + 512, T - 1)] @ lm.T; nll += Fn.cross_entropy(lg, tgt[a:a + 512], reduction="sum").item(); cnt += len(lg)
    return math.exp(nll / cnt)


if __name__ == "__main__":
    args = sys.argv[1:]; nseq = 0; seed = 0
    if "--seed" in args: k = args.index("--seed"); seed = int(args[k + 1]); del args[k:k + 2]
    if "--seqs" in args: k = args.index("--seqs"); nseq = int(args[k + 1]); del args[k:k + 2]
    ids = data(nseq); print(f"WikiText-2 test: {len(ids)} x {T} tokens", flush=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in args or ["fp", "fp_rot", "w4a4", "w4a4_rot"]:
        t0 = time.time(); p = ppl(name, ids, seed)
        print(f"{name:16s} ppl {p:10.3f}   ({time.time() - t0:.0f}s)", flush=True)
        res[f"{name}@{len(ids)}" + (f"#s{seed}" if seed else "")] = dict(config=name, seqs=len(ids), seed=seed, ppl=p, bits=CONFIGS[name][:2], rotate=CONFIGS[name][2], R4=CONFIGS[name][3])
        json.dump(res, open(OUT, "w"), indent=1)
