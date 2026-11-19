"""QuaRot's online Hadamard on DeepSeek-V3.2-Exp's down_proj input: does rotating the one tensor where FP8 wins flip it
to INT8, what does it do to the MLP output, and what does it cost? python experiments/ds_rot_mlp.py [--time-only]

ds_tails.py found the MLP's down_proj input (silu(gate) * up, 18432 wide) is the only V3.2 tensor where FP8-E4M3 beats
INT8 (layer 2), and that V3.2 quantizes it to FP8 without a rotation. QuaRot (arXiv 2404.00456, Sec. 4 stage 1b) puts an
online Hadamard exactly there: a -> a H at run time, W_down -> W_down H offline, so the product is unchanged.

Dense layers 0-2 of V3.2-Exp, exact fp32 forward from the released fp8 weights (as ds_layers.py), 2 texts x 2,048 tokens.
For each rotation x format, the down_proj input is quantized inside the forward pass (every token) and the model runs on:
  rotation  none | had128 (128-point Hadamard per 128-value block, as V3.2's indexer) | full (18432 = 12 x 12 x 128:
            H12 (x) H12 (x) H128, QuaRot's choice for the whole width)
  format    fp8 (V3.2's act_quant: float8_e4m3fn, power-of-2 scale per 128 values) | int8 (absmax scale per 128 values)
Measured per layer:
  bits        log2(rms / rms error) of the quantized input, each 128-value vector counted once (as ds_tails.py)
  mlp_err     ||down(Q(a)) - down(a)|| / ||down(a)||, mean over tokens, weights exact (W H is used through
              Q(a H) H^T W^T, the same product)
  mlp_err_w8  the same with W_down H re-quantized to fp8 128x128 blocks, as V3.2 would have to store it (rotated only)
  h_err       ||h - h_ref|| / ||h_ref|| of the residual stream after the layer, errors carried from earlier layers
Cost (GTX 1650): our INT8 down_proj (act_quant_kmajor + int8_gemm_v2, K = 18432, N = 7168) with and without the
rotation, as a cuBLAS fp32 product per 128-block (post 5's fastest path) or the three-factor full transform.
-> results/ds_rot_mlp.json
"""
import json, math, os, sys, time
import torch, torch.nn.functional as Fn
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ds_fetch as F
import ds_layers as D
from proxy import texts, hadamard, dev
from ds_layer0 import embed_rows, freqs_cis, rms
from quarot import paley1, sylvester

N = 2048; D.N = N; I = 18432
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ds_rot_mlp.json")
H128 = hadamard(128); H12 = (paley1(11) / math.sqrt(12)).float().to(dev)


def rot(a, kind, inverse=False):
    """a [n, 18432] -> a R (or a R^T). Both Hadamards are symmetric up to H12, which is not: use H12^T for the inverse."""
    if kind == "none": return a
    if kind == "had128": return (a.reshape(-1, 128) @ H128).reshape(a.shape)       # H128 is symmetric and orthonormal
    h12 = H12.T if inverse else H12
    y = a.reshape(-1, 12, 12, 128) @ H128
    y = torch.einsum("nabk,bc->nack", y, h12); y = torch.einsum("nabk,ac->ncbk", y, h12)
    return y.reshape(a.shape)


def q8(x, fmt):  # per 128 values
    v = x.reshape(-1, 128); am = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    if fmt == "fp8":
        s = torch.exp2(torch.ceil(torch.log2(am / 448.0)))
        y = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    else:
        s = am / 127.0; y = torch.round(v / s).clamp(-127, 127) * s
    return y.reshape(x.shape)


def bits(x, y):
    a, b = x.reshape(-1, 128), y.reshape(-1, 128)
    return (-0.5 * torch.log2(((a - b).pow(2).mean(-1) / a.pow(2).mean(-1).clamp_min(1e-30)).mean())).item()


def fp8_blocks(w):  # [r, c] -> fp8 128x128-block quantized (V3.2's weight format)
    r, c = w.shape; v = w.view(r // 128, 128, c // 128, 128); am = v.abs().amax((1, 3), keepdim=True).clamp_min(1e-12)
    s = am / 448.0; return ((v / s).to(torch.float8_e4m3fn).float() * s).view(r, c)


VARIANTS = [(r, f) for r in ("none", "had128", "full") for f in ("fp8", "int8")]


@torch.no_grad()
def down(L, a, variant, stats):
    """down_proj with the input quantized as `variant` (None = exact)."""
    y_ref = L.lin(a, "down_proj")
    if variant is None: return y_ref
    r, f = variant; z = rot(a, r); zq = q8(z, f); y = L.lin(rot(zq, r, inverse=True), "down_proj")
    e = lambda yy: ((yy - y_ref).norm(dim=-1) / y_ref.norm(dim=-1).clamp_min(1e-30)).mean().item()
    st = dict(bits=bits(z, zq), mlp_err=e(y))
    if r != "none":  # W H re-quantized to fp8 blocks: y = zq (fp8(W H))^T, in row blocks of W
        yw = torch.empty_like(y_ref)
        for b0 in range(0, 7168, 1024):
            wr = rot(L.deq("down_proj", b0, b0 + 1024), r)                       # rows of W, times R: (W R)
            yw[:, b0:b0 + 1024] = zq @ fp8_blocks(wr).T
        st["mlp_err_w8"] = e(yw)
    for k, v in st.items(): stats.setdefault(k, []).append((v, len(a)))
    return y


@torch.no_grad()
def layer(L, h, fc, variant, stats):
    A = D.project(L, h, fc); o = torch.empty(N, D.HM * D.DV, device=dev)
    for a0 in range(0, N, 64):
        p = list(range(a0, a0 + 64)); lg = D.logits(A, *D.mq(L, A, p, fc), p)
        sc = D.iscore(D.iq(L, A, p, fc), A["ki"], A["wi"][p]).masked_fill(torch.arange(N, device=dev)[None] > torch.tensor(p, device=dev)[:, None], float("-inf"))
        o[a0:a0 + 64] = D.attend(L, A, lg, sc.topk(min(D.K, a0 + 64), -1).indices).flatten(1)
    h = h + L.lin(o, "o_proj"); del o, A
    for a0 in range(0, N, 512):
        x = rms(h[a0:a0 + 512], L.v["post_attention_layernorm"])
        a = Fn.silu(L.lin(x, "gate_proj")) * L.lin(x, "up_proj")
        # BOS (position 0) is quantized like every token, but left out of the stats: its activations are atypical
        h[a0:a0 + 512] += torch.cat([down(L, a[:1], variant, {}), down(L, a[1:], variant, stats)]) if a0 == 0 else down(L, a, variant, stats)
    return h


def timing():
    import triton
    from kernels_v2 import act_quant_kmajor, int8_gemm_v2, kmajor
    from kernels import act_quant
    bench = lambda f: triton.testing.do_bench(f, warmup=25, rep=100)
    w = torch.randn(7168, I, device=dev); wq, ws = act_quant(w); wq = wq.view(7168, I)
    bT = kmajor(wq); bs = ws.view(7168, I // 128)[::128].contiguous()  # block scales [N/128, K/128]
    del w, wq; torch.cuda.empty_cache(); rows = []
    for M in (1, 16, 2048):
        a = torch.randn(M, I, device=dev)
        def g(x): aT, as_ = act_quant_kmajor(x); return int8_gemm_v2(aT, as_, bT, bs)
        t0 = bench(lambda: g(a)); t1 = bench(lambda: g(rot(a, "had128"))); t2 = bench(lambda: g(rot(a, "full")))
        tr1 = bench(lambda: rot(a, "had128")); tr2 = bench(lambda: rot(a, "full"))
        rows.append(dict(M=M, int8_down=t0, int8_down_had128=t1, int8_down_full=t2, had128_only=tr1, full_only=tr2))
        print(f"  M={M:5d}: INT8 down_proj {t0:.3f} ms | + had128 {t1:.3f} ms (+{100 * (t1 / t0 - 1):.0f}%) | + full {t2:.3f} ms (+{100 * (t2 / t0 - 1):.0f}%)", flush=True)
        del a; torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if "--time-only" not in sys.argv:
        x = torch.randn(8, I, device=dev); assert (rot(rot(x, "full"), "full", True) - x).abs().max() < 1e-4 and (rot(rot(x, "had128"), "had128", True) - x).abs().max() < 1e-4
        assert abs(rot(x, "full").norm() / x.norm() - 1) < 1e-5
        tok = Tokenizer.from_file(os.path.join(F.HERE, "tokenizer.json")); fc = freqs_cis(N)
        seqs = {n: [0] + tok.encode(t).ids[:N - 1] for n, t in texts().items()}
        E = embed_rows(sorted({i for s in seqs.values() for i in s}))
        h0 = {n: torch.stack([E[i] for i in s]).float() for n, s in seqs.items()}; del E
        hs = {v: dict(h0) for v in [None] + VARIANTS}; rows = []
        for li in range(3):
            t0 = time.time(); L = D.Layer(li, full=True)
            for v in [None] + VARIANTS:
                st = {}
                for n in seqs: hs[v][n] = layer(L, hs[v][n].to(dev), fc, v, st).cpu()
                if v is None: continue
                r = {k: sum(a * b for a, b in x) / sum(b for _, b in x) for k, x in st.items()}
                r["h_err"] = sum(((hs[v][n][1:] - hs[None][n][1:]).norm(dim=-1) / hs[None][n][1:].norm(dim=-1)).mean().item() for n in seqs) / len(seqs)
                rows.append(dict(layer=li, rot=v[0], fmt=v[1], **r))
                print(f"L{li} {v[0]:7s} {v[1]:5s} bits {r['bits']:.2f}  mlp_err {100 * r['mlp_err']:.3f}%"
                      + (f"  (fp8 W H: {100 * r['mlp_err_w8']:.3f}%)" if "mlp_err_w8" in r else "") + f"  h_err {100 * r['h_err']:.4f}%", flush=True)
            del L; torch.cuda.empty_cache(); print(f"  layer {li}: {time.time() - t0:.0f}s", flush=True)
        res["rows"] = rows
    print("timing (GTX 1650, K = 18432, N = 7168):"); res["timing"] = timing()
    res["setup"] = dict(model="DeepSeek-V3.2-Exp dense layers 0-2", N=N, texts=2)
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
