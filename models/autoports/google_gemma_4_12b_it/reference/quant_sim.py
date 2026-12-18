#!/usr/bin/env python
"""CPU simulation of the device's weight (and optional activation) quantization for google/gemma-4-12B-it.

Never imports ttnn.

* bfp8_quant(w):   bit-exact torch model of ttnn.from_torch(fp32 [K, N], dtype=bfloat8_b, layout=TILE) followed by
                   unpacking: blocks of 16 consecutive N (one face row of a 32x32 tile) share the max fp32 exponent;
                   each 24-bit significand is shifted right by (shared - own exponent) (bits shifted out are lost), then
                   rounded to 7 bits at bit 17 with round-half-to-even, clamped to 127; exponent-0 inputs -> 0; -0 -> +0.
                   Source: tt_metal/impl/data_format/bfp_simd.hpp row_scalar / row_avx2 / row_avx512.
* read_tensorbin_bfp8(path, K, N): decode a ttnn tensor cache file (BFLOAT8_B, TILE) to fp32 [K, N] (for checking).
* folded_layer(ck, i): the fp32 [K, N] matrices the device multiplies (same folding as tt/weights.py).
* Model: layer-streamed fp32 forward over a whole sequence with a per-(layer, matrix) precision map
         ("fp32" | "bf16" | "bfp8"), optional bfp8 K/V and bf16 activations; per-position KL vs the fp32 goldens.

CLI
  python quant_sim.py verify-packer                     # compare bfp8_quant against the device tensor cache, bit for bit
  python quant_sim.py run --text reasoning --config all_bfp8 [--config ...]   # see CONFIGS
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

GOLD = Path("/home/ttuser/bringup-gemma4-12b-p150/work/goldens")
SCRATCH = Path("/home/ttuser/bringup-gemma4-12b-p150/work/acc_investigation")
TENSOR_CACHE = Path("/home/ttuser/bringup-gemma4-12b-p150/work/tensor_cache")
PREFIX = "model.language_model."
KINDS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
N_LAYERS = 48
HIDDEN = 3840
VOCAB = 262144
EPS = 1e-6
SOFTCAP = 30.0
WINDOW = 1024


# ----------------------------------------------------------------------------------------------
# bfp8_b packer model
# ----------------------------------------------------------------------------------------------
def bfp8_quant(w, block_dim=-1, chunk_rows=1 << 14):
    """fp32 tensor -> fp32 tensor holding the bfp8_b values the device stores.  Blocks of 16 consecutive elements along
    block_dim (the tile-row direction: N of a [K, N] weight, head_dim of a KV row, K of an activation [M, K])."""
    w = w.float()
    if block_dim not in (-1, w.dim() - 1):
        return bfp8_quant(w.movedim(block_dim, -1).contiguous(), -1, chunk_rows).movedim(-1, block_dim)
    shape = w.shape
    assert shape[-1] % 16 == 0, shape
    flat = w.reshape(-1, shape[-1])
    out = torch.empty_like(flat)
    for s in range(0, flat.shape[0], chunk_rows):
        out[s : s + chunk_rows] = _bfp8_rows(flat[s : s + chunk_rows])
    return out.reshape(shape)


def _bfp8_rows(x):
    R, N = x.shape
    b = x.contiguous().view(torch.int32).reshape(R, N // 16, 16)
    exp = (b >> 23) & 255
    shared = exp.amax(-1, keepdim=True)
    diff = shared - exp
    man = (b & 0x7FFFFF) | 0x800000
    man = torch.where(diff >= 32, torch.zeros_like(man), man >> diff.clamp(max=31))
    man = (man + 0xFFFF + ((man >> 17) & 1)) >> 17  # round half to even at bit 17 (24 - 7)
    man = man.clamp(max=127)
    man = torch.where(exp == 0, torch.zeros_like(man), man)
    neg = b < 0
    # value = man / 64 * 2^(shared - 127)
    scale = torch.ldexp(torch.ones(1), (shared - 133).float())  # 2^(shared-127-6)
    val = man.float() * scale
    val = torch.where(neg, -val, val)
    val = torch.where(man == 0, torch.zeros_like(val), val)
    return val.reshape(R, N)


def bf16_round(w):
    return w.float().to(torch.bfloat16).float()


def trunc_sig(x, bits):
    """keep `bits` significant bits (hidden bit included) of fp32 values, truncating toward zero."""
    m = -(1 << (24 - bits))
    return (x.float().contiguous().view(torch.int32) & m).view(torch.float32)


def read_tensorbin_bfp8(path, K, N, k_rows=None):
    """Decode a ttnn .tensorbin (BFLOAT8_B, TILE, interleaved row-major tiles) into fp32 [K, N] (first k_rows rows)."""
    Kt, Nt = K // 32, N // 32
    with open(path, "rb") as f:
        hdr = int.from_bytes(f.read(8), "little")
        f.seek(0, 2)
        assert f.tell() - 8 - hdr == Kt * Nt * 1088, (f.tell() - 8 - hdr, Kt * Nt * 1088)
        kt = Kt if k_rows is None else k_rows // 32
        f.seek(8 + hdr)
        data = torch.frombuffer(bytearray(f.read(kt * Nt * 1088)), dtype=torch.uint8)
    t = data.reshape(kt, Nt, 1088)
    exps = t[..., :64].int()  # [kt, Nt, 64]: face f row r at f*16+r
    man = t[..., 64:].reshape(kt, Nt, 64, 16).int()
    val = (man & 127).float() * torch.ldexp(torch.ones(1), (exps - 133).float())[..., None]
    val = torch.where(man >= 128, -val, val)  # [kt, Nt, 64 rows, 16]
    val = val.reshape(kt, Nt, 2, 2, 16, 16)  # tr, tc, r, c
    return val.permute(0, 2, 4, 1, 3, 5).reshape(kt * 32, N)  # (kt, tr, r) x (Nt, tc, c)


# ----------------------------------------------------------------------------------------------
# checkpoint + folding (same expressions as tt/weights.py layer_host_weights)
# ----------------------------------------------------------------------------------------------
def snapshot_path():
    os.environ.setdefault("HF_HOME", "/home/ttuser/bringup-gemma4-12b-p150/hf")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        "google/gemma-4-12B-it", revision="43c9d014b231474fa7212dbb48a762566c2b255d", local_files_only=True
    )


class Checkpoint:
    def __init__(self):
        from safetensors import safe_open

        self.f = safe_open(os.path.join(snapshot_path(), "model.safetensors"), "pt")
        self.cfg = json.load(open(os.path.join(snapshot_path(), "config.json")))["text_config"]

    def get(self, name):
        return self.f.get_tensor(PREFIX + name)

    def is_full(self, i):
        return self.cfg["layer_types"][i] == "full_attention"


def folded_layer(ck, i):
    g = lambda n: ck.get(f"layers.{i}.{n}").float()
    w_in = g("input_layernorm.weight")
    w_pf = g("pre_feedforward_layernorm.weight")
    out = {
        "wq": (g("self_attn.q_proj.weight").T * w_in[:, None]),
        "wk": (g("self_attn.k_proj.weight").T * w_in[:, None]),
        "wo": g("self_attn.o_proj.weight").T.contiguous(),
        "wg": (g("mlp.gate_proj.weight").T * w_pf[:, None]),
        "wu": (g("mlp.up_proj.weight").T * w_pf[:, None]),
        "wd": g("mlp.down_proj.weight").T.contiguous(),
        "q_norm": g("self_attn.q_norm.weight"),
        "k_norm": g("self_attn.k_norm.weight"),
        "post_attn": g("post_attention_layernorm.weight"),
        "post_ff": g("post_feedforward_layernorm.weight"),
        "scalar": float(g("layer_scalar")[0]),
    }
    if not ck.is_full(i):
        out["wv"] = g("self_attn.v_proj.weight").T * w_in[:, None]
    return out


def folded_lm_head(ck):
    emb = ck.get("embed_tokens.weight").float()
    return (emb * ck.get("norm.weight").float()[None, :]).T.contiguous()  # [3840, V]


def qcache_path(name):
    d = SCRATCH / "qcache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.pt"


def bfp8_layer_cached(ck, i, fold=None):
    """bfp8-quantized folded matrices of layer i, stored exactly as bf16 (7-bit significands fit) on disk."""
    p = qcache_path(f"l{i:02d}_bfp8")
    if p.exists():
        return {k: v.float() for k, v in torch.load(p).items()}
    fold = fold or folded_layer(ck, i)
    q = {k: bfp8_quant(fold[k]) for k in KINDS if k in fold}
    qb = {k: v.to(torch.bfloat16) for k, v in q.items()}
    for k in q:
        assert torch.equal(qb[k].float(), q[k]), k
    torch.save(qb, p)
    return q


def lm_head_cached(ck, prec):
    if prec == "fp32":
        return folded_lm_head(ck)
    if prec == "bf16":
        return bf16_round(folded_lm_head(ck))
    p = qcache_path("lm_head_bfp8")
    if p.exists():
        return torch.load(p).float()
    q = bfp8_quant(folded_lm_head(ck))
    qb = q.to(torch.bfloat16)
    assert torch.equal(qb.float(), q)
    torch.save(qb, p)
    return q


# ----------------------------------------------------------------------------------------------
# forward
# ----------------------------------------------------------------------------------------------
def rms(x):
    return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + EPS, -0.5)


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def mask(S, window):
    i = torch.arange(S)[:, None]
    j = torch.arange(S)[None, :]
    ok = j <= i
    if window is not None:
        ok &= j > i - window
    return torch.zeros(S, S).masked_fill(~ok, float("-inf"))


def gelu_tanh(x):
    return torch.nn.functional.gelu(x, approximate="tanh")


def act_q(x, mode):
    """activation rounding at a matmul input: None | 'bf16' | 'bfp8' (blocks along the last dim = K)."""
    if mode is None:
        return x
    if mode == "bf16":
        return bf16_round(x)
    if mode == "bf16t7":  # bf16, then the HiFi2 SrcB view: hidden bit + 6 MSBs (last mantissa bit truncated)
        return trunc_sig(bf16_round(x), 7)
    if mode == "bfp8":
        return bfp8_quant(x)
    raise ValueError(mode)


@torch.no_grad()
def layer_forward(h, W, full, cos, sin, msk, opts):
    """h [S, 3840] fp32; W: matrices [K, N] fp32 (already rounded) + vectors."""
    S = h.shape[0]
    nh = 16
    hd = 512 if full else 256
    kvh = 1 if full else 8
    aq = opts.get("act")
    x = act_q(rms(h), aq)
    q = (x @ W["wq"]).view(S, nh, hd)
    k_raw = (x @ W["wk"]).view(S, kvh, hd)
    v_raw = k_raw if full else (x @ W["wv"]).view(S, kvh, hd)
    q = rms(q) * W["q_norm"]
    k = rms(k_raw) * W["k_norm"]
    q = q * cos[:, None] + rot_half(q) * sin[:, None]
    k = k * cos[:, None] + rot_half(k) * sin[:, None]
    v = rms(v_raw)
    kv = {"bfp8": "k8v8", "bf16": "k16v16"}.get(opts.get("kv"), opts.get("kv")) or ""
    kv, _, where = kv.partition("@")  # e.g. "k8v8", "k8", "v8@full", "k16v8@slide"
    if not where or where == ("full" if full else "slide"):
        if "k8" in kv:
            k = bfp8_quant(k)  # cache layout [kvh, S, hd] tiles: blocks of 16 along head_dim
        elif "k16" in kv:
            k = bf16_round(k)
        if "v8" in kv:
            v = bfp8_quant(v)
        elif "v16" in kv:
            v = bf16_round(v)
    if opts.get("q"):
        q = act_q(q, opts["q"])
    rep = nh // kvh
    qt = q.permute(1, 0, 2)  # [nh, S, hd]
    kt = k.permute(1, 0, 2).repeat_interleave(rep, 0)
    vt = v.permute(1, 0, 2).repeat_interleave(rep, 0)
    sc = qt @ kt.transpose(1, 2) + msk
    if opts.get("probs"):  # flash-style: P = exp(s - max) rounded; numerator uses the matmul (SrcB) view of P
        e = bf16_round(torch.exp(sc - sc.amax(-1, keepdim=True)))
        ao = (act_q(e, opts["probs"]) @ vt) / e.sum(-1, keepdim=True)
    else:
        ao = torch.softmax(sc, dim=-1) @ vt
    ao = ao.permute(1, 0, 2).reshape(S, nh * hd)
    o = act_q(ao, aq) @ W["wo"]
    r1 = h + rms(o) * W["post_attn"]
    if opts.get("resid") == "bf16":
        r1 = bf16_round(r1)
    pf = act_q(rms(r1), aq)
    a = gelu_tanh(pf @ W["wg"]) * (pf @ W["wu"])
    d = act_q(a, aq) @ W["wd"]
    r2 = r1 + rms(d) * W["post_ff"]
    out = r2 * W["scalar"]
    if opts.get("resid") == "bf16":
        out = bf16_round(out)
    return out


def logsoftmax64(z):
    z = z.double()
    return (z - torch.logsumexp(z, dim=-1, keepdim=True)).float()


class Sim:
    def __init__(self, threads=10):
        torch.set_num_threads(threads)
        self.ck = Checkpoint()
        self.rope = torch.load(GOLD / "rope_tables.pt")
        self._lm = {}

    def layer_weights(self, i, prec):
        """prec: dict kind -> 'fp32'|'bf16'|'bfp8'."""
        fold = folded_layer(self.ck, i)
        need_q = any(prec[k] == "bfp8" for k in KINDS if k in fold)
        q = bfp8_layer_cached(self.ck, i, fold) if need_q else None
        W = dict(fold)
        for k in KINDS:
            if k not in fold:
                continue
            p = prec[k]
            W[k] = fold[k] if p == "fp32" else (bf16_round(fold[k]) if p == "bf16" else q[k])
        return W

    @torch.no_grad()
    def run(self, text, precision, opts=None, from_golden_layer=None, layer_log=None):
        """precision(i, kind) -> str; kind 'lm_head' with i=None.  Returns per-position KL [S] etc."""
        opts = opts or {}
        d = GOLD / "short" / text
        S = torch.load(d / "ids.pt").numel()
        h = torch.load(d / "embeddings.pt").float()
        if opts.get("resid") == "bf16":
            h = bf16_round(h)
        masks = {True: mask(S, None), False: mask(S, WINDOW)}
        pcc = []
        t0 = time.time()
        for i in range(N_LAYERS):
            full = self.ck.is_full(i)
            rt = self.rope["full_attention" if full else "sliding_attention"]
            W = self.layer_weights(i, {k: precision(i, k) for k in KINDS})
            h = layer_forward(h, W, full, rt["cos"][:S], rt["sin"][:S], masks[full], opts)
            gold = torch.load(d / f"layer_{i:02d}.pt")["output"]
            e = (h - gold).norm() / gold.norm()
            c = torch.corrcoef(torch.stack([h.flatten(), gold.flatten()]))[0, 1].item()
            pos_err = ((h - gold).norm(dim=-1) / gold.norm(dim=-1)).float()
            pcc.append({"layer": i, "rel_l2": e.item(), "pcc": c, "pos_rel": pos_err})
            if layer_log:
                layer_log(f"  layer {i:2d} rel_l2 {e.item():.3e} pcc {c:.6f}  {time.time() - t0:.0f}s")
        lp = precision(None, "lm_head")
        if lp not in self._lm:
            self._lm = {lp: lm_head_cached(self.ck, lp)}
        Wl = self._lm[lp]
        normed = rms(h)
        ref = torch.load(d / "logits.pt")["logprobs_fp16"]
        kl = torch.empty(S, dtype=torch.float64)
        top1 = torch.empty(S, dtype=torch.long)
        ref_top1 = torch.empty(S, dtype=torch.long)
        ref_ptop = torch.empty(S)
        for s in range(0, S, 64):
            z = torch.tanh((normed[s : s + 64] @ Wl) / SOFTCAP) * SOFTCAP
            t = logsoftmax64(z).double()
            r = ref[s : s + 64].double()
            r = r - torch.logsumexp(r, -1, keepdim=True)
            p = r.exp()
            kl[s : s + 64] = (p * (r - t)).sum(-1)
            top1[s : s + 64] = t.argmax(-1)
            ref_top1[s : s + 64] = r.argmax(-1)
            ref_ptop[s : s + 64] = p.max(-1).values.float()
        return {
            "kl": kl,
            "top1": top1,
            "ref_top1": ref_top1,
            "ref_ptop": ref_ptop,
            "layers": pcc,
            "wall_s": time.time() - t0,
        }


def stats(kl, agree):
    return {
        "kl_mean": kl.mean().item(),
        "kl_p95": torch.quantile(kl, 0.95).item(),
        "kl_max": kl.max().item(),
        "top1": agree.float().mean().item(),
    }


# ----------------------------------------------------------------------------------------------
# configurations
# ----------------------------------------------------------------------------------------------
ATTN = ("wq", "wk", "wv", "wo")
MLP = ("wg", "wu", "wd")


def make_precision(spec):
    """spec string: comma-separated rules applied in order on top of the base.
    base 'fp32' | 'bf16' | 'bfp8';  rule '<prec>:<kinds>:<layers>' with kinds like wq+wk or attn|mlp|all|lm_head,
    layers 'a-b' or 'a+b+c' or 'all'.  Example: 'bfp8,bf16:lm_head,bf16:mlp:30-47'."""
    parts = spec.split(",")
    base = parts[0]
    rules = []
    for r in parts[1:]:
        p, kinds, *ls = r.split(":")
        ks = {"attn": ATTN, "mlp": MLP, "all": KINDS + ("lm_head",), "lm_head": ("lm_head",)}.get(kinds)
        ks = set(ks) if ks else set(kinds.split("+"))
        lay = ls[0] if ls else "all"
        if lay == "all":
            L = set(range(N_LAYERS))
        elif "-" in lay:
            a, b = lay.split("-")
            L = set(range(int(a), int(b) + 1))
        else:
            L = {int(x) for x in lay.split("+")}
        rules.append((p, ks, L))

    def prec(i, kind):
        out = base
        for p, ks, L in rules:
            if kind in ks and (kind == "lm_head" or i in L):
                out = p
        return out

    return prec


def matrix_bytes(spec):
    """DRAM bytes per decode step for a precision spec (bfp8 1088 B per 32x32 tile, bf16 2048 B)."""
    ck_shapes = {}
    tile_b = {"bfp8": 1088, "bf16": 2048, "fp32": 4096}
    prec = make_precision(spec)
    total = 0
    for i in range(N_LAYERS):
        full = i % 6 == 5
        hd = 512 if full else 256
        kvh = 1 if full else 8
        shapes = {
            "wq": (HIDDEN, 16 * hd),
            "wk": (HIDDEN, kvh * hd),
            "wo": (16 * hd, HIDDEN),
            "wg": (HIDDEN, 15360),
            "wu": (HIDDEN, 15360),
            "wd": (15360, HIDDEN),
        }
        if not full:
            shapes["wv"] = (HIDDEN, kvh * hd)
        for k, (a, b) in shapes.items():
            total += (a // 32) * (b // 32) * tile_b[prec(i, k)]
    total += (HIDDEN // 32) * (VOCAB // 32) * tile_b[prec(None, "lm_head")]
    return total


def _cli():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify-packer")
    p.add_argument("--layers", default="0,5,31,46")
    p = sub.add_parser("run")
    p.add_argument("--text", nargs="+", default=["reasoning"])
    p.add_argument("--config", nargs="+", required=True, help="precision spec(s), see make_precision")
    p.add_argument("--kv", default=None)
    p.add_argument("--act", default=None)
    p.add_argument("--resid", default=None)
    p.add_argument("--q", default=None)
    p.add_argument("--probs", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--layer-log", action="store_true")
    a = ap.parse_args()

    if a.cmd == "verify-packer":
        torch.set_num_threads(8)
        ck = Checkpoint()
        for i in [int(x) for x in a.layers.split(",")]:
            f = folded_layer(ck, i)
            for k in KINDS:
                if k not in f:
                    continue
                K, N = f[k].shape
                dev = read_tensorbin_bfp8(TENSOR_CACHE / f"l{i}_{k}_bfp8_dtype_BFLOAT8_B_layout_TILE.tensorbin", K, N)
                sim = bfp8_quant(f[k])
                nd = (dev != sim).sum().item()
                print(f"layer {i} {k} [{K},{N}] mismatches {nd} / {K * N}", flush=True)
        dev = read_tensorbin_bfp8(
            TENSOR_CACHE / "lm_head_bfp8_dtype_BFLOAT8_B_layout_TILE.tensorbin", HIDDEN, VOCAB, 512
        )
        sim = bfp8_quant(folded_lm_head(ck)[:512])
        print(f"lm_head mismatches {(dev != sim).sum().item()} / {dev.numel()}", flush=True)
        return

    sim = Sim(a.threads)
    opts = {"kv": a.kv, "act": a.act, "resid": a.resid, "q": a.q, "probs": a.probs}
    outdir = SCRATCH / "runs"
    outdir.mkdir(parents=True, exist_ok=True)
    for spec in a.config:
        for text in a.text:
            log = (lambda s: print(s, flush=True)) if a.layer_log else None
            r = sim.run(text, make_precision(spec), opts, layer_log=log)
            st = stats(r["kl"], r["top1"] == r["ref_top1"])
            name = f"{text}__{spec.replace(':', '_').replace(',', '__')}{a.tag}"
            torch.save({**r, "spec": spec, "opts": opts, "stats": st}, outdir / f"{name}.pt")
            worst = torch.topk(r["kl"], 6)
            ws = ", ".join(f"{int(p)}:{v:.2f}" for v, p in zip(worst.values.tolist(), worst.indices.tolist()))
            print(
                f"RESULT {text:<11} {spec:<40} {json.dumps({k: v for k, v in opts.items() if v})} "
                f"mean {st['kl_mean']:.4f} p95 {st['kl_p95']:.4f} max {st['kl_max']:.2f} top1 {st['top1']:.4f} "
                f"bytes {matrix_bytes(spec) / 1e9:.2f}GB worst [{ws}] {r['wall_s']:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    _cli()
