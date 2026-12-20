#!/usr/bin/env python
"""fp32 CPU reference for google/gemma-4-12B-it (text path).

Library + CLI.  Never imports ttnn.

* load_model():     HF Gemma4UnifiedForCausalLM built from the text config of the unified
                    checkpoint, every tensor copied (bf16 -> fp32) from model.safetensors with
                    key mapping model.language_model.* -> model.*; coverage and exact equality
                    are asserted (verify_weights).
* layer_goldens():  per-layer inputs/outputs/KV (+ intermediates for layers 0 and 5) via an explicit,
                    fully decomposed fp32 layer forward that is cross-checked against the HF layers.
* score_sequence(): teacher-forced next-token distributions at chosen positions, chunked with a KV
                    cache, so 32K tokens fit on CPU.  Saves float16 log-softmax [n, 262144] + top-1.
* timing():         seconds per 1K tokens.

Conventions
  position p = input index p; its distribution predicts token p+1 (target = ids[p+1]).
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

os.environ.setdefault("HF_HOME", "/home/ttuser/bringup-gemma4-12b-p150/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = "google/gemma-4-12B-it"
REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
HERE = Path(__file__).resolve().parent
TEXTS = HERE / "texts"
GOLDENS = Path("/home/ttuser/bringup-gemma4-12b-p150/work/goldens")
VOCAB = 262144


def snapshot_dir():
    from huggingface_hub import snapshot_download

    return snapshot_download(REPO, revision=REVISION, local_files_only=True)


def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(REPO, revision=REVISION)


def logsoftmax64(z):
    """log-softmax over the last dim with the normaliser in float64 (an fp32 sum over 262144 terms is only good to ~1e-5)."""
    z = z.double()
    return (z - torch.logsumexp(z, dim=-1, keepdim=True)).float()


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return -1.0


# ----------------------------------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------------------------------
def _map_key(k):
    """safetensors key -> HF Gemma4UnifiedForCausalLM state_dict key, or None to skip."""
    pre = "model.language_model."
    if k.startswith(pre):
        return "model." + k[len(pre) :]
    return None  # vision_embedder / embed_vision / embed_audio: not part of the text path


def load_model(threads=10, embed_scale_bf16=False, attn_impl="sdpa", min_free_gb=40.0, dtype=torch.float32):
    """Load the text model in true fp32 (bf16 weights upcast exactly).

    embed_scale_bf16: HF's fp32 run multiplies embeddings by fp32 sqrt(3840)=61.9677; a bf16 run
    multiplies by bf16(sqrt(3840))=62.0.  Default False = true fp32.
    dtype: torch.float32 (the reference) or torch.bfloat16 (the checkpoint's own weights, 24 GB, for a check that
    cannot get the fp32 model's RAM; not a golden).
    """
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedForCausalLM,
        Gemma4UnifiedTextRotaryEmbedding,
    )

    torch.set_num_threads(threads)
    free = mem_available_gb()
    need = 50 if dtype == torch.float32 else 26
    if free < min_free_gb + need:
        raise RuntimeError(
            f"MemAvailable {free:.0f} GB too low to load the {need - 2} GB {dtype} model and keep {min_free_gb} GB free"
        )

    cfg = AutoConfig.from_pretrained(REPO, revision=REVISION)
    tcfg = cfg.text_config
    tcfg._attn_implementation = attn_impl
    torch.set_default_dtype(torch.float32)
    with torch.device("meta"):
        model = Gemma4UnifiedForCausalLM(tcfg)
    if dtype != torch.float32:
        model.to(dtype)
    model.to_empty(device="cpu")
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "lm_head not tied"

    sd = model.state_dict()
    loaded = set()
    path = os.path.join(snapshot_dir(), "model.safetensors")
    with safe_open(path, "pt") as f, torch.no_grad():
        for k in f.keys():
            mk = _map_key(k)
            if mk is None:
                continue
            assert mk in sd, f"checkpoint key {k} has no model parameter {mk}"
            t = f.get_tensor(k)
            assert t.shape == sd[mk].shape, (k, t.shape, sd[mk].shape)
            sd[mk].copy_(t.to(dtype))
            loaded.add(mk)
    missing = [k for k in sd if k not in loaded and k != "lm_head.weight"]
    assert not missing, f"model tensors not loaded from the checkpoint: {missing[:10]} ({len(missing)})"

    # non-persistent buffers were created on 'meta'; rebuild them on CPU
    model.model.rotary_emb = Gemma4UnifiedTextRotaryEmbedding(tcfg)
    scale = tcfg.hidden_size**0.5
    if embed_scale_bf16:
        scale = float(torch.tensor(scale).bfloat16().float())
    model.model.embed_tokens.embed_scale.fill_(scale)
    model.eval().requires_grad_(False)
    for n, b in list(model.named_buffers()) + list(model.named_parameters()):
        ok_dtype = b.dtype == dtype or (dtype != torch.float32 and "rotary" in n)  # rotary inv_freq stays fp32
        assert b.device.type == "cpu" and ok_dtype and torch.isfinite(b).all(), (n, b.dtype, b.device)
    model.ref_loaded_keys = loaded
    model.ref_embed_scale = scale
    return model


def verify_weights(model):
    """Re-read the safetensors file and require every language-model tensor to equal the model's value."""
    from safetensors import safe_open

    sd = model.state_dict()
    path = os.path.join(snapshot_dir(), "model.safetensors")
    n = 0
    bad = []
    with safe_open(path, "pt") as f:
        for k in f.keys():
            mk = _map_key(k)
            if mk is None:
                continue
            if not torch.equal(sd[mk], f.get_tensor(k).float()):
                bad.append(k)
            n += 1
    assert not bad, f"weights differ from checkpoint: {bad[:5]}"
    ls = torch.stack([model.model.layers[i].layer_scalar.reshape(()) for i in range(len(model.model.layers))])
    return {"n_tensors_checked": n, "layer_scalars": ls.tolist(), "embed_scale": model.ref_embed_scale}


def rope_tables(n_positions, out_path=None):
    """fp32 cos/sin tables [n, head_dim] (HF layout: freqs duplicated, rotate_half pairing i <-> i+hd/2) per layer type.
    full_attention: proportional RoPE, head_dim 512, theta 1e6, only the first 64 frequencies of each half are non-zero
    (partial_rotary_factor 0.25; the other 192 have angle 0 -> cos 1, sin 0).  sliding_attention: default RoPE, head_dim 256, theta 1e4.
    """
    from transformers import AutoConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextRotaryEmbedding

    tcfg = AutoConfig.from_pretrained(REPO, revision=REVISION).text_config
    rot = Gemma4UnifiedTextRotaryEmbedding(tcfg)
    pos = torch.arange(n_positions)[None]
    x = torch.zeros(1, 1, 1)
    res = {}
    for lt in ("sliding_attention", "full_attention"):
        cos, sin = rot(x, pos, lt)
        res[lt] = {"cos": cos[0].float(), "sin": sin[0].float(), "inv_freq": getattr(rot, f"{lt}_inv_freq").clone()}
    if out_path:
        torch.save(res, out_path)
    return res


# ----------------------------------------------------------------------------------------------
# explicit (decomposed) layer forward: for goldens
# ----------------------------------------------------------------------------------------------
def _mask(S, window):
    i = torch.arange(S)[:, None]
    j = torch.arange(S)[None, :]
    ok = j <= i
    if window is not None:
        ok &= j > i - window
    return torch.zeros(S, S).masked_fill(~ok, float("-inf"))


@torch.no_grad()
def explicit_layer(model, i, h, cos, sin, mask, intermediates=False):
    """h [1,S,3840] fp32.  Returns out [1,S,3840], k [kvh,S,hd] (after norm+rope), v [kvh,S,hd], dict."""
    from transformers.models.gemma4_unified.modeling_gemma4_unified import apply_rotary_pos_emb, repeat_kv

    L = model.model.layers[i]
    a = L.self_attn
    S = h.shape[1]
    hd = a.head_dim
    d = {}
    x = L.input_layernorm(h)
    d["input_layernorm"] = x
    q_raw = a.q_proj(x).view(1, S, -1, hd)
    q = apply_rotary_pos_emb(a.q_norm(q_raw), cos, sin, unsqueeze_dim=2)  # [1,S,H,hd]
    k_raw = a.k_proj(x).view(1, S, -1, hd)
    v_raw = a.v_proj(x).view(1, S, -1, hd) if a.v_proj is not None else k_raw
    k = apply_rotary_pos_emb(a.k_norm(k_raw), cos, sin, unsqueeze_dim=2)  # [1,S,KVH,hd]
    v = a.v_norm(v_raw)
    d.update(q_after_norm_rope=q, k_after_norm_rope=k, v_after_norm=v)
    if intermediates:
        d.update(q_raw=q_raw, k_raw=k_raw, q_after_norm=a.q_norm(q_raw), k_after_norm=a.k_norm(k_raw))
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    kk, vv = repeat_kv(kt, a.num_key_value_groups), repeat_kv(vt, a.num_key_value_groups)
    w = (qt @ kk.transpose(2, 3)) * a.scaling + mask
    w = torch.softmax(w, dim=-1, dtype=torch.float32)
    ao = (w @ vv).transpose(1, 2).reshape(1, S, -1)
    d["attn_out_pre_oproj"] = ao
    o = a.o_proj(ao)
    d["o_proj"] = o
    pa = L.post_attention_layernorm(o)
    d["post_attention_layernorm"] = pa
    r1 = h + pa
    d["residual_after_attn"] = r1
    pf = L.pre_feedforward_layernorm(r1)
    d["pre_feedforward_layernorm"] = pf
    gate = L.mlp.gate_proj(pf)
    up = L.mlp.up_proj(pf)
    act = L.mlp.act_fn(gate) * up
    down = L.mlp.down_proj(act)
    d.update(gate=gate, up=up, act_gate_times_up=act, down_proj=down)
    pff = L.post_feedforward_layernorm(down)
    d["post_feedforward_layernorm"] = pff
    r2 = r1 + pff
    d["layer_out_before_scalar"] = r2
    out = r2 * L.layer_scalar
    d["layer_out"] = out
    return out, kt[0], vt[0], d


@torch.no_grad()
def layer_goldens(model, ids, outdir, intermediate_layers=(0, 5), name=None):
    """Write per-layer goldens for a short token sequence. Returns a metadata dict."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ids = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1)
    S = ids.shape[1]
    cfg = model.config
    m = model.model
    t0 = time.time()
    h = m.embed_tokens(ids)
    pos = torch.arange(S)[None]
    pe = {lt: m.rotary_emb(h, pos, lt) for lt in set(cfg.layer_types)}
    masks = {"full_attention": _mask(S, None), "sliding_attention": _mask(S, cfg.sliding_window)}

    # HF reference path (hooks) for cross-check
    hf_out = {}
    hooks = [
        L.register_forward_hook(
            lambda mod, a, kw, out, i=i: hf_out.__setitem__(i, out.detach().clone()), with_kwargs=True
        )
        for i, L in enumerate(m.layers)
    ]
    hf_last = m(input_ids=ids, use_cache=False).last_hidden_state
    for hk in hooks:
        hk.remove()

    meta = {"seq_len": S, "layers": {}, "sliding_window": cfg.sliding_window, "embed_scale": model.ref_embed_scale}
    torch.save(h[0].clone(), outdir / "embeddings.pt")
    for i in range(len(m.layers)):
        lt = cfg.layer_types[i]
        cos, sin = pe[lt]
        inter = i in intermediate_layers
        out, k, v, d = explicit_layer(model, i, h, cos, sin, masks[lt], intermediates=inter)
        diff = (out - hf_out[i]).abs().max().item()
        rel = ((out - hf_out[i]).norm() / hf_out[i].norm()).item()
        rec = {
            "layer_type": lt,
            "head_dim": m.layers[i].self_attn.head_dim,
            "max_abs_diff_vs_hf": diff,
            "rel_l2_diff_vs_hf": rel,
        }
        meta["layers"][i] = rec
        payload = {
            "input": h[0].clone(),
            "output": out[0].clone(),
            "k": k.clone(),  # [kv_heads, S, head_dim] after k_norm + rope
            "v": v.clone(),  # [kv_heads, S, head_dim] after v_norm
            "layer_type": lt,
            "layer_scalar": m.layers[i].layer_scalar.item(),
        }
        if inter:
            payload["intermediates"] = {
                n: (t[0].clone() if t.dim() >= 3 and t.shape[0] == 1 else t.clone()) for n, t in d.items()
            }
        torch.save(payload, outdir / f"layer_{i:02d}.pt")
        h = out
    last_diff = (m.norm(h) - hf_last).abs().max().item()
    meta["final_norm_max_abs_diff_vs_hf"] = last_diff
    normed = m.norm(h)[0]
    torch.save(normed.clone(), outdir / "final_norm.pt")
    cap = cfg.final_logit_softcapping
    logits = torch.empty(S, VOCAB, dtype=torch.float16)  # filled in blocks to bound memory
    top1 = torch.empty(S, dtype=torch.long)
    W = model.lm_head.weight
    for s in range(0, S, 64):
        z = normed[s : s + 64] @ W.T
        z = torch.tanh(z / cap) * cap
        lp = logsoftmax64(z)
        logits[s : s + 64] = lp.half()
        top1[s : s + 64] = z.argmax(-1)
    z_last = normed[-8:] @ W.T
    z_last = torch.tanh(z_last / cap) * cap
    torch.save({"logprobs_fp16": logits, "top1": top1}, outdir / "logits.pt")
    torch.save(z_last.clone(), outdir / "logits_last8_raw_softcapped_fp32.pt")
    torch.save(torch.as_tensor(ids[0]).clone(), outdir / "ids.pt")
    meta["wall_s"] = time.time() - t0
    meta["max_layer_abs_diff_vs_hf"] = max(r["max_abs_diff_vs_hf"] for r in meta["layers"].values())
    json.dump(meta, open(outdir / "meta.json", "w"), indent=1)
    return meta


def regen_logits(textdirs, threads=3):
    """Recompute logits.pt / logits_last8 of existing golden dirs from final_norm.pt (needs only the tied embedding matrix)."""
    from safetensors import safe_open

    torch.set_num_threads(threads)
    path = os.path.join(snapshot_dir(), "model.safetensors")
    with safe_open(path, "pt") as f:
        W = f.get_tensor("model.language_model.embed_tokens.weight").float()
    cap = 30.0
    for d in textdirs:
        d = Path(d)
        normed = torch.load(d / "final_norm.pt")
        S = normed.shape[0]
        lp16 = torch.empty(S, VOCAB, dtype=torch.float16)
        top1 = torch.empty(S, dtype=torch.long)
        for s in range(0, S, 64):
            z = torch.tanh((normed[s : s + 64] @ W.T) / cap) * cap
            lp16[s : s + 64] = logsoftmax64(z).half()
            top1[s : s + 64] = z.argmax(-1)
        torch.save({"logprobs_fp16": lp16, "top1": top1}, d / "logits.pt")
        torch.save((torch.tanh((normed[-8:] @ W.T) / cap) * cap).clone(), d / "logits_last8_raw_softcapped_fp32.pt")
        print("regenerated", d, flush=True)


# ----------------------------------------------------------------------------------------------
# teacher-forced scoring, chunked with KV cache
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def score_sequence(model, ids, positions, chunk=1024, out_path=None, log=print, extra=None):
    """ids: 1-D token ids.  positions: sorted int list; for each p the fp32 log-softmax of the model output at p
    (the distribution of token p+1).  Returns dict and saves it to out_path (torch.save).

    Saved fields:
      positions  int64 [n]; logprobs fp16 [n, 262144]; top1 int32 [n]; target int32 [n] (ids[p+1], -1 at the end)
      target_lp fp32 [n] (fp32 log prob of the target); entropy fp32 [n]; quant_kl fp32 [n]
      (KL(fp32 || fp16-rounded fp32) per position: the noise floor of the stored format)
    """
    from transformers import DynamicCache

    ids = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
    N = ids.numel()
    positions = sorted(int(p) for p in positions)
    assert positions[0] >= 0 and positions[-1] < N
    pos_set = {p: n for n, p in enumerate(positions)}
    n = len(positions)
    LP = torch.empty(n, VOCAB, dtype=torch.float16)
    top1 = torch.empty(n, dtype=torch.int32)
    target = torch.full((n,), -1, dtype=torch.int32)
    target_lp = torch.empty(n)
    entropy = torch.empty(n)
    quant_kl = torch.empty(n)
    cap = model.config.final_logit_softcapping
    W = model.lm_head.weight
    if W.dtype != torch.float32:  # a bf16 model: logits from the upcast head (bf16 logits would round at 0.125)
        W = W.float()
    cache = DynamicCache(config=model.config)
    t0 = time.time()
    last_pos_needed = positions[-1]
    done = 0
    for s in range(0, last_pos_needed + 1, chunk):
        e = min(s + chunk, last_pos_needed + 1)
        out = model.model(input_ids=ids[None, s:e], past_key_values=cache, use_cache=True)
        hs = out.last_hidden_state[0]
        sel = [p for p in range(s, e) if p in pos_set]
        if sel:
            hsel = hs[torch.tensor(sel) - s].float()
            for b in range(0, len(sel), 32):
                z = hsel[b : b + 32] @ W.T
                z = torch.tanh(z / cap) * cap
                lp = logsoftmax64(z)
                lph = lp.half()
                lq = logsoftmax64(lph.float())  # what a reader of the stored fp16 file sees after renormalising
                p_ = lp.double().exp()
                for r, p in enumerate(sel[b : b + 32]):
                    j = pos_set[p]
                    LP[j] = lph[r]
                    top1[j] = int(z[r].argmax())
                    if p + 1 < N:
                        target[j] = int(ids[p + 1])
                        target_lp[j] = lp[r, ids[p + 1]]
                    else:
                        target_lp[j] = float("nan")
                    entropy[j] = -(p_[r] * lp[r].double()).sum()
                    quant_kl[j] = (p_[r] * (lp[r].double() - lq[r].double())).sum()
            done += len(sel)
        el = time.time() - t0
        log(
            f"[score] tokens {e}/{last_pos_needed + 1} scored {done}/{n} elapsed {el:.0f}s "
            f"({el / e * 1000:.1f}s/1K) MemAvail {mem_available_gb():.0f}GB"
        )
    res = dict(
        positions=torch.tensor(positions),
        logprobs=LP,
        top1=top1,
        target=target,
        target_lp=target_lp,
        entropy=entropy,
        quant_kl=quant_kl,
        n_tokens=N,
        wall_s=time.time() - t0,
        chunk=chunk,
        embed_scale=model.ref_embed_scale,
    )
    if extra:
        res.update(extra)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, out_path)
    return res


@torch.no_grad()
def timing(model, tokens=1024, chunk=1024):
    """Seconds for a `tokens`-long prefill (no logits), per 1K tokens, for a cold cache and a warm 1024 context."""
    from transformers import DynamicCache

    ids = torch.randint(1000, 200000, (1, tokens))
    out = {}
    for ctx in (0, 4096):
        cache = DynamicCache(config=model.config)
        if ctx:
            model.model(input_ids=torch.randint(1000, 200000, (1, ctx)), past_key_values=cache, use_cache=True)
        t = time.time()
        for s in range(0, tokens, chunk):
            model.model(input_ids=ids[:, s : s + chunk], past_key_values=cache, use_cache=True)
        dt = time.time() - t
        out[f"s_per_1k_tokens_at_ctx{ctx}"] = dt / tokens * 1000
    return out


# ----------------------------------------------------------------------------------------------
# texts
# ----------------------------------------------------------------------------------------------
def _runs(seq):
    """[(value, start, end)] runs of equal consecutive values."""
    out = []
    for i, v in enumerate(seq):
        if out and out[-1][0] == v:
            out[-1][2] = i + 1
        else:
            out.append([v, i, i + 1])
    return out


def compact_text(d):
    """JSON-friendly compact form (token_labels -> label_runs, scoreable_positions -> scoreable_ranges)."""
    d = dict(d)
    d["label_runs"] = _runs(d.pop("token_labels"))
    d["scoreable_ranges"] = [[a, b] for _, a, b in _runs([False] * 0)] or []
    sp = d.pop("scoreable_positions")
    rr = []
    for p in sp:
        if rr and rr[-1][1] == p:
            rr[-1][1] = p + 1
        else:
            rr.append([p, p + 1])
    d["scoreable_ranges"] = rr
    return d


def expand_text(d):
    d = dict(d)
    if "label_runs" in d:
        lab = [None] * d["n_tokens"]
        for v, a, b in d.pop("label_runs"):
            lab[a:b] = [v] * (b - a)
        d["token_labels"] = lab
    if "scoreable_ranges" in d:
        d["scoreable_positions"] = [p for a, b in d.pop("scoreable_ranges") for p in range(a, b)]
    return d


def load_text(name):
    return expand_text(json.load(open(TEXTS / f"{name}.json")))


def positions_from_spec(spec, n_tokens, scoreable_pos=None):
    """spec like 'grid:0:512:4,range:32768:33280,all' -> sorted positions (< n_tokens-1), optionally ∩ scoreable_pos."""
    ps = set()
    for part in spec.split(","):
        f = part.split(":")
        if f[0] == "grid":
            ps.update(range(int(f[1]), int(f[2]), int(f[3])))
        elif f[0] == "range":
            ps.update(range(int(f[1]), int(f[2])))
        elif f[0] == "all":
            ps.update(range(0, n_tokens - 1))
        else:
            raise ValueError(part)
    ps = {p for p in ps if 0 <= p < n_tokens - 1}
    if scoreable_pos is not None:
        ps &= set(scoreable_pos)
    return sorted(ps)


def _cli():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    if len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "regen-logits":
        regen_logits(__import__("sys").argv[2:])
        return
    p = sub.add_parser("verify")
    p = sub.add_parser("goldens")
    p.add_argument("--text", nargs="+", required=True)
    p.add_argument("--out", default=str(GOLDENS / "short"))
    p = sub.add_parser("score")
    p.add_argument("--text", required=True)
    p.add_argument("--positions", default="all")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--out", required=True)
    p.add_argument("--limit-tokens", type=int, default=0, help="use only the first N tokens of the text")
    p.add_argument("--no-scoreable-filter", action="store_true")
    p = sub.add_parser("regen-logits")
    p.add_argument("dirs", nargs="+")
    p = sub.add_parser("time")
    p.add_argument("--tokens", type=int, default=2048)
    for q in sub.choices.values():
        q.add_argument("--threads", type=int, default=10)
        q.add_argument("--embed-scale-bf16", action="store_true")
    a = ap.parse_args()

    model = load_model(threads=a.threads, embed_scale_bf16=a.embed_scale_bf16)
    print(f"[load] done, MemAvailable {mem_available_gb():.0f} GB", flush=True)
    if a.cmd == "verify":
        print(verify_weights(model))
    elif a.cmd == "goldens":
        for nm in a.text:
            t = load_text(nm)
            meta = layer_goldens(model, t["ids"], Path(a.out) / nm, name=nm)
            print(
                nm,
                "seq",
                meta["seq_len"],
                "max layer diff vs HF",
                meta["max_layer_abs_diff_vs_hf"],
                f"{meta['wall_s']:.0f}s",
                flush=True,
            )
    elif a.cmd == "score":
        t = load_text(a.text)
        ids = t["ids"][: a.limit_tokens] if a.limit_tokens else t["ids"]
        sc = None if a.no_scoreable_filter else [p for p in t["scoreable_positions"] if p < len(ids) - 1]
        pos = positions_from_spec(a.positions, len(ids), sc)
        print(f"[score] {len(ids)} tokens, {len(pos)} positions", flush=True)
        res = score_sequence(
            model,
            ids,
            pos,
            chunk=a.chunk,
            out_path=a.out,
            log=lambda s: print(s, flush=True),
            extra={"text": a.text, "scoreable_positions": torch.tensor(t["scoreable_positions"])},
        )
        print("done", res["wall_s"])
    elif a.cmd == "time":
        print(json.dumps(timing(model, a.tokens)))


if __name__ == "__main__":
    _cli()
