"""Task 1623 Step C: which op inside the attention half adds the device's extra error?

Replays each op of the video/audio/text self-attention half of a block with the authors' code, in float32 and
in bf16, on the device's own input of that op (blx04 broker job 437's dump, base arm, forward 0, seed 42), and
splits the half's error at its output:
  op a  norm1 + AdaLN scale/shift      x -> n1
  op b  to_q, to_k, to_v               n1 -> q, k, v
  op c  RMSNorm + rotary positions     q, k -> qn, kn
  op d  scaled dot-product attention   qn, kn, v -> att
  op e  to_out + gated residual        att, x -> out
T_k = the float32 rest of the half run from the device's output of op k (T_0: all float32 from the device's x,
T_e: the device's own output). Device error of op k = T_k - T_(k-1); bf16 error of op k = U_k - T_(k-1), with
U_k the float32 rest run from the authors' bf16 op k on the same input. Query rows: every --stride-th packed
device row (keys and values: all rows). Per cent of the float32 output's norm on those rows, per row group.
Helper functions are task 1609's (replay1609.py, commit dce5e5a0fe88).
"""
import argparse
import copy
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.environ.get("T1623_SITE"), os.environ.get("T1623_SRC")):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--sdpa-chunk-gb", type=float, default=8.0)
ap.add_argument("--blocks", default="0", help="device blocks, e.g. 0,24")
ap.add_argument("--stride", type=int, default=8)
a = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(max(1, min(a.threads, 24)))
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

SDPA_LIMIT = int(a.sdpa_chunk_gb * (1 << 30))
_sdpa = torch.nn.functional.scaled_dot_product_attention
sdpa_seen = {}


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    n_q, n_k = query.shape[-2], key.shape[-2]
    heads = query.shape[-3] if query.dim() >= 3 else 1
    batch = 1
    for size in query.shape[:-3]:
        batch *= size
    whole = batch * heads * n_q * n_k * query.element_size()
    if not SDPA_LIMIT or attn_mask is not None or is_causal or dropout_p or whole <= SDPA_LIMIT:
        return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa)
    rows = max(1, SDPA_LIMIT // (batch * heads * n_k * query.element_size()))
    shape = (tuple(query.shape), tuple(key.shape), rows)
    if shape not in sdpa_seen:
        sdpa_seen[shape] = True
        print(f"chunked attention: query {shape[0]}, key {shape[1]}, whole score matrix {whole / 2**30:.0f} GB, "
              f"{rows} query rows a chunk ({-(-n_q // rows)} chunks)", flush=True)
    result = torch.empty(tuple(query.shape[:-1]) + (value.shape[-1],), dtype=query.dtype, device=query.device)
    for start in range(0, n_q, rows):
        result[..., start:start + rows, :] = _sdpa(query[..., start:start + rows, :], key, value, scale=scale,
                                                   enable_gqa=enable_gqa)
    return result


torch.nn.functional.scaled_dot_product_attention = chunked_sdpa  # before diffusers is imported

import cmp1577 as C  # noqa: E402
import diffusers.models.transformers.transformer_minimax_h3 as h3  # noqa: E402
from hyperflow_h3_flash import transformer as FT  # noqa: E402

R = a.root
DEV, CPU, OUT = f"{R}/dev", f"{R}/cpu", f"{R}/out"
BF16, F32 = torch.bfloat16, torch.float32
os.makedirs(OUT, exist_ok=True)


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_model(dt):
    m = FT.HyperFlowH3FlashTransformer3DModel.from_pretrained(a.weights, torch_dtype=dt, local_files_only=True)
    FT.set_lowrank_rank_multiple(m, 8)
    FT.set_ff_chunk(m, FT.FF_CHUNK_TOKENS)
    FT.set_block_chunk(m, 0)
    return m.eval()


def kept_of(m):
    return [i for i, b in enumerate(m.transformer_blocks) if hasattr(b, "attn")]


def inputs(dt):
    """Layout, x, xa, timestep, endpoint r, the reference forward (v, va), notes. bf16: task 1517's own inputs."""
    lay = C.load(f"{CPU}/layout.pt")
    f32 = C.load(f"{CPU}/forward00-f32.pt")
    if dt == F32:
        return lay, f32["x"], f32["xa"], lay["timestep"], lay["endpoint_timestep"], f32, {}
    b = C.load(f"{CPU}/forward00-bf16-t1517.pt")
    note = {}
    if b["x"].shape != f32["x"].shape or b["xa"].shape != f32["xa"].shape:
        note["input"] = "task 1517's bf16 forward has another shape: the float32 run's input cast to bf16 is used"
        return lay, f32["x"], f32["xa"], lay["timestep"], lay["endpoint_timestep"], None, note
    rel = lambda p, q: float((p.double() - q.double()).norm() / q.double().norm())  # noqa: E731
    note["x_bf16_vs_f32"] = rel(b["x"], f32["x"])
    note["xa_bf16_vs_f32"] = rel(b["xa"], f32["xa"])
    # timestep is stored as the pipeline passed it (its dtype kept); r was stored as float32: it takes the
    # timestep's dtype when that keeps its value, as the pipeline builds both the same way
    ts, r = lay["timestep"], lay["endpoint_timestep"]
    t = b.get("timestep")
    if t is not None and t.numel() == ts.numel():
        ts = t.reshape(ts.shape)
    note["ts_dtype"], note["ts_values"] = str(ts.dtype), [float(v) for v in ts.flatten().tolist()[:6]]
    t = b.get("r")
    if t is not None and t.numel() == r.numel():
        same = bool(torch.equal(t.to(ts.dtype).float(), t.float()))
        r = (t.to(ts.dtype) if same else t.float()).reshape(r.shape)
    note["r_dtype"], note["r_values"] = str(r.dtype), [float(v) for v in r.flatten().tolist()[:6]]
    return lay, b["x"], b["xa"], ts, r, b, note


def entry(m, x, xa, lay, ts, r):
    """The authors' forward up to the first block (transformer.py forward), line by line."""
    pos = lay["position_ids"]
    n = pos.shape[0]
    rot = m.rope(pos)
    video = m.proj_in(x.to(FT.get_parameter_dtype(m.proj_in)))
    audio = m.audio_proj_in(xa.to(FT.get_parameter_dtype(m.audio_proj_in)))
    text = m.context_embedder(lay["encoder_hidden_states"].to(FT.get_parameter_dtype(m.context_embedder)))
    text = m.token_refiner(text)
    h = text.new_zeros((text.shape[0], n, text.shape[-1]))
    h = h.index_copy(1, lay["text_indices"], text)
    h = h.index_copy(1, lay["video_indices"], video.to(text.dtype))
    h = h.index_copy(1, lay["audio_indices"], audio.to(text.dtype))
    temb = m.time_embedding(ts, r)
    adaln = lay["timestep_indices"] * FT.MINIMAX_H3_MODALITY_NUM + lay["token_tags"]
    return h, temb, adaln, rot




def row_map():
    lay = C.load(f"{CPU}/layout.pt")
    ent = C.load(f"{DEV}/entry.pt")
    meta = json.load(open(f"{DEV}/meta.json")) if os.path.exists(f"{DEV}/meta.json") else {}
    notes = []
    rm = C.build_rowmap(ent, lay, meta, notes)
    if rm is None:
        raise SystemExit(f"row map: {notes}")
    return lay, rm, notes



def pdtype(mod):
    return next(mod.parameters()).dtype


def op_a(blk, temb, adaln, x):
    dt = pdtype(blk)
    shift, scale, _, _, _, _ = blk.adaln_proj(temb)
    n = blk.norm1(x.to(dt).unsqueeze(0))
    return (n * (1.0 + scale.index_select(0, adaln)) + shift.index_select(0, adaln))[0]


def op_b(blk, n1, rows):
    at = blk.attn
    h = n1.to(pdtype(blk)).unsqueeze(0)
    q = at.to_q(h[:, rows]).unflatten(-1, (at.heads, -1))[0]
    k = at.to_k(h).unflatten(-1, (at.heads, -1))[0]
    v = at.to_v(h).unflatten(-1, (at.heads, -1))[0]
    return q, k, v


def op_c(blk, x, rot, rows, which):
    at = blk.attn
    norm = at.norm_q if which == "q" else at.norm_k
    cos, sin = rot
    if rows is not None:
        cos, sin = cos[rows], sin[rows]
    return h3._apply_rotary_emb(norm(x.to(pdtype(blk)).unsqueeze(0)), cos, sin)[0]


def op_d(q, k, v):
    hm = lambda t: t.permute(1, 0, 2).contiguous().unsqueeze(0)  # noqa: E731  [n, H, D] -> [1, H, n, D]
    o = chunked_sdpa(hm(q), hm(k), hm(v))
    return o[0].permute(1, 0, 2).flatten(1, 2)


def op_e(blk, temb, adaln_s, att_s, x_s):
    dt = pdtype(blk)
    _, _, gate, _, _, _ = blk.adaln_proj(temb)
    at = blk.attn
    upd = at.to_out[1](at.to_out[0](att_s.to(dt).unsqueeze(0)))
    return (x_s.to(dt).unsqueeze(0) + gate.index_select(0, adaln_s) * upd)[0]


def sq(x, y=None):
    """Per-row float64 squared norm of x - y."""
    out = torch.empty(x.shape[0], dtype=torch.float64)
    for lo in range(0, x.shape[0], 2048):
        d = x[lo:lo + 2048].double() if y is None else x[lo:lo + 2048].double() - y[lo:lo + 2048].double()
        out[lo:lo + 2048] = d.flatten(1).pow(2).sum(1)
    return out


def rel(x, y):
    return 100.0 * math.sqrt(float(sq(x, y).sum()) / max(float(sq(y).sum()), 1e-300))


def run_block(i, m16, kept, lay, rm, env):
    t0 = time.time()
    b = f"block{i:02d}"
    temb32, temb16, rot32, rot16, adaln = env
    dc = rm.dev_of_cpu.long()
    S = (dc % a.stride == 0).nonzero().flatten()
    sub = dc[S] // a.stride
    adaln_s = adaln[S]
    blk16 = m16.transformer_blocks[kept[i]]
    blk32 = copy.deepcopy(blk16).float()
    H = blk32.attn.heads
    ld = lambda t: C.load(f"{DEV}/{b}-{t}.pt")  # noqa: E731
    X = ld("x").reshape(-1, ld("x").shape[-1])[dc].float()
    C_in = X.shape[-1]
    n1d = ld("n1").reshape(-1, C_in)[dc].float()
    kd = ld("k")
    HD = kd.shape[-1]
    D = HD // H
    kd = kd.reshape(-1, HD)[dc].float().unflatten(-1, (H, D))
    vd = ld("v").reshape(-1, HD)[dc].float().unflatten(-1, (H, D))
    knd = ld("kn").reshape(H, -1, D)[:, dc].permute(1, 0, 2).float()
    qd = ld(f"q-s{a.stride}").reshape(-1, HD)[sub].float().unflatten(-1, (H, D))
    qnd = ld(f"qn-s{a.stride}").reshape(H, -1, D)[:, sub].permute(1, 0, 2).float()
    attd = ld(f"att-s{a.stride}").reshape(-1, HD)[sub].float()
    aresd = ld(f"ares-s{a.stride}").reshape(-1, C_in)[sub].float()
    gated = ld(f"gate-s{a.stride}").reshape(-1, C_in)[sub].float()
    XS = X[S]
    say(f"{b}: authors' block {kept[i]}, {dc.numel()} rows, {S.numel()} query rows, {H} heads x {D}; loaded {time.time() - t0:.0f} s")
    loc, tm = {}, {}

    def chain32(n1=None, qkv=None, qkn=None, att=None):
        t = time.time()
        r = {}
        if n1 is not None:
            qkv = op_b(blk32, n1.float(), S)
            r["q"], r["k"], r["v"] = qkv
        if qkv is not None:
            q, k, v = qkv
            qkn = (op_c(blk32, q.float(), rot32, S, "q"), op_c(blk32, k.float(), rot32, None, "k"), v)
            r["qn"], r["kn"] = qkn[0], qkn[1]
        if qkn is not None:
            att = op_d(qkn[0].float(), qkn[1].float(), qkn[2].float())
            r["att"] = att
        r["out"] = op_e(blk32, temb32, adaln_s, att.float(), XS)
        r["s"] = time.time() - t
        return r

    # float32 references on the device's input of each op, and the telescoped outputs T_0 .. T_e
    n1_32 = op_a(blk32, temb32, adaln, X)
    loc["a n1 device"] = rel(n1d, n1_32)
    r0 = chain32(n1=n1_32)
    say(f"{b}: T_0 done ({r0['s']:.0f} s a float32 chain)")
    ra = chain32(n1=n1d)
    # channel layout of the device's q, k (rotary pairs made adjacent): pick the mapping that fits
    rotd = rot32[0].shape[-1]
    half = rotd // 2
    perm = torch.cat([torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten(), torch.arange(rotd, D)])
    inv = torch.argsort(perm)
    cands = {"inverse of the device permutation": inv, "none": torch.arange(D), "device permutation": perm}
    fit = {name: rel(qd[..., idx], ra["q"]) for name, idx in cands.items()}
    lay_name = min(fit, key=fit.get)
    mp = cands[lay_name]
    say(f"{b}: q layout fit {fit} -> {lay_name}")
    loc["b q device"], loc["b k device"], loc["b v device"] = fit[lay_name], rel(kd[..., mp], ra["k"]), rel(vd, ra["v"])
    rb = chain32(qkv=(qd[..., mp], kd[..., mp], vd))
    loc["c qn device"], loc["c kn device"] = rel(qnd[..., mp], rb["qn"]), rel(knd[..., mp], rb["kn"])
    rc = chain32(qkn=(qnd, knd, vd))
    loc["d att device"] = rel(attd, rc["att"])
    rd = chain32(att=attd)
    loc["e out device"] = rel(aresd, rd["out"])
    _, _, gate32, _, _, _ = blk32.adaln_proj(temb32)
    loc["e gate device"] = rel(gated, gate32.index_select(0, adaln_s).expand_as(gated))
    T = [r0["out"], ra["out"], rb["out"], rc["out"], rd["out"], aresd]
    say(f"{b}: device chain done, local errors % {json.dumps({k: round(v, 4) for k, v in loc.items()})}")

    # the authors' bf16 op on the same input, float32 after it
    t = time.time()
    n1_16 = op_a(blk16, temb16, adaln, X.to(BF16))
    loc["a n1 bf16"] = rel(n1_16.float(), n1_32)
    ua = chain32(n1=n1_16.float())
    q16, k16, v16 = op_b(blk16, n1d.to(BF16), S)
    loc["b q bf16"], loc["b k bf16"], loc["b v bf16"] = rel(q16.float(), ra["q"]), rel(k16.float(), ra["k"]), rel(v16.float(), ra["v"])
    ub = chain32(qkv=(q16.float(), k16.float(), v16.float()))
    qn16 = op_c(blk16, qd[..., mp].to(BF16), rot16, S, "q")
    kn16 = op_c(blk16, kd[..., mp].to(BF16), rot16, None, "k")
    loc["c qn bf16"], loc["c kn bf16"] = rel(qn16.float(), rb["qn"]), rel(kn16.float(), rb["kn"])
    uc = chain32(qkn=(qn16.float(), kn16.float(), vd))
    say(f"{b}: bf16 ops a, b, c done ({time.time() - t:.0f} s)")
    t = time.time()
    att16 = op_d(qnd.to(BF16), knd.to(BF16), vd.to(BF16))
    tm["bf16_sdpa_s"] = time.time() - t
    loc["d att bf16"] = rel(att16.float(), rc["att"])
    ud = chain32(att=att16.float())
    ue = op_e(blk16, temb16, adaln_s, attd.to(BF16), XS.to(BF16)).float()
    say(f"{b}: bf16 op d done ({tm['bf16_sdpa_s']:.0f} s)")
    U = [ua["out"], ub["out"], uc["out"], ud["out"], ue]
    # the whole half in bf16 on the device's x
    qw, kw, vw = op_b(blk16, n1_16, S)
    attw = op_d(op_c(blk16, qw, rot16, S, "q"), op_c(blk16, kw, rot16, None, "k"), vw)
    Yb = op_e(blk16, temb16, adaln_s, attw, XS.to(BF16)).float()
    say(f"{b}: whole bf16 half done")

    names = ["a norm1 + scale/shift", "b to_q/to_k/to_v", "c RMSNorm + rotary", "d attention (SDPA)", "e to_out + gated residual"]
    res = {"block": i, "authors_block": kept[i], "rows": int(dc.numel()), "query_rows": int(S.numel()), "stride": a.stride,
           "layout": lay_name, "layout_fit": fit, "local_pct": loc, "float32_chain_s": r0["s"], "groups": {},
           "seconds": time.time() - t0, "rot_dtypes": [str(rot32[0].dtype), str(rot16[0].dtype)]}
    for g in ("video", "audio", "text", "all"):
        if g not in rm.masks:
            continue
        gm = rm.masks[g][S]
        if not int(gm.sum()):
            continue
        den = float(sq(T[0])[gm].sum())
        e = lambda x, y: float(sq(x, y)[gm].sum()) / den  # noqa: E731  squared, relative
        ops, dsum, bsum = [], 0.0, 0.0
        for k, name in enumerate(names):
            d2, b2 = e(T[k + 1], T[k]), e(U[k], T[k])
            dsum, bsum = dsum + d2, bsum + b2
            ops.append({"op": name, "dev2": d2, "bf2": b2})
        for o in ops:
            o["dev_pct"], o["bf16_pct"] = 100 * math.sqrt(o["dev2"]), 100 * math.sqrt(o["bf2"])
            o["ratio"] = o["dev_pct"] / o["bf16_pct"] if o["bf16_pct"] else None
            o["share_of_dev_sq"] = o["dev2"] / dsum if dsum else None
            o["share_of_extra_sq"] = (o["dev2"] - o["bf2"]) / (dsum - bsum) if dsum != bsum else None
        res["groups"][g] = {"rows": int(gm.sum()), "ops": ops,
                            "half_dev_pct": 100 * math.sqrt(e(T[5], T[0])), "half_bf16_pct": 100 * math.sqrt(e(Yb, T[0])),
                            "sum_ops_dev_pct": 100 * math.sqrt(dsum), "sum_ops_bf16_pct": 100 * math.sqrt(bsum)}
    json.dump(res, open(f"{OUT}/ops-b{i:02d}.json", "w"), indent=1)
    lines = [f"## Device block {i} (authors' block {kept[i]}), {S.numel()} query rows of {dc.numel()}, forward 0, seed 42", ""]
    for g, gr in res["groups"].items():
        lines += [f"### {g} rows ({gr['rows']}): the half on the device {gr['half_dev_pct']:.3f} %, in the authors' bf16 "
                  f"{gr['half_bf16_pct']:.3f} % (ops summed in squares: {gr['sum_ops_dev_pct']:.3f} % and {gr['sum_ops_bf16_pct']:.3f} %)", "",
                  "| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |",
                  "|---|---|---|---|---|---|"]
        for o in gr["ops"]:
            ratio = f"{o['ratio']:.2f}" if o["ratio"] else "-"
            lines.append(f"| {o['op']} | {o['dev_pct']:.3f} | {o['bf16_pct']:.3f} | {ratio} | "
                         f"{100 * (o['share_of_dev_sq'] or 0):.1f} % | {100 * (o['share_of_extra_sq'] or 0):.1f} % |")
        lines.append("")
    lines += ["Error at each op's own output, % of the float32 op output on the same input: "
              + ", ".join(f"{k} {v:.3f}" for k, v in loc.items()), "", f"q, k channel layout mapping used: {lay_name} (fit % {fit})", ""]
    open(f"{OUT}/ops-b{i:02d}.md", "w").write("\n".join(lines))
    say(f"{b}: done in {time.time() - t0:.0f} s")
    print("\n".join(lines), flush=True)


def main():
    lay, rm, notes = row_map()
    kept = json.load(open(f"{CPU}/blocks.json"))["kept"]
    m16 = load_model(BF16)
    pos = lay["position_ids"]
    adaln = lay["timestep_indices"] * FT.MINIMAX_H3_MODALITY_NUM + lay["token_tags"]
    _, _, _, ts32, r32, _, _ = inputs(F32)
    _, _, _, ts16, r16, _, note = inputs(BF16)
    temb32 = copy.deepcopy(m16.time_embedding).float()(ts32, r32)
    temb16 = m16.time_embedding(ts16, r16)
    rot32 = tuple(t.float() for t in copy.deepcopy(m16.rope).float()(pos))
    rot16 = m16.rope(pos)
    say(f"model loaded; temb {temb32.dtype}/{temb16.dtype}, rot {rot32[0].dtype}/{rot16[0].dtype} {tuple(rot32[0].shape)}, "
        f"adaln {tuple(adaln.shape)}, bf16 input notes {note}, row map notes {notes}")
    for i in [int(v) for v in a.blocks.split(",") if v != ""]:
        if not os.path.exists(f"{DEV}/block{i:02d}-kn.pt"):
            say(f"block {i}: tensors not here, left out")
            continue
        run_block(i, m16, kept, lay, rm, (temb32, temb16, rot32, rot16, adaln))
    say("ops1623 done")


main()
