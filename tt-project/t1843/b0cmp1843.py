#!/usr/bin/env python3
"""t1843, order 5751: the block 0 step table. Ours (device job with the authors' bf16 block inputs fed) against the
authors' fp32, beside the authors' bf16 against their fp32, step by step in execution order; then each op's own error
(the authors' fp32 op on that side's own input of the step, against that side's output). CPU only.

  venv/bin/python -I b0cmp1843.py --fp32 b0steps-fp32 --bf16 b0steps-bf16 --dev dev-b0steps/blocks-f1 --weights W --out cmp/b0steps
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--fp32", required=True)
ap.add_argument("--bf16", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--sdpa-chunk-gb", type=float, default=8.0)
ap.add_argument("--own", type=int, default=1)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
FP, BF, DEV = Path(a.fp32), Path(a.bf16), Path(a.dev)
MODS = (("video", 456, 32712), ("text", 0, 100), ("audio", 100, 456))
SEQ, H, D, ROT = 32712, 56, 128, 96
RULE_RATIO, RULE_POINTS = 1.5, 0.2
half = ROT // 2
PERM = torch.cat([torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten(), torch.arange(ROT, D)])
INV = torch.argsort(PERM)


def log(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001 (a file of ours that the weights-only reader turns down)
        return torch.load(path, map_location="cpu", weights_only=False)


def rows(t):
    t = t.detach()
    t = t.reshape(-1, t.shape[-1])
    assert t.shape[0] == SEQ, tuple(t.shape)
    return t.float()


def to_ours(t):  # the authors' channel order of q and k -> ours, inside each head
    return t.reshape(SEQ, H, D)[:, :, PERM].reshape(SEQ, H * D)


def to_auth(t):
    return t.reshape(SEQ, H, D)[:, :, INV].reshape(SEQ, H * D)


def stats(x, y):
    """x against y (the reference), per modality: rel err %, PCC, least-squares gain."""
    assert x.shape == y.shape, (tuple(x.shape), tuple(y.shape))
    out = {}
    for name, lo, hi in MODS:
        n = sa = sb = saa = sbb = sab = sdd = 0.0
        for s in range(lo, hi, 2048):
            u, v = x[s:min(hi, s + 2048)].double(), y[s:min(hi, s + 2048)].double()
            d = u - v
            n += u.numel()
            sa += float(u.sum()); sb += float(v.sum()); saa += float((u * u).sum()); sbb += float((v * v).sum())
            sab += float((u * v).sum()); sdd += float((d * d).sum())
        va, vb, cov = saa - sa * sa / n, sbb - sb * sb / n, sab - sa * sb / n
        out[name] = {"rel": 100 * math.sqrt(sdd / sbb) if sbb > 0 else float("nan"),
                     "pcc": cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan"),
                     "gain": sab / sbb if sbb > 0 else float("nan")}
    return out


# label, the authors' step, our point (None: no point of ours), q/k channel order, note on our point
STEPS = [
    ("block input (fed: the authors' bf16 input)", "in", "FED", False, ""),
    ("norm1 alone (RMSNorm)", "norm1", None, False, "ours: fused with the modulation, no point"),
    ("norm1 + modulation (scale, shift)", "norm1mod", "block00.s.norm1mod", False, ""),
    ("to_q", "q", "block00.s.q", True, ""),
    ("to_k", "k", "block00.s.k", True, ""),
    ("to_v", "v", "block00.s.v", False, ""),
    ("norm_q alone", "qn", None, False, "ours: fused with the rotary step, no point"),
    ("norm_k alone", "kn", None, False, "ours: fused with the rotary step, no point"),
    ("norm_q + rotary", "qr", "block00.s.qn", True, ""),
    ("norm_k + rotary", "kr", "block00.s.kn", True, ""),
    ("attention product + softmax (SDPA out)", "sdpa", "block00.s.sdpa", False, "one op on the device"),
    ("attention output projection (to_out)", "to_out", "block00.s.to_out", False, "ours: beside call, gate not fused"),
    ("first residual add (x + gate * attn)", "mid", "block00.mid", False, ""),
    ("norm2 alone (RMSNorm)", "norm2", None, False, "ours: fused with the modulation, no point"),
    ("norm2 + modulation (scale, shift)", "norm2mod", "block00.s.norm2mod", False, ""),
    ("ff first layer, before the activation", "ffproj", None, False, "ours: activation fused, no point"),
    ("ff first layer + activation (SwiGLU)", "ff1", "block00.s.ff1", False, ""),
    ("ff second layer", "ff2", "block00.s.ff2", False, "ours: beside call, gate not fused"),
    ("second residual add (block output)", "out", "block00", False, ""),
]

res = {"rule": f"video rows: ours vs fp32 over {RULE_RATIO} x (bf16 vs fp32) and more than {RULE_POINTS} points above it",
       "steps": [], "own": {}, "notes": []}
first = None
for label, name, mine, permuted, note in STEPS:
    f, b = rows(load(FP / f"{name}.pt")), rows(load(BF / f"{name}.pt"))
    row = {"step": label, "authors": name, "ours_point": mine, "note": note, "bf16_vs_fp32": stats(b, f)}
    if mine == "FED":
        row["ours_vs_fp32"], row["ours_vs_bf16"] = row["bf16_vs_fp32"], stats(b, b)
    elif mine:
        o = rows(load(DEV / f"{mine}.pt"))
        if permuted:
            plain, moved = stats(o, b)["video"]["pcc"], stats(o, to_ours(b))["video"]["pcc"]
            row["pcc_plain_order"], row["pcc_our_order"] = plain, moved
            if moved >= plain:
                f, b = to_ours(f), to_ours(b)
            else:
                res["notes"].append(f"{label}: our point matches the authors' channel order as it is, not the permuted one")
        row["ours_vs_fp32"], row["ours_vs_bf16"] = stats(o, f), stats(o, b)
        del o
    if "ours_vs_fp32" in row:
        ours, ctl = row["ours_vs_fp32"]["video"]["rel"], row["bf16_vs_fp32"]["video"]["rel"]
        row["meets_rule"] = {m: bool(row["ours_vs_fp32"][m]["rel"] > RULE_RATIO * row["bf16_vs_fp32"][m]["rel"]
                                     and row["ours_vs_fp32"][m]["rel"] - row["bf16_vs_fp32"][m]["rel"] > RULE_POINTS)
                             for m, _, _ in MODS}
        if first is None and row["meets_rule"]["video"]:
            first = label
        log(f"{label}: video ours {ours:.3f} bf16 {ctl:.3f} ours/bf16-run {row['ours_vs_bf16']['video']['rel']:.3f}")
    else:
        log(f"{label}: video bf16 {row['bf16_vs_fp32']['video']['rel']:.3f} (no point of ours)")
    res["steps"].append(row)
    del f, b
res["first_step_meeting_rule"] = first
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
Path(str(out) + ".json").write_text(json.dumps(res, indent=1))

if a.own:
    import diffusers.models.transformers.transformer_minimax_h3 as M
    from safetensors import safe_open

    cfg = json.loads((Path(a.weights) / "config.json").read_text())
    blk = M.MiniMaxH3TransformerBlock(cfg["hidden_size"], cfg["num_attention_heads"], cfg["attention_head_dim"],
                                      cfg["ffn_dim"], cfg["time_embed_dim"], cfg["norm_eps"], cfg["qk_norm_eps"])
    sd = {}
    with safe_open(str(Path(a.weights) / "diffusion_pytorch_model-00001-of-00006.safetensors"), "pt") as fh:
        for key in fh.keys():
            if key.startswith("transformer_blocks.0."):
                sd[key[len("transformer_blocks.0."):]] = fh.get_tensor(key)
    blk.load_state_dict(sd, strict=True)
    blk = blk.float().eval()
    attn, ff = blk.attn, blk.ff
    run_dir = Path(json.loads((BF / "facts.json").read_text())["run_dir"])
    inp = load(run_dir / "inputs.pt")
    idx = inp["timestep_indices"].long() * M.MINIMAX_H3_MODALITY_NUM + inp["token_tags"].long()
    tables = [load(run_dir / f"block00.adaln_proj.{i}.pt").float() for i in range(6)]
    cos, sin = load(run_dir / "rope.0.pt"), load(run_dir / "rope.1.pt")
    _sdpa = torch.nn.functional.scaled_dot_product_attention
    limit = int(a.sdpa_chunk_gb * (1 << 30))

    def sdpa(q, k, v, scale):
        q, k, v = (t.reshape(1, SEQ, H, D).permute(0, 2, 1, 3) for t in (q, k, v))
        step = max(1, limit // (H * SEQ * 4))
        result = torch.empty(1, H, SEQ, D)
        for s in range(0, SEQ, step):
            result[:, :, s:s + step] = _sdpa(q[:, :, s:s + step], k, v, scale=scale)
        return result.permute(0, 2, 1, 3).reshape(SEQ, H * D)

    def rotary(t):
        return M._apply_rotary_emb(t.reshape(1, SEQ, H, D), cos, sin).reshape(SEQ, H * D)

    def own(get, side, scale=None):
        r = {}

        def put(label, x, ref):
            r[label] = stats(x, ref)
            log(f"own {side} {label}: video {r[label]['video']['rel']:.3f} text {r[label]['text']['rel']:.3f} "
                f"audio {r[label]['audio']['rel']:.3f}")

        x, n1 = get("in"), get("norm1mod")
        put("norm1 + modulation", n1, blk.norm1(x) * (1.0 + tables[1][idx]) + tables[0][idx])
        q, k, v = get("q"), get("k"), get("v")
        put("to_q", q, attn.to_q(n1)); put("to_k", k, attn.to_k(n1)); put("to_v", v, attn.to_v(n1))
        del n1
        qr, kr = get("qr"), get("kr")
        put("norm_q + rotary", qr, rotary(attn.norm_q(q.reshape(1, SEQ, H, D))))
        put("norm_k + rotary", kr, rotary(attn.norm_k(k.reshape(1, SEQ, H, D))))
        del q, k
        so = get("sdpa")
        put("attention product + softmax (SDPA)", so, sdpa(qr, kr, v, scale))
        del qr, kr, v
        to = get("to_out")
        put("attention output projection (to_out)", to, attn.to_out[0](so))
        del so
        mid = get("mid")
        put("first residual add", mid, x + tables[2][idx] * to)
        del to, x
        n2 = get("norm2mod")
        put("norm2 + modulation", n2, blk.norm2(mid) * (1.0 + tables[4][idx]) + tables[3][idx])
        f1 = get("ff1")
        put("ff first layer + activation (SwiGLU)", f1, ff.net[0](n2))
        del n2
        f2 = get("ff2")
        put("ff second layer", f2, ff.net[2](f1))
        del f1
        put("second residual add", get("out"), mid + tables[5][idx] * f2)
        return r

    ours_of = {s[1]: (s[2], s[3]) for s in STEPS}

    def get_ours(name):
        mine, permuted = ours_of[name]
        if mine == "FED":
            return rows(load(BF / "in.pt"))
        t = rows(load(DEV / f"{mine}.pt"))
        return to_auth(t) if permuted else t

    by = {s["authors"]: s for s in res["steps"]}
    gq, gk = by["qr"]["ours_vs_bf16"]["video"]["gain"], by["kr"]["ours_vs_bf16"]["video"]["gain"]
    scale = None
    if abs(gq * gk - 1.0) > 0.02:  # ours carries the attention scale in q and k
        scale = (1.0 / math.sqrt(D)) / (gq * gk)
        res["notes"].append(f"our q and k after norm + rotary carry a gain of {gq:.4f} and {gk:.4f}: SDPA reference scale {scale:.6f}")
    res["own"]["bf16"] = own(lambda name: rows(load(BF / f"{name}.pt")), "bf16")
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1))
    res["own"]["ours"] = own(get_ours, "ours", scale)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1))

# the table
L = []
L.append("Flash block 0, forward 1 (text, seed 42, 4 s 1344x768): step by step, same fed inputs")
L.append("ours: device job 108 on yyz2-d30u08 with the authors' bf16 block inputs fed in (tree 721c4cfd08d2); fp32 and bf16: the authors' block 0 on CPU")
L.append("cells: rel err % (PCC); rows: video 32256, text 100, audio 356 tokens")
L.append(f"rule (written before the rows were read): {res['rule']}; '<<' marks the rows that meet it on video, 't'/'a' on text/audio")
L.append("")
L.append("Table A: each step as it ran (errors of the steps before it carried along)")
hdr = f"{'step':<42} | {'video: ours vs fp32':<20} | {'bf16 vs fp32':<18} | {'ours vs bf16':<12} | {'ours/bf16':<9} | {'text: ours, bf16':<17} | {'audio: ours, bf16':<17} | rule"
L.append(hdr)
L.append("-" * len(hdr))
for s in res["steps"]:
    bf = s["bf16_vs_fp32"]
    if "ours_vs_fp32" in s:
        o, ob = s["ours_vs_fp32"], s["ours_vs_bf16"]
        ratio = o["video"]["rel"] / bf["video"]["rel"] if bf["video"]["rel"] > 0 else float("nan")
        mark = ("<<" if s["meets_rule"]["video"] else "") + (" t" if s["meets_rule"]["text"] else "") + (" a" if s["meets_rule"]["audio"] else "")
        L.append(f"{s['step']:<42} | {o['video']['rel']:6.3f} ({o['video']['pcc']:.6f})    | {bf['video']['rel']:6.3f} ({bf['video']['pcc']:.6f})  | "
                 f"{ob['video']['rel']:6.3f}       | {ratio:6.2f}    | {o['text']['rel']:6.3f}, {bf['text']['rel']:6.3f}    | "
                 f"{o['audio']['rel']:6.3f}, {bf['audio']['rel']:6.3f}    | {mark}")
    else:
        L.append(f"{s['step']:<42} | {'-':<20} | {bf['video']['rel']:6.3f} ({bf['video']['pcc']:.6f})  | {'-':<12} | {'-':<9} | "
                 f"{'-':>6}, {bf['text']['rel']:6.3f}    | {'-':>6}, {bf['audio']['rel']:6.3f}    | {s['note']}")
L.append("")
L.append(f"first step that meets the rule: {res['first_step_meeting_rule']}")
if res["own"].get("ours"):
    L.append("")
    L.append("Table B: each op's own error: the authors' fp32 op applied to that side's own input of the step, against that side's output")
    L.append("(modulation tables: the authors' bf16 run's; weights: the checkpoint's in fp32; so an op's weights as held count as its own)")
    hdr = f"{'op':<42} | {'video: ours':<11} | {'bf16':<7} | {'ours/bf16':<9} | {'text: ours, bf16':<17} | {'audio: ours, bf16':<17}"
    L.append(hdr)
    L.append("-" * len(hdr))
    for label, o in res["own"]["ours"].items():
        bf = res["own"]["bf16"][label]
        ratio = o["video"]["rel"] / bf["video"]["rel"] if bf["video"]["rel"] > 0 else float("nan")
        L.append(f"{label:<42} | {o['video']['rel']:7.3f}     | {bf['video']['rel']:6.3f}  | {ratio:6.2f}    | "
                 f"{o['text']['rel']:6.3f}, {bf['text']['rel']:6.3f}    | {o['audio']['rel']:6.3f}, {bf['audio']['rel']:6.3f}")
for n in res["notes"]:
    L.append("note: " + n)
Path(str(out) + ".txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
