#!/usr/bin/env python3
"""t1609: HyperFlow Flash forward 0 on host CPUs only: the authors' single blocks on the device's own inputs.

Stages (each skips what is on disk, so a rerun resumes):
  probe   load the model, and check the two halves written out here against the authors' block call (2000 rows)
  fwd32   the authors' float32 forward 0 with a dump per block (and the attention half's output of the read blocks)
  halves  per device block: attention half and feed-forward half in float32 and in bf16 on the device's own input
          of that half, against the device's output of that half -> out/halves-bNN.json
  fwd16   the authors' bf16 forward 0 with a dump per block
  curve   bf16 block outputs against the float32 ones, per row group -> out/curve-rows.json

Base: tt-project/t1577/ref1577.py (model set-up, chunked attention) and local1577.py (row map, loaders).
No device, no chip: torch on host CPUs only.
"""
import argparse
import copy
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.environ.get("T1609_SITE"), os.environ.get("T1609_SRC")):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=("probe", "fwd32", "halves", "fwd16", "curve"))
ap.add_argument("--root", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--sdpa-chunk-gb", type=float, default=8.0)
ap.add_argument("--blocks", default="0,24,30,38", help="device blocks the halves stage reads")
a = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(max(1, min(a.threads, 16)))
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
from hyperflow_h3_flash import transformer as FT  # noqa: E402

R = a.root
DEV, CPU, OUT = f"{R}/dev", f"{R}/cpu", f"{R}/out"
DUMP = {"fwd32": f"{R}/f32", "fwd16": f"{R}/bf16"}
DEVBLOCKS = [int(v) for v in a.blocks.split(",") if v != ""]
BF16, F32 = torch.bfloat16, torch.float32
os.makedirs(OUT, exist_ok=True)


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)  # a kill never leaves half a file


def jsave(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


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


def half1(blk, x, temb, adaln, rot):
    """Attention half of the authors' block (transformer_minimax_h3.py forward, first part). x (N, C) -> (N, C)."""
    dt = next(blk.parameters()).dtype
    shift_msa, scale_msa, gate_msa, _, _, _ = blk.adaln_proj(temb)
    h = x.to(dt).unsqueeze(0)
    n = blk.norm1(h)
    n = n * (1.0 + scale_msa.index_select(0, adaln)) + shift_msa.index_select(0, adaln)
    return (h + gate_msa.index_select(0, adaln) * blk.attn(n, rot, None))[0]


def half2(blk, x, temb, adaln):
    """Feed-forward half of the authors' block (second part). x (N, C) -> (N, C)."""
    dt = next(blk.parameters()).dtype
    _, _, _, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(temb)
    h = x.to(dt).unsqueeze(0)
    n = blk.norm2(h)
    n = n * (1.0 + scale_mlp.index_select(0, adaln)) + shift_mlp.index_select(0, adaln)
    return (h + gate_mlp.index_select(0, adaln) * blk.ff(n))[0]


def lin(terms, lo, hi):
    out = None
    for coef, t in terms:
        part = t[lo:hi].double() * coef
        out = part if out is None else out + part
    return out


def dots(ta, tb=None, chunk=4096):
    """Per-row float64 sum of (sum coef*t over ta) * (the same over tb; tb None: ta, i.e. the squared norm)."""
    n = ta[0][1].shape[0]
    out = torch.empty(n, dtype=torch.float64)
    for lo in range(0, n, chunk):
        p = lin(ta, lo, lo + chunk)
        q = p if tb is None else lin(tb, lo, lo + chunk)
        out[lo:lo + chunk] = (p * q).sum(1)
    return out


def measures(masks, Xd, Xc, Yd, Yc, Yf, Yb):
    """Xd, Xc: device / CPU input of the half; Yd, Yc: device / CPU output; Yf, Yb: float32 / bf16 half on Xd."""
    rows = {
        "e_in": dots([(1, Xd), (-1, Xc)]), "n_xc": dots([(1, Xc)]), "n_yc": dots([(1, Yc)]),
        "e_tot": dots([(1, Yd), (-1, Yc)]), "e_own": dots([(1, Yd), (-1, Yf)]), "e_giv": dots([(1, Yf), (-1, Yc)]),
        "e_b": dots([(1, Yb), (-1, Yf)]), "e_db": dots([(1, Yd), (-1, Yb)]),
        "u_f": dots([(1, Yf), (-1, Xd)]), "u_c": dots([(1, Yc), (-1, Xc)]),
        "e_upd": dots([(1, Yd), (-1, Xd), (-1, Yc), (1, Xc)]),
        "d_og": dots([(1, Yd), (-1, Yf)], [(1, Yf), (-1, Yc)]),
        "d_bg": dots([(1, Yb), (-1, Yf)], [(1, Yf), (-1, Yc)]),
    }
    out = {}
    for g, mask in masks.items():
        s = {k: float(v[mask].sum()) for k, v in rows.items()}
        q = lambda num, den: (math.sqrt(s[num] / s[den]) if s[den] > 0 else None)  # noqa: E731
        out[g] = {
            "rows": int(mask.sum()),
            "in_err": q("e_in", "n_xc"),  # the error the half is given
            "total": q("e_tot", "n_yc"),  # device output of the half against the CPU run's
            "own_dev": q("e_own", "n_yc"),  # device against float32 on the same input
            "given_after": q("e_giv", "n_yc"),  # the given error after the float32 half
            "gain": q("e_giv", "e_in"),  # absolute gain of the half on the error it is given
            "own_bf16": q("e_b", "n_yc"),  # bf16 against float32 on the same input
            "dev_vs_bf16": q("e_db", "n_yc"),
            "own_over_bf16": q("e_own", "e_b"),
            "cos_own_given": (s["d_og"] / math.sqrt(s["e_own"] * s["e_giv"]) if s["e_own"] > 0 and s["e_giv"] > 0
                              else None),
            "cos_bf16_given": (s["d_bg"] / math.sqrt(s["e_b"] * s["e_giv"]) if s["e_b"] > 0 and s["e_giv"] > 0
                               else None),
            "upd_over_out": q("u_c", "n_yc"),  # size of the CPU run's update beside its output
            "own_dev_upd": q("e_own", "u_f"),  # device's own error beside the float32 update on its input
            "own_bf16_upd": q("e_b", "u_f"),
            "upd_err": q("e_upd", "u_c"),  # task 1577's number: the update's error beside the update
        }
    return out


def row_map():
    lay = C.load(f"{CPU}/layout.pt")
    ent = C.load(f"{DEV}/entry.pt")
    meta = json.load(open(f"{DEV}/meta.json")) if os.path.exists(f"{DEV}/meta.json") else {}
    notes = []
    rm = C.build_rowmap(ent, lay, meta, notes)
    if rm is None:
        raise SystemExit(f"row map: {notes}")
    return lay, rm, notes


def stage_probe():
    m = load_model(BF16)
    kept = kept_of(m)
    say(f"model loaded: {len(m.transformer_blocks)} blocks, {len(kept)} kept; device blocks {DEVBLOCKS} are the "
        f"authors' {[kept[i] for i in DEVBLOCKS]}; torch {torch.__version__}, {torch.get_num_threads()} threads")
    res = {"torch": torch.__version__, "kept": kept, "threads": torch.get_num_threads()}
    for dt, name in ((F32, "f32"), (BF16, "bf16")):
        lay, x, xa, ts, r, _, note = inputs(dt)
        mm = m if dt == BF16 else None
        blk16 = m.transformer_blocks[kept[1]]
        if dt == BF16:
            h, temb, adaln, rot = entry(m, x, xa, lay, ts, r)
            blk = blk16
        else:
            m32 = copy.deepcopy(m).float() if mm is None else mm
            h, temb, adaln, rot = entry(m32, x, xa, lay, ts, r)
            blk = m32.transformer_blocks[kept[1]]
        n = 2000
        idx = torch.cat([torch.arange(0, 1000), torch.arange(h.shape[1] - 1000, h.shape[1])])
        hs, ad, ro = h[:, idx], adaln[idx], tuple(t[idx] for t in rot)
        whole = blk(hs, temb, ad, ro)[0]
        mine = half2(blk, half1(blk, hs[0], temb, ad, ro), temb, ad)
        res[name] = {"entry_dtype": str(h.dtype), "temb": list(temb.shape), "rot": [list(t.shape) for t in rot],
                     "rot_dtype": str(rot[0].dtype), "rows": n,
                     "halves_vs_block_maxabs": float((whole.float() - mine.float()).abs().max()),
                     "block_out_std": float(whole.float().std()), "note": note}
        say(f"{name}: {res[name]}")
    jsave(res, f"{OUT}/probe.json")


def stage_forward(name):
    dt = F32 if name == "fwd32" else BF16
    dump = DUMP[name]
    if os.path.exists(f"{OUT}/{name}.json"):
        say(f"{name}: done before")
        return
    os.makedirs(dump, exist_ok=True)
    m = load_model(dt)
    kept = kept_of(m)
    targets = {kept[i] for i in DEVBLOCKS}
    lay, x, xa, ts, r, ref, note = inputs(dt)
    h, temb, adaln, rot = entry(m, x, xa, lay, ts, r)
    if not os.path.exists(f"{dump}/block-in.pt"):
        save({"hidden": h, "temb": temb, "adaln_indices": adaln, "rotary": list(rot)}, f"{dump}/block-in.pt")
        jsave({"kept": kept, "dtype": str(dt), "note": note}, f"{dump}/blocks.json")
    done = [i for i in kept if os.path.exists(f"{dump}/block{i:02d}.pt")]
    last = max(done) if done else -1
    if last >= 0:
        h = C.load(f"{dump}/block{last:02d}.pt")
        say(f"{name}: resumed after the authors' block {last}")
    for i, blk in enumerate(m.transformer_blocks):
        if i <= last:
            continue
        if i not in kept:  # a dropped block: returns its input
            h = blk(h, temb, adaln, rot)
            continue
        hook = None
        if name == "fwd32" and i in targets:
            hook = blk.norm2.register_forward_pre_hook(
                lambda mod, args, i=i: save(args[0].detach().clone(), f"{dump}/block{i:02d}-ares.pt"))
        h = blk(h, temb, adaln, rot)
        if hook is not None:
            hook.remove()
        save(h, f"{dump}/block{i:02d}.pt")
        jsave({"stage": name, "block": i, "kept_index": kept.index(i), "of": len(kept),
               "std": float(h.float().std())}, f"{OUT}/zz-{name}-{i:02d}.json")
        say(f"{name}: the authors' block {i} ({kept.index(i) + 1} of {len(kept)})")
    hn = m.norm_out(h, temb, lay["timestep_indices"]).to(FT.get_parameter_dtype(m.proj_out))
    v = m.proj_out(hn).index_select(1, lay["video_indices"]).float()
    va = m.audio_proj_out(hn).index_select(1, lay["audio_indices"]).float()
    save({"v": v, "va": va}, f"{dump}/final.pt")
    rel = lambda p, q: float((p.double() - q.double()).norm() / q.double().norm())  # noqa: E731
    res = {"stage": name, "note": note, "torch": torch.__version__, "threads": torch.get_num_threads()}
    if ref is not None:
        res["v_vs_same_run_on_blx04"] = rel(v, ref["v"])
        res["va_vs_same_run_on_blx04"] = rel(va, ref["va"])
    if name == "fwd16":
        f32 = C.load(f"{CPU}/forward00-f32.pt")
        res["v_vs_f32"] = rel(v, f32["v"])
        res["va_vs_f32"] = rel(va, f32["va"])
        if ref is not None:
            res["t1517_v_vs_f32"] = rel(ref["v"], f32["v"])
            res["t1517_va_vs_f32"] = rel(ref["va"], f32["va"])
    jsave(res, f"{OUT}/{name}.json")
    say(f"{name}: {res}")


def stage_halves():
    lay, rm, notes = row_map()
    masks = {g: rm.masks[g] for g in ("video", "audio", "text", "all") if g in rm.masks}
    todo = [i for i in DEVBLOCKS if not os.path.exists(f"{OUT}/halves-b{i:02d}.json")]
    if not todo:
        say("halves: done before")
        return 0
    f32d = DUMP["fwd32"]
    kept = json.load(open(f"{f32d}/blocks.json"))["kept"]
    ready, missing = [], []
    for i in todo:
        need = [f"{DEV}/b{i:02d}.done", f"{f32d}/block{kept[i]:02d}.pt", f"{f32d}/block{kept[i]:02d}-ares.pt",
                f"{f32d}/block{kept[i - 1]:02d}.pt" if i else f"{f32d}/block-in.pt"]
        lack = [p for p in need if not os.path.exists(p)]
        (missing if lack else ready).append((i, lack))
    for i, lack in missing:
        say(f"halves: device block {i} waits for {lack}")
    if not ready:
        return 3
    m16 = load_model(BF16)
    bin32 = C.load(f"{f32d}/block-in.pt")
    temb32, adaln, rot32 = bin32["temb"], bin32["adaln_indices"], tuple(bin32["rotary"])
    _, x16, xa16, ts16, r16, _, note16 = inputs(BF16)
    _, temb16, adaln16, rot16 = entry(m16, x16, xa16, lay, ts16, r16)
    assert torch.equal(adaln, adaln16)
    del bin32

    def dev_t(fname):  # device rows put in the CPU run's row order, bf16 as dumped
        return C.rows2d(C.tens(C.load(f"{DEV}/{fname}")))[rm.dev_of_cpu]

    def cpu_t(path):
        return C.rows2d(C.tens(C.load(path))).float()

    for i, _ in ready:
        a_ = kept[i]
        path = f"{OUT}/halves-b{i:02d}.json"
        part = f"{OUT}/part-halves-b{i:02d}.json"
        res = {"device_block": i, "authors_block": a_, "row_map_notes": notes, "bf16_input_note": note16,
               "torch": torch.__version__, "threads": torch.get_num_threads()}
        Xd = dev_t("hidden-in.pt" if i == 0 else f"block{i - 1:02d}.pt")
        Ad = dev_t(f"block{i:02d}-ares.pt")
        Od = dev_t(f"block{i:02d}.pt")
        res["device_dtype"] = str(Xd.dtype)
        Xc = cpu_t(f"{f32d}/block-in.pt" if i == 0 else f"{f32d}/block{kept[i - 1]:02d}.pt")
        Ac = cpu_t(f"{f32d}/block{a_:02d}-ares.pt")
        Oc = cpu_t(f"{f32d}/block{a_:02d}.pt")
        b16 = m16.transformer_blocks[a_]
        b32 = copy.deepcopy(b16).float()
        Xdf, Adf, Odf = Xd.float(), Ad.float(), Od.float()
        # attention half on the device's block input
        Af = half1(b32, Xdf, temb32, adaln, rot32)
        Ab16 = half1(b16, Xd.to(BF16), temb16, adaln, rot16)
        Ab = Ab16.float()
        res["attn"] = measures(masks, Xdf, Xc, Adf, Ac, Af, Ab)
        jsave(res, part)
        say(f"halves: device block {i} attention half: video {res['attn'].get('video')}")
        # feed-forward half on the device's own feed-forward input (the device's attention half output)
        Of2 = half2(b32, Adf, temb32, adaln)
        Ob2 = half2(b16, Ad.to(BF16), temb16, adaln).float()
        res["ff"] = measures(masks, Adf, Ac, Odf, Oc, Of2, Ob2)
        jsave(res, part)
        say(f"halves: device block {i} feed-forward half: video {res['ff'].get('video')}")
        del Of2, Ob2
        # the whole block on the device's block input
        Of = half2(b32, Af, temb32, adaln)
        Ob = half2(b16, Ab16, temb16, adaln).float()
        res["block"] = measures(masks, Xdf, Xc, Odf, Oc, Of, Ob)
        jsave(res, part)
        del Of, Ob, Af, Ab, Ab16
        # self-check: the float32 halves on the CPU run's inputs give the CPU run's outputs
        chk = {}
        for key, got, want in (("attn", half1(b32, Xc, temb32, adaln, rot32), Ac),
                               ("ff", half2(b32, Ac, temb32, adaln), Oc)):
            e, n = dots([(1, got), (-1, want)]), dots([(1, want)])
            chk[key] = math.sqrt(float(e.sum()) / float(n.sum()))
        res["selfcheck_f32_on_cpu_input"] = chk
        res["complete"] = True
        jsave(res, path)
        os.remove(part)
        say(f"halves: device block {i} done; self-check {chk}")
        del Xd, Ad, Od, Xc, Ac, Oc, Xdf, Adf, Odf, b32
    return 3 if missing else 0


def stage_curve():
    lay, rm, notes = row_map()
    groups = [g for g in ("video", "audio", "text", "cond", "all") if g in rm.masks]
    f32d, b16d = DUMP["fwd32"], DUMP["fwd16"]
    kept = json.load(open(f"{f32d}/blocks.json"))["kept"]
    rows = []
    items = [("block-in", "block-in.pt", None)] + [(f"block{i:02d}", f"block{i:02d}.pt", i) for i in kept]
    for label, fname, i in items:
        if not (os.path.exists(f"{f32d}/{fname}") and os.path.exists(f"{b16d}/{fname}")):
            say(f"curve: {fname} is not in both dumps")
            continue
        c = C.rows2d(C.tens(C.load(f"{f32d}/{fname}"))).float()
        d = C.rows2d(C.tens(C.load(f"{b16d}/{fname}"))).float()
        s = C.row_sums(d, c)
        row = {"item": label, "authors_block": i, "device_block": (kept.index(i) if i is not None else None)}
        for g in groups:
            mask = rm.masks[g]
            got = C.metric(s[mask].sum(0), int(mask.sum()) * c.shape[1])
            row[g] = None if got is None else {"rel": got[0], "pcc": got[1]}
        rows.append(row)
        say(f"curve: {label}: video {row.get('video')}")
    res = {"rows": rows, "groups": groups, "row_map_notes": notes}
    for key in ("fwd32", "fwd16"):
        if os.path.exists(f"{OUT}/{key}.json"):
            res[key] = json.load(open(f"{OUT}/{key}.json"))
    res["dump"] = {"f32": f32d, "bf16": b16d, "files": len(glob.glob(f"{b16d}/block??.pt"))}
    jsave(res, f"{OUT}/curve-rows.json")


if a.stage == "probe":
    stage_probe()
elif a.stage in ("fwd32", "fwd16"):
    stage_forward(a.stage)
elif a.stage == "halves":
    sys.exit(stage_halves())
else:
    stage_curve()
