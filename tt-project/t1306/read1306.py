#!/usr/bin/env python3
"""read1306.py: task #1306's reader. Forward 1's points on the device against the authors' code on CPU, read by
/home/smarton/fasth3/private/lx-ref-dark/blocks/RULE-BLOCKS.txt (written first; this file only applies it).

  --cpu DIR   ref1306.py's saves: E.npy, B00..B49.npy (fp32, the authors' row order), in_*_indices.npy, arg_0.npy
              (timestep embedding), arg_1.npy (modulation indices), arg_2_0.npy / arg_2_1.npy (rotary cos / sin),
              F{k}.npy (forced test: the authors' block k on the device's own input)
  --dev DIR   drive_t1306.py's saves: E.npy, B{k}.npy (bf16 bits as int16, the device's row order), T.npy,
              rope_cos.npy, rope_sin.npy, adaln_idx.npy, layout-*.npy
  --out DIR   verdict.json, and the table unless --table names it
Row i of a class on one side is read against row i of that class on the other, each side through its own index
tensors. No time figure is read. Nothing here says the model is right or fixed. Run with python -I.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--table", default="")
ap.add_argument("--blocks", type=int, default=50)
ap.add_argument("--n-pic", type=int, default=2016, help="picture rows at the head of the video index tensor")
ap.add_argument("--bit-equal", default="unknown", choices=["yes", "no", "unknown"],
                help="the device save job's state after forward 1 against job 643's arm cpu-both")
ap.add_argument("--state-mine", default="")
ap.add_argument("--state-ref", default="")
ap.add_argument("--chunk", type=int, default=4096)
a = ap.parse_args()
CPU, DEV, OUT = Path(a.cpu), Path(a.dev), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("video", "picture", "audio", "text")
LINES = {"E": (0.03, 0.999, 0.10, 0.99), "B": (0.12, 0.99, 0.30, 0.95)}  # agrees: rel <=, PCC >=; parts: rel >, PCC <
said = []


def say(text):
    said.append(text)


def load(path):
    return np.load(path, allow_pickle=False) if Path(path).exists() else None


def real(x):  # the device's bf16 bit patterns (int16) as fp32, exactly; anything else as fp32
    if x.dtype == np.int16:
        return (np.ascontiguousarray(x).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32, copy=False)


def flat_f(path):  # a small table of values, flat, as fp64 (the timestep values of each side)
    x = load(path)
    return None if x is None else x.reshape(-1).astype(np.float64)


def flat(path):
    x = load(path)
    return None if x is None else x.reshape(-1).astype(np.int64)


def classes(text, video, audio):
    return {"video": video[a.n_pic:], "picture": video[:a.n_pic], "audio": audio, "text": text}


def measure(c_rows, d_rows):  # generators of matching fp32 chunks [rows, channels]; CPU the base
    s = dict(n=0, c=0.0, d=0.0, cc=0.0, dd=0.0, cd=0.0, e=0.0)
    per_row = []
    for c, d in zip(c_rows, d_rows):
        c, d = c.astype(np.float64), d.astype(np.float64)
        diff = d - c
        s["n"] += c.size; s["c"] += c.sum(); s["d"] += d.sum()
        s["cc"] += (c * c).sum(); s["dd"] += (d * d).sum(); s["cd"] += (c * d).sum(); s["e"] += (diff * diff).sum()
        per_row.append(np.sqrt((diff * diff).sum(-1) / np.maximum((c * c).sum(-1), 1e-30)))
    if not s["n"]:
        return None
    n = s["n"]
    cov = s["cd"] / n - s["c"] / n * s["d"] / n
    var = (s["cc"] / n - (s["c"] / n) ** 2) * (s["dd"] / n - (s["d"] / n) ** 2)
    return dict(rel=float(np.sqrt(s["e"] / max(s["cc"], 1e-30))), pcc=float(cov / np.sqrt(var)) if var > 0 else float("nan"),
                ratio=float(np.sqrt(s["dd"] / max(s["cc"], 1e-30))), med=float(np.median(np.concatenate(per_row))),
                rows=int(sum(len(p) for p in per_row)), norm_c=float(np.sqrt(s["cc"])), norm_d=float(np.sqrt(s["dd"])))


def chunks(x, idx, dev=False):
    for j in range(0, len(idx), a.chunk):
        rows = x[idx[j:j + a.chunk]]
        yield real(rows) if dev else rows.astype(np.float32, copy=False)


def reading(m, kind):
    if m is None:
        return "not compared"
    ar, ap_, pr, pp = LINES[kind]
    if m["rel"] <= ar and m["pcc"] >= ap_:
        return "split reading" if m["med"] > 0.30 else "AGREES"
    if m["rel"] > pr or m["pcc"] < pp:
        return "PARTS"
    return "close, not equal"


def norms(x, idx, dev=False):
    t = 0.0
    for rows in chunks(x, idx, dev):
        r = rows.astype(np.float64)
        t += (r * r).sum()
    return float(np.sqrt(t))


# ---- the two sides' rows ----
ci = [flat(CPU / f"in_{n}.npy") for n in ("text_indices", "video_indices", "audio_indices")]
di = [flat(DEV / f"layout-{n}.npy") for n in ("text_indices", "video_indices", "audio_indices")]
have_cpu = all(x is not None for x in ci) and (CPU / "E.npy").exists()
have_dev = all(x is not None for x in di) and (DEV / "E.npy").exists()
C = classes(*ci) if have_cpu else {}
D = classes(*di) if have_dev else {}
compared = {k: have_cpu and have_dev and len(C[k]) == len(D[k]) and len(C[k]) > 0 for k in CLASSES}
if have_cpu and have_dev:
    for k in CLASSES:
        if not compared[k]:
            say(f"{k} rows: not compared (a miss for that class): CPU {len(C[k])} rows, device {len(D[k])} rows")
    try:  # alignment check: the positions and tags of the rows paired
        cp, dp = load(CPU / "in_position_ids.npy"), load(DEV / "layout-position_ids.npy")
        ct, dt = load(CPU / "in_token_tags.npy"), load(DEV / "layout-token_tags.npy")
        for k in CLASSES:
            if not compared[k]:
                continue
            row = [f"{k} rows"]
            if cp is not None and dp is not None:
                x, y = cp.reshape(-1, cp.shape[-1])[C[k]], dp.reshape(-1, dp.shape[-1])[D[k]]
                row.append(f"positions equal on {float((x == y).all(-1).mean()):.4f} of the pairs")
            if ct is not None and dt is not None:
                row.append(f"tags equal on {float((ct.reshape(-1)[C[k]] == dt.reshape(-1)[D[k]]).mean()):.4f}")
            say("alignment: " + ", ".join(row))
    except Exception as e:
        say(f"alignment check not made: {type(e).__name__}: {e}")
elif not have_dev:
    say("the device save holds no E.npy or no layout: nothing is compared")
elif not have_cpu:
    say("the CPU save holds no E.npy or no index tensors: nothing is compared")


def point(name, kind):  # one point's rows per class, and each side's norms
    c, d = load(CPU / f"{name}.npy") if have_cpu else None, load(DEV / f"{name}.npy") if have_dev else None
    row = {"point": name, "cpu": c is not None, "dev": d is not None, "classes": {}}
    for k in CLASSES:
        r = {}
        if c is not None and d is not None and compared[k]:
            r = measure(chunks(c, C[k]), chunks(d, D[k], dev=True))
            r["reading"] = reading(r, kind)
        else:
            if c is not None and have_cpu:
                r["norm_c"] = norms(c, C[k])
            if d is not None and have_dev:
                r["norm_d"] = norms(d, D[k], dev=True)
            r["reading"] = "not compared"
        row["classes"][k] = r
    return row


points = [point("E", "E")] + [point(f"B{k:02d}", "B") for k in range(a.blocks)]
P = {p["point"]: p for p in points}


def rd(name, k):
    return P[name]["classes"][k].get("reading", "not compared")


def rel(name, k):
    return P[name]["classes"][k].get("rel")


# ---- T (timestep embedding) and P (rotary cos and sin) ----
extra = {}
try:
    ct, dt = load(CPU / "arg_0.npy"), load(DEV / "T.npy")
    ca, da = flat(CPU / "arg_1.npy"), flat(DEV / "adaln_idx.npy")
    if ct is None or dt is None:
        extra["T"] = {"reading": "not compared", "why": "a side holds no timestep embedding"}
    else:
        ct, dt = ct.reshape(-1, ct.shape[-1]), dt.reshape(-1, dt.shape[-1])
        if ct.shape == dt.shape:
            m = measure(iter([ct]), iter([dt]))
            extra["T"] = dict(m, reading=reading(m, "E"), how=f"whole tables {list(ct.shape)}")
        elif ct.shape[-1] == dt.shape[-1] and flat_f(CPU / "in_timestep.npy") is not None and flat_f(DEV / "timestep.npy") is not None \
                and len(flat_f(CPU / "in_timestep.npy")) == len(ct) and len(flat_f(DEV / "timestep.npy")) == len(dt):
            # run 4824: the CPU's arg_1 and the device's adaln_idx are modulation-row indices, not rows of these tables
            # (IndexError in the run before the forced test); the tables' rows are paired by their timestep value instead
            cv, dv = flat_f(CPU / "in_timestep.npy"), flat_f(DEV / "timestep.npy")
            pairs = [(i, j) for i in range(len(cv)) for j in range(len(dv)) if abs(float(cv[i]) - float(dv[j])) < 1e-6]
            lone = [f"{float(dv[j]):g}" for j in range(len(dv)) if j not in {p[1] for p in pairs}]
            if pairs and {p[0] for p in pairs} == set(range(len(cv))):
                m = measure(iter([ct[[p[0] for p in pairs]]]), iter([dt[[p[1] for p in pairs]]]))
                extra["T"] = dict(m, reading=reading(m, "E"), how=f"rows paired by timestep value {[f'{float(x):g}' for x in cv]}, pairs (CPU row, device row) "
                                  f"{pairs}; device rows with no CPU twin, timestep {lone or 'none'}; which row each token reads is not in the saves")
            else:
                extra["T"] = {"reading": "not compared", "why": f"timestep values do not pair: CPU {cv.tolist()}, device {dv.tolist()}"}
        elif ct.shape[-1] == dt.shape[-1] and ca is not None and da is not None and all(compared.values()):
            # the row each paired token reads on each side: the pairs (CPU row, device row) the tokens use
            pairs = sorted({(int(x), int(y)) for k in CLASSES for x, y in zip(ca[C[k]][::97], da[D[k]][::97])})
            m = measure(iter([ct[[p[0] for p in pairs]]]), iter([dt[[p[1] for p in pairs]]]))
            extra["T"] = dict(m, reading=reading(m, "E"), how=f"the rows the paired tokens read, pairs (CPU, device) {pairs}")
        else:
            extra["T"] = {"reading": "not compared", "why": f"shapes do not map: CPU {list(ct.shape)}, device {list(dt.shape)}"}
except Exception as e:
    extra["T"] = {"reading": "not compared", "why": f"{type(e).__name__}: {e}"}
try:
    cc, cs = load(CPU / "arg_2_0.npy"), load(CPU / "arg_2_1.npy")
    dc, ds = load(DEV / "rope_cos.npy"), load(DEV / "rope_sin.npy")
    if any(x is None for x in (cc, cs, dc, ds)) or not all(compared.values()):
        extra["P"] = {"reading": "not compared", "why": "a side holds no rotary tables, or a class is not compared"}
    else:
        cc, cs = cc.reshape(-1, cc.shape[-1]), cs.reshape(-1, cs.shape[-1])
        dc, ds = dc.reshape(-1, dc.shape[-1]), ds.reshape(-1, ds.shape[-1])
        r = cc.shape[-1]
        if r % 2 or dc.shape[-1] < r:
            raise ValueError(f"rotary widths do not map: CPU {r}, device {dc.shape[-1]}")
        # the device holds the authors' half-split channels interleaved (rope_channel_permutation): dev[2i] = ref[i],
        # dev[2i+1] = ref[i + r/2]; its columns past r are padding (cos 1, sin 0)
        back = np.concatenate([np.arange(0, r, 2), np.arange(1, r, 2)])
        allc = np.concatenate([C[k] for k in CLASSES]); alld = np.concatenate([D[k] for k in CLASSES])
        m = measure((np.concatenate([cc[allc[j:j + a.chunk]], cs[allc[j:j + a.chunk]]], -1) for j in range(0, len(allc), a.chunk)),
                    (np.concatenate([dc[alld[j:j + a.chunk]][:, back], ds[alld[j:j + a.chunk]][:, back]], -1)
                     for j in range(0, len(alld), a.chunk)))
        pad = float(max(np.abs(dc[:, r:] - 1).max(initial=0.0), np.abs(ds[:, r:]).max(initial=0.0)))
        extra["P"] = dict(m, reading=reading(m, "E"), how=f"cos and sin of every paired row, {r} channels; device padding off by at most {pad:.3g}")
except Exception as e:
    extra["P"] = {"reading": "not compared", "why": f"{type(e).__name__}: {e}"}

# ---- the verdict, in the rule's order ----
V = {"k_star": None, "verdict": None, "why": []}
dev_blocks = [k for k in range(a.blocks) if P[f"B{k:02d}"]["dev"] and P[f"B{k:02d}"]["cpu"]]
MAIN = ("video", "picture", "audio")
if not (have_cpu and have_dev):
    V["verdict"] = "not placed by the rule: a miss"
    V["why"].append("the device save is not on disk" if not have_dev else "the CPU save is not on disk")
elif a.bit_equal == "no":
    V["verdict"] = "not placed by the rule: a miss"
    V["why"].append("the device save job's state after forward 1 is not bit-equal to job 643's arm cpu-both")
else:
    e_parts = [k for k in CLASSES if rd("E", k) == "PARTS"] + [t for t in ("T", "P") if extra[t]["reading"] == "PARTS"]
    e_open = [k for k in CLASSES if rd("E", k) in ("split reading", "not compared")]
    parts_at = [k for k in dev_blocks if any(rd(f"B{k:02d}", c) == "PARTS" for c in MAIN)]
    if e_parts:
        V["verdict"] = "the input entering block 0"
        V["why"].append("PARTS at E on: " + ", ".join(e_parts) + " (blocks tabled, no block named)")
    elif e_open:
        V["verdict"] = "not placed by the rule: a miss"
        V["why"].append("E gives no reading on: " + ", ".join(f"{k} ({rd('E', k)})" for k in e_open))
    elif parts_at:
        ks = parts_at[0]
        V["k_star"] = ks
        who = [c for c in MAIN if rd(f"B{ks:02d}", c) == "PARTS"]
        early = [k for k in dev_blocks if k < ks and rd(f"B{k:02d}", "text") == "PARTS"]
        if early:
            V["why"].append(f"text rows read PARTS earlier, from block {early[0]}")
        before = [k for k in dev_blocks if k < ks]
        if ks > 0 and (not before or before[-1] != ks - 1):
            last = max([k for k in before if not any(rd(f"B{k:02d}", c) == "PARTS" for c in MAIN)], default=None)
            V["verdict"] = f"parts between saved blocks {'E' if last is None else last} and {ks}"
            V["why"].append(f"classes: {', '.join(who)}; block {ks - 1} is not in the device save: the rise test is not made")
        else:
            prev = "E" if ks == 0 else f"B{ks - 1:02d}"
            rises = {c: rel(f"B{ks:02d}", c) - rel(prev, c) for c in who if rel(prev, c) is not None}
            V["rises"] = rises
            if any(rd(f"B{ks:02d}", c) == "split reading" or rd(prev, c) == "split reading" for c in MAIN) or not rises:
                V["verdict"] = "not placed by the rule: a miss"
                V["why"].append(f"a split reading or a class not compared at the deciding point (block {ks})")
            elif max(rises.values()) >= 0.10:
                V["verdict"] = f"block {ks} parts"
                V["why"].append(f"classes: {', '.join(who)}; rise in rel L2 from {prev}: " + ", ".join(f"{c} {v:+.3f}" for c, v in rises.items()))
            else:
                first = next((k for k in dev_blocks if any(rd(f"B{k:02d}", c) != "AGREES" for c in MAIN)), ks)
                V["verdict"] = f"not one block: the difference grows over blocks {first}..{ks}"
                V["why"].append(f"a miss on naming one block; classes at block {ks}: {', '.join(who)}; rise from {prev}: "
                                + ", ".join(f"{c} {v:+.3f}" for c, v in rises.items()))
    elif dev_blocks and dev_blocks[-1] == a.blocks - 1 and rd(f"B{a.blocks - 1:02d}", "video") == "AGREES":
        V["verdict"] = "after the blocks: the output norm and projection, the unpacking or the scheduler step"
        V["why"].append("no block reads PARTS and the last block reads AGREES on video rows, while the forward's output differs (task 1305: video rows rel L2 0.696)")
    else:
        V["verdict"] = "not placed by the rule: a miss"
        V["why"].append("no saved block reads PARTS and the last block does not read AGREES on video rows"
                        + ("" if len(dev_blocks) == a.blocks else f"; device blocks saved: {len(dev_blocks)} of {a.blocks}"))
    if a.bit_equal == "unknown" and V["verdict"]:
        V["why"].append("the bit-equal check of the device save job was not given to the reader: the verdict holds only if it passed")

# ---- device-only rows (not a comparison) and forced rows ----
alone = []
if have_dev:
    prev = None
    for p in points:
        if not p["dev"]:
            prev = None
            continue
        row = {"point": p["point"]}
        for k in CLASSES:
            n = p["classes"][k].get("norm_d")
            row[k] = None if (prev is None or n is None or not prev.get(k)) else n / prev[k]
        alone.append(row)
        prev = {k: p["classes"][k].get("norm_d") for k in CLASSES}
forced = []
if have_cpu and have_dev:
    for k in range(a.blocks):
        f = load(CPU / f"F{k:02d}.npy")
        d = load(DEV / f"B{k:02d}.npy")
        dprev = load(DEV / ("E.npy" if k == 0 else f"B{k - 1:02d}.npy"))
        if f is None or d is None or dprev is None:
            continue
        row = {"block": k}
        for c in CLASSES:
            if not compared[c]:
                continue
            m = measure(chunks(f, C[c]), chunks(d, D[c], dev=True))
            step = measure(chunks(f, C[c]), chunks(dprev, D[c], dev=True))  # ||D_(k-1) - F_k|| / ||F_k||
            row[c] = {"f": m["rel"], "u": m["rel"] / step["rel"] if step["rel"] > 0 else None}
        forced.append(row)
if forced:
    ks, fv = V.get("k_star"), {r["block"]: r.get("video", {}).get("f") for r in forced}
    ctl = [fv[k] for k in (0, 24, 49) if fv.get(k) is not None and k != ks]
    if ks is not None and fv.get(ks) is not None and ctl:
        if fv[ks] > 3 * max(ctl) and fv[ks] >= 0.05:
            V["forced"] = f"a fault in block {ks} (video rows f {fv[ks]:.3f} against the largest control {max(ctl):.3f}; no bf16 host run, the controls stand in)"
        elif min(ctl) >= 0.05:
            V["forced"] = "every block tested differs alike: a common part (the weights with the adapter folded in, the positions, the timestep modulation or the attention settings) rather than one block"
        else:
            V["forced"] = "not told apart"
    elif ctl and min(ctl) >= 0.05 and len(ctl) == 3:
        V["forced"] = "every block tested differs alike: a common part (the weights with the adapter folded in, the positions, the timestep modulation or the attention settings) rather than one block"
    else:
        V["forced"] = "not told apart"

# ---- the state after forward 1 against task 1296's ----
state = None
if a.state_mine and a.state_ref and Path(a.state_mine).exists() and Path(a.state_ref).exists():
    try:
        import torch

        mine, ref = (torch.load(p, map_location="cpu", weights_only=True) for p in (a.state_mine, a.state_ref))
        state = {}
        for key in ("x", "xa", "v", "va"):
            x, y = mine.get(key), ref.get(key)
            if x is None or y is None or tuple(x.shape) != tuple(y.shape):
                state[key] = "not compared"
            elif torch.equal(x, y):
                state[key] = "bit-equal"
            else:
                x, y = x.double().flatten(), y.double().flatten()
                state[key] = (f"rel L2 {float((x - y).norm() / y.norm()):.3g}, PCC {float(torch.corrcoef(torch.stack([x, y]))[0, 1]):.6f}, "
                              f"max abs diff {float((x - y).abs().max()):.3g}")
    except Exception as e:
        state = {"error": f"{type(e).__name__}: {e}"}


# ---- the table ----
def cell(r):
    if "rel" not in r:
        return f"{'not compared':>46}"
    return f"{r['rel']:7.3f} {r['pcc']:7.4f} {r['ratio']:6.3f} {r['med']:6.3f} {r['reading']:<16}"


T = ["TABLE-BLOCKS: forward 1 of the LightX2V reference clip (base H3 + LightX2V reference adapter v1.0 768p, strength 1; case ex4,",
     "seed 44, 1344x768, 158 frames), the device (blx04, bf16) against the authors' code on CPU (fp32), read by RULE-BLOCKS.txt.",
     "Per class: rel L2, PCC, norm ratio device / CPU, row median of rel L2, reading. CPU is the base. One seed, one case, one",
     "forward, 158 frames where the card's workflow runs 124. No reading here says the model is right or fixed.",
     f"CPU save: {CPU} ({'on disk' if have_cpu else 'not on disk'}); device save: {DEV} ({'on disk' if have_dev else 'NOT on disk'}); "
     f"bit-equal check of the device save job: {a.bit_equal}", ""]
T += [f"note: {s}" for s in said] + [""]
T.append(f"{'point':<6}" + "".join(f"| {c + ' rows':<46}" for c in CLASSES))
for p in points[:1]:
    T.append(f"{p['point']:<6}" + "".join(f"| {cell(p['classes'][c])}" for c in CLASSES))
for t in ("T", "P"):
    x = extra[t]
    T.append(f"{t:<6}| " + (f"{x['rel']:7.3f} {x['pcc']:7.4f} {x['ratio']:6.3f} {x['med']:6.3f} {x['reading']} ({x['how']})"
                            if "rel" in x else f"not compared: {x.get('why', '')}"))
for p in points[1:]:
    T.append(f"{p['point']:<6}" + "".join(f"| {cell(p['classes'][c])}" for c in CLASSES))
T += ["", f"VERDICT (the rule's order): {V['verdict']}"] + [f"  {w}" for w in V["why"]]
if "forced" in V:
    T.append(f"FORCED TEST: {V['forced']}")
if forced:
    T += ["", "forced rows (the authors' fp32 block k on the device's own input to block k): f = ||D_k - F_k|| / ||F_k||, u = ||D_k - F_k|| / ||F_k - D_(k-1)||"]
    for r in forced:
        T.append(f"block {r['block']:2d} " + "".join(f"| {c} f {r[c]['f']:.3f} u {r[c]['u']:.3f} " for c in CLASSES if c in r))
if alone:
    T += ["", "device-only rows, NOT a comparison and naming no block: n_k = ||D_k|| / ||D_(k-1)|| per class (falls < 0.67, jumps > 1.5)"]
    for r in alone:
        w = lambda v: "      -      " if v is None else f"{v:6.3f} {'falls ' if v < 0.67 else 'jumps ' if v > 1.5 else 'steady'}"
        T.append(f"{r['point']:<6}" + "".join(f"| {c} {w(r[c])} " for c in CLASSES))
if have_cpu:
    T += ["", "CPU alone, NOT a comparison: ||C_k|| per class (video, picture, audio, text)"]
    for p in points:
        if p["cpu"]:
            T.append(f"{p['point']:<6}" + "".join(f"| {p['classes'][c].get('norm_c', float('nan')):12.1f} " for c in CLASSES))
if state is not None:
    T += ["", "state after forward 1 of this CPU run against task 1296's forward00.pt: " + json.dumps(state)]
table = Path(a.table) if a.table else OUT / "TABLE-BLOCKS.txt"
table.parent.mkdir(parents=True, exist_ok=True)
tmp = table.with_suffix(".tmp")
tmp.write_text("\n".join(T) + "\n")
os.replace(tmp, table)
V.update(table=str(table), have_cpu=bool(have_cpu), have_dev=bool(have_dev), dev_blocks=dev_blocks, notes=said, state=state,
         extra={t: {k: v for k, v in extra[t].items()} for t in extra}, forced_rows=forced,
         E={c: P["E"]["classes"][c] for c in CLASSES},
         blocks={p["point"]: {c: {k: p["classes"][c].get(k) for k in ("rel", "pcc", "ratio", "med", "reading")} for c in CLASSES} for p in points[1:]})
(OUT / "verdict.json.tmp").write_text(json.dumps(V, indent=1, default=str) + "\n")
os.replace(OUT / "verdict.json.tmp", OUT / "verdict.json")
print(f"READ1306 verdict: {V['verdict']}; k* {V['k_star']}; {'; '.join(V['why'])[:400]}; table {table}")
