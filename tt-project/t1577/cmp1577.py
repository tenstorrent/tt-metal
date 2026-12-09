#!/usr/bin/env python3
"""Task 1577: compare two per-block dumps of one transformer forward (HyperFlow Flash forward 0).

CPU side  : ref1577.py --block-dump  (<run>/blocks/: layout.pt, block-in.pt, blocks.json, blockNN[-mod|-n1|-attn|-ares|-n2].pt,
            and <run>/forward00.pt, <run>/noise-*.pt), authors' code in float32, authors' row order and block numbers.
Device side: drive_blocks1577.py (<out>/blocks/: entry.pt, hidden-in.pt, rope-cos.pt, rope-sin.pt, blockNN[-n1|-ares|-n2|-mod].pt,
            v.pt, va.pt, noise.pt, meta.json), packed row order [text | condition video | audio | video targets | pad].

Usage:  cmp1577.py --cpu <dir> --dev <dir> --out <table.md> [--json <rows.json>]
        cmp1577.py --selftest
<dir> is the run folder or its blocks/ folder. One pair of big files is in memory at a time.
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import tempfile

import torch

JUMP_RATIO, JUMP_ABS = 2.0, 0.01
RULE = (
    f"a block 'jumps' when its video relative L2 is at least {JUMP_RATIO:g}x the previous block's "
    f"AND at least {JUMP_ABS:g} above it (previous of block 0 = hidden-in)"
)
KINDS = ["mod", "n1", "attn", "ares", "n2", "out"]  # order inside one block
SEGS = ["video", "audio", "text", "cond", "all"]


# ---------------------------------------------------------------- small helpers
def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def safe_load(path, notes, what=None):
    if not os.path.exists(path):
        notes.append(f"missing: {what or os.path.basename(path)} ({path})")
        return None
    try:
        return load(path)
    except Exception as e:  # odd or half-written file
        notes.append(f"unreadable: {path}: {type(e).__name__}: {str(e)[:120]}")
        return None


def read_json(path, notes):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        notes.append(f"no usable {os.path.basename(path)} ({type(e).__name__})")
        return None


def tens(obj, prefer=("hidden", "out", "x")):
    """The one tensor a dump object holds, or None."""
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict):
        for k in prefer:
            if torch.is_tensor(obj.get(k)):
                return obj[k]
        ts = [v for v in obj.values() if torch.is_tensor(v)]
        return ts[0] if len(ts) == 1 else None
    if isinstance(obj, (list, tuple)) and len(obj) == 1:
        return tens(obj[0])
    return None


def rows2d(t):
    t = t.detach()
    if t.dim() < 2:
        t = t.reshape(-1, 1)
    return t.reshape(-1, t.shape[-1]).float()


def flat_long(x):
    return x.reshape(-1).long() if torch.is_tensor(x) else None


def shp(x):
    if torch.is_tensor(x):
        return f"{tuple(x.shape)} {str(x.dtype).replace('torch.', '')}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(shp(v) for v in x[:8]) + "]"
    return type(x).__name__


def ranges(xs):
    xs = sorted(set(int(x) for x in xs))
    if not xs:
        return "none"
    out, a, b = [], xs[0], xs[0]
    for x in xs[1:] + [None]:
        if x is not None and x == b + 1:
            b = x
            continue
        out.append(str(a) if a == b else f"{a}-{b}")
        a = b = x
    return ", ".join(out)


def fnum(x, pcc=False):
    if x is None:
        return "-"
    if not math.isfinite(x):
        return "nan" if math.isnan(x) else "inf"
    if pcc:
        return f"{x:.6f}"
    return f"{x:.3e}" if 0 < abs(x) < 1e-4 else f"{x:.5f}"


def row_sums(d, c, idx=None, chunk=2048):
    """Per-row float64 sums [d, c, d*d, c*c, d*c, (d-c)^2]. d row for c row r is d[idx[r]] (idx None: same row)."""
    out = torch.empty(c.shape[0], 6, dtype=torch.float64)
    for i in range(0, c.shape[0], chunk):
        b = c[i : i + chunk].double()
        a = (d[i : i + chunk] if idx is None else d.index_select(0, idx[i : i + chunk])).double()
        out[i : i + chunk] = torch.stack(
            [a.sum(1), b.sum(1), (a * a).sum(1), (b * b).sum(1), (a * b).sum(1), ((a - b) ** 2).sum(1)], 1
        )
    return out


def metric(s, n):
    """(relative L2, PCC) from summed row sums s over n values."""
    sd, sc, sdd, scc, sdc, se = (float(v) for v in s)
    if n == 0:
        return None
    rel = math.sqrt(se) / math.sqrt(scc) if scc > 0 else (0.0 if se == 0 else float("inf"))
    vd, vc = sdd - sd * sd / n, scc - sc * sc / n
    pcc = (sdc - sd * sc / n) / math.sqrt(vd * vc) if vd > 0 and vc > 0 else float("nan")
    return (rel, pcc)


def whole(d, c):
    """(rel L2, PCC) of two same-shape tensors as one vector."""
    d, c = d.reshape(1, -1).float(), c.reshape(1, -1).float()
    return metric(row_sums(d, c).sum(0), c.numel())


def new_row(item, kind="entry", dev_block=None, cpu_block=None, note=""):
    r = {"item": item, "kind": kind, "dev_block": dev_block, "cpu_block": cpu_block, "note": note}
    r.update({s: None for s in SEGS})
    return r


# ---------------------------------------------------------------- row map (inverse of drive_blocks1577._force_rows)
class RowMap:
    pass


def build_rowmap(entry, lay, meta, notes):
    """Device packed row of every CPU (authors' order) row, and the segment of every CPU row. None if it cannot be built."""
    if not isinstance(lay, dict) or not torch.is_tensor(lay.get("video_indices")):
        notes.append("row map: CPU layout.pt has no video_indices: rows cannot be mapped")
        return None
    z = torch.zeros(0, dtype=torch.long)
    ti = flat_long(lay.get("text_indices"))
    ai = flat_long(lay.get("audio_indices"))
    vi = flat_long(lay["video_indices"])
    ti, ai = (z if ti is None else ti), (z if ai is None else ai)
    n_text, n_aud, n_vid = ti.numel(), ai.numel(), vi.numel()
    n_cpu = n_text + n_aud + n_vid
    entry = entry if isinstance(entry, dict) else {}
    inputs = entry.get("inputs") if isinstance(entry.get("inputs"), dict) else {}
    logical_n = None
    for v in (entry.get("logical_n"), inputs.get("logical_n"), (meta or {}).get("logical_n")):
        if isinstance(v, int) and not isinstance(v, bool):
            logical_n = v
            break
    if logical_n is None:
        logical_n = n_cpu
        notes.append("row map: device logical_n not recorded: took the CPU's row count")
    vout_raw, aout_raw = flat_long(inputs.get("video_out_indices")), flat_long(inputs.get("audio_out_indices"))
    v_len, src = None, None
    try:
        v_len, src = int(entry["assembly"][0]["args"][4]), "entry.assembly args"
    except Exception:
        pass
    if v_len is None and vout_raw is not None and vout_raw.numel():
        run = (vout_raw == vout_raw[0] + torch.arange(vout_raw.numel())).long().cumprod(0).sum()
        v_len, src = int(run), "leading run of video_out_indices"
    if v_len is None and torch.is_tensor(lay.get("timestep_indices")):
        ts = lay["timestep_indices"].reshape(-1).long()[vi]
        main = int(ts.mode().values)
        v_len, src = n_vid - int((ts != main).long().cumsum(0).eq(torch.arange(1, n_vid + 1)).sum()), "CPU timestep_indices"
    if v_len is None:
        v_len, src = n_vid, "assumed (no condition rows)"
    n_cond = n_vid - v_len
    if n_cond < 0:
        notes.append(f"row map: device video target rows {v_len} > CPU video rows {n_vid}: rows cannot be mapped")
        return None
    base = n_text + n_cond
    if aout_raw is not None and aout_raw.numel() >= n_aud:
        aout = aout_raw[:n_aud]
    else:
        aout = base + torch.arange(n_aud)
        if n_aud:
            notes.append("row map: no audio_out_indices in entry.pt: assumed audio rows right after the condition rows")
    if vout_raw is not None and vout_raw.numel() >= v_len:
        vout = vout_raw[:v_len]
    else:
        vout = base + n_aud + torch.arange(v_len)
        notes.append("row map: no video_out_indices in entry.pt: assumed video targets right after the audio rows")
    packed = torch.cat([torch.arange(n_text), n_text + torch.arange(n_cond), aout, vout])
    author = torch.cat([ti, vi[:n_cond], ai, vi[n_cond:]])
    bad = []
    if packed.unique().numel() != packed.numel() or packed.numel() != logical_n or int(packed.max()) != logical_n - 1:
        bad.append(f"device rows: {packed.numel()} mapped, {packed.unique().numel()} distinct, logical_n {logical_n}")
    if author.unique().numel() != n_cpu or int(author.max()) != n_cpu - 1 or int(author.min()) != 0:
        bad.append(f"CPU rows: {author.unique().numel()} distinct of {n_cpu}")
    if bad:
        notes.append("row map: NOT usable: " + "; ".join(bad))
        return None
    rm = RowMap()
    rm.n, rm.logical_n = n_cpu, logical_n
    rm.n_text, rm.n_cond, rm.n_aud, rm.v_len, rm.n_vid = n_text, n_cond, n_aud, v_len, n_vid
    rm.dev_of_cpu = torch.empty(n_cpu, dtype=torch.long)
    rm.dev_of_cpu[author] = packed
    seg = torch.empty(n_cpu, dtype=torch.long)
    seg[author] = torch.cat([torch.full((k,), i) for i, k in enumerate((n_text, n_cond, n_aud, v_len))])
    rm.masks = {"video": (seg == 1) | (seg == 3), "audio": seg == 2, "text": seg == 0, "cond": seg == 1, "all": seg >= 0}
    rm.src = src
    return rm


def cmp_rows(row, dev, cpu, rm):
    """Fill row with the per-segment numbers of a (rows, C) device tensor against the CPU's."""
    d, c = tens(dev), tens(cpu)
    if d is None or c is None:
        row["note"] = f"not one tensor: dev {shp(dev)}, cpu {shp(cpu)}"
        return row
    d, c = rows2d(d), rows2d(c)
    if rm is None or d.shape[1] != c.shape[1] or c.shape[0] != rm.n or d.shape[0] < rm.logical_n:
        why = "no row map" if rm is None else "shapes do not match after the row map"
        row["note"] = f"{why}: dev {tuple(d.shape)}, cpu {tuple(c.shape)}" + (
            f", map wants cpu rows {rm.n} and dev rows >= {rm.logical_n}" if rm is not None else ""
        )
        return row
    sums = row_sums(d, c, rm.dev_of_cpu)
    for name, mask in rm.masks.items():
        k = int(mask.sum())
        row[name] = metric(sums[mask].sum(0), k * c.shape[1]) if k else None
    bad = int((~torch.isfinite(sums[:, 5])).sum())
    if bad:
        row["note"] = (row["note"] + "; " if row["note"] else "") + f"{bad} rows with non-finite values"
    return row


# ---------------------------------------------------------------- entry items
def slot_map(entry, lay, cpu_adaln, rm, notes):
    """CPU timestep slot -> device timestep slot, from the two timestep_indices on the same rows."""
    inputs = entry.get("inputs") if isinstance(entry, dict) and isinstance(entry.get("inputs"), dict) else {}
    cts = flat_long(lay.get("timestep_indices")) if isinstance(lay, dict) else None
    if cts is None and cpu_adaln is not None:
        cts = cpu_adaln.reshape(-1).long() // 3
    dts = flat_long(inputs.get("timestep_indices"))
    if dts is None and torch.is_tensor(inputs.get("adaln_indices")):
        dts = inputs["adaln_indices"].reshape(-1).long() // 3
    if rm is None or cts is None or dts is None or cts.numel() != rm.n or dts.numel() < rm.logical_n:
        notes.append(
            "slot map: could not be derived (timestep_indices missing, short or one shard only): identity assumed for temb and mod"
        )
        return {}, False
    d, m, clash = dts[rm.dev_of_cpu], {}, []
    for s in cts.unique().tolist():
        u, cnt = d[cts == s].unique(return_counts=True)
        m[int(s)] = int(u[cnt.argmax()])
        if u.numel() > 1:
            clash.append(f"cpu slot {s} -> dev slots {u.tolist()} counts {cnt.tolist()}")
    if clash:
        notes.append("slot map: rows of one CPU slot sit in more than one device slot: " + "; ".join(clash))
    return m, True


def cmp_temb(row, dev_t, cpu_t, smap):
    d, c = rows2d(dev_t), rows2d(cpu_t)
    idx = [smap.get(s, s) for s in range(c.shape[0])]
    if d.shape[1] < c.shape[1] or max(idx) >= d.shape[0]:
        row["note"] = f"shapes do not match: dev {tuple(dev_t.shape)}, cpu {tuple(cpu_t.shape)}, dev slots wanted {idx}"
        return row
    dd = d[idx][:, : c.shape[1]]
    row["all"] = whole(dd, c)
    per = [fnum(whole(dd[i], c[i])[0]) for i in range(c.shape[0])]
    pad = float(d[:, c.shape[1] :].abs().max()) if d.shape[1] > c.shape[1] else 0.0
    row["note"] = (
        f"cpu slots 0..{c.shape[0] - 1} = dev slots {idx}; relL2 per slot {per}; "
        f"dev width {d.shape[1]} vs cpu {c.shape[1]}, max |dev pad columns| {pad:.3g}"
    )
    return row


def cmp_index(row, dev_i, cpu_i, rm, smap, mul):
    """Index rows after the row map; CPU slot numbers turned into device slot numbers (mul 3: adaln = slot*3+tag)."""
    d, c = flat_long(dev_i), flat_long(cpu_i)
    if rm is None or c.numel() != rm.n or d.numel() < rm.logical_n:
        row["note"] = f"shapes do not match (or no row map): dev {tuple(dev_i.shape)}, cpu {tuple(cpu_i.shape)}"
        return row
    slot = c // mul
    want = torch.tensor([smap.get(int(s), int(s)) for s in slot.tolist()]) * mul + c % mul
    same = d[rm.dev_of_cpu] == want
    parts = [f"{k} {float(same[m].double().mean()):.6f}" for k, m in rm.masks.items() if int(m.sum())]
    row["note"] = "integer rows, fraction equal after row map and slot map: " + ", ".join(parts)
    row["match"] = float(same.double().mean())
    return row


def cmp_rope(row, dev_t, cpu_t, rm, pad_value):
    d, c = rows2d(tens(dev_t)), rows2d(tens(cpu_t))
    R = c.shape[1]
    if d.shape[1] < R or rm is None:
        return cmp_rows(row, d, c, rm)
    half = R // 2
    perm = torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten()  # rope_channel_permutation
    best = None
    for label, cc in (("interleaved (cos[..., perm])", c[:, perm]), ("the CPU's own", c)):
        r = cmp_rows(new_row(row["item"]), d[:, :R], cc, rm)
        if r["all"] is not None and (best is None or r["all"][0] < best[1]["all"][0]):
            best = (label, r)
    if best is None:
        return cmp_rows(row, d[:, :R], c, rm)
    for s in SEGS:
        row[s] = best[1][s]
    row["note"] = f"device column order: {best[0]}"
    if d.shape[1] > R:
        pad = float((d[rm.dev_of_cpu][:, R:] - pad_value).abs().max())
        row["note"] += f"; dev width {d.shape[1]} vs cpu {R}, max |pad columns - {pad_value:g}| {pad:.3g}"
    return row


def cmp_mod(row, dev_m, cpu_m, smap, cpu_adaln, rm):
    """dev (tp, slots, 3*6*local), hidden split over tp; cpu list of 6 (slots*3, hidden), row = slot*3 + tag."""
    if not (isinstance(cpu_m, (list, tuple)) and len(cpu_m) == 6 and all(torch.is_tensor(x) for x in cpu_m)):
        row["note"] = f"CPU mod is not a list of 6 tensors: {shp(cpu_m)}"
        return row
    d = tens(dev_m)
    c = torch.stack([x.float().reshape(-1, x.shape[-1]) for x in cpu_m], 1)  # (slots*3, 6, H)
    H, nrow = c.shape[2], c.shape[0]
    ok = d is not None and d.dim() == 3 and d.shape[0] * (d.shape[2] // 18) == H and d.shape[2] % 18 == 0 and nrow % 3 == 0
    idx = [smap.get(s, s) for s in range(nrow // 3)] if ok else []
    if not ok or max(idx) >= d.shape[1]:
        row["note"] = f"shapes do not match: dev {shp(d) if d is not None else shp(dev_m)}, cpu 6 x {tuple(cpu_m[0].shape)}"
        return row
    tp, slots, local = d.shape[0], d.shape[1], d.shape[2] // 18
    d = d.float().reshape(tp, slots, 3, 6, local).permute(1, 2, 3, 0, 4).reshape(slots, 3, 6, H)
    d = d[idx].reshape(nrow, 6, H)
    sums = row_sums(d.reshape(nrow, -1), c.reshape(nrow, -1))
    row["all"] = metric(sums.sum(0), nrow * 6 * H)
    note = f"cpu slots = dev slots {idx}; 'all' = all {nrow} slot x tag rows"
    if rm is not None and cpu_adaln is not None and cpu_adaln.numel() == rm.n:
        a = cpu_adaln.reshape(-1).long()
        for name in ("video", "audio", "text", "cond"):
            used = a[rm.masks[name]].unique()
            used = used[used < nrow]
            row[name] = metric(sums[used].sum(0), used.numel() * 6 * H) if used.numel() else None
        note += "; other columns = the AdaLN rows those tokens use"
    row["note"] = note
    return row


def entry_rows(entry, lay, small, rm, smap, dev_b, cpu_run, rows, notes):
    """All of the entry with a CPU counterpart; the rest listed as 'no CPU counterpart'."""
    entry = entry if isinstance(entry, dict) else {}
    lay = lay if isinstance(lay, dict) else {}
    inputs = entry.get("inputs") if isinstance(entry.get("inputs"), dict) else {}
    done = set()

    def guard(row, fn, *a):
        try:
            fn(row, *a)
        except Exception as e:
            row["note"] = f"error: {type(e).__name__}: {str(e)[:160]}"
        rows.append(row)

    ctemb = small.get("temb")
    for key, val in (("temb", entry.get("temb")), ("inputs.timestep", inputs.get("timestep"))):
        if not torch.is_tensor(val):
            continue
        done.add(key)
        if rows2d(val).shape[1] == 1 and torch.is_tensor(lay.get("timestep")):  # raw timestep values, not temb rows
            guard(new_row(f"entry {key} vs layout timestep"), cmp_temb, val, lay["timestep"], smap)
        elif torch.is_tensor(ctemb):
            guard(new_row(f"entry {key} vs block-in temb"), cmp_temb, val, ctemb, smap)
        else:
            rows.append(new_row(f"entry {key}", note="CPU block-in.pt has no temb"))
    if torch.is_tensor(inputs.get("adaln_indices")):
        done.add("inputs.adaln_indices")
        if torch.is_tensor(small.get("adaln_indices")):
            guard(new_row("entry inputs.adaln_indices"), cmp_index, inputs["adaln_indices"], small["adaln_indices"], rm, smap, 3)
        else:
            rows.append(new_row("entry inputs.adaln_indices", note="CPU block-in.pt has no adaln_indices"))
    if torch.is_tensor(inputs.get("timestep_indices")):
        done.add("inputs.timestep_indices")
        if torch.is_tensor(lay.get("timestep_indices")):
            guard(new_row("entry inputs.timestep_indices"), cmp_index, inputs["timestep_indices"], lay["timestep_indices"], rm, smap, 1)
        else:
            rows.append(new_row("entry inputs.timestep_indices", note="CPU layout.pt has no timestep_indices"))
    if torch.is_tensor(inputs.get("endpoint_timestep")):
        done.add("inputs.endpoint_timestep")
        if torch.is_tensor(lay.get("endpoint_timestep")):
            guard(new_row("entry inputs.endpoint_timestep"), cmp_temb, inputs["endpoint_timestep"], lay["endpoint_timestep"], smap)
        else:
            rows.append(new_row("entry inputs.endpoint_timestep", note="no CPU counterpart"))
    for key in ("logical_n",):
        v = entry.get(key, inputs.get(key))
        if v is not None:
            done.update({key, f"inputs.{key}"})
            n_cpu = lay["token_tags"].numel() if torch.is_tensor(lay.get("token_tags")) else (rm.n if rm else None)
            rows.append(new_row(f"entry {key}", note=f"dev {v}, cpu rows {n_cpu}: {'same' if v == n_cpu else 'DIFFERENT'}"))
    # rope tables
    rot = small.get("rotary")
    for i, (name, padv) in enumerate((("rope-cos.pt", 1.0), ("rope-sin.pt", 0.0))):
        local = []
        d = safe_load(os.path.join(dev_b, name), local)
        if d is None or not (isinstance(rot, (list, tuple)) and len(rot) == 2):
            rows.append(new_row(name, note="; ".join(local) or "CPU block-in.pt has no rotary pair"))
            continue
        guard(new_row(f"{name} vs block-in rotary[{i}]"), cmp_rope, d, rot[i], rm, padv)
        del d
    # prompt rows
    rp, ehs = entry.get("ref_prompt"), lay.get("encoder_hidden_states")
    if rp is not None:
        done.add("ref_prompt")
        row = new_row("entry ref_prompt (prompt rows)")
        keep = {k: rp.get(k) for k in ("used", "rows", "device_rel_to_ref", "upload_rel_to_ref", "error") if isinstance(rp, dict) and k in rp}
        row["note"] = "device's own record: " + json.dumps(keep, default=str)
        try:
            path = rp.get("path") if isinstance(rp, dict) else None
            if path and os.path.exists(str(path)) and torch.is_tensor(ehs):
                import numpy as np

                c, hit = rows2d(ehs), None
                with np.load(str(path)) as zf:
                    for k in zf.files:
                        a = zf[k]
                        if a.ndim >= 2 and a.shape[-1] == c.shape[1] and a.size == c.numel():
                            hit = (k, torch.from_numpy(a.astype("float32")).reshape(-1, c.shape[1]))
                            break
                if hit:
                    row["text"] = whole(hit[1], c)
                    row["note"] += f"; text column = that file's '{hit[0]}' against the CPU's encoder_hidden_states"
                else:
                    row["note"] += f"; no array in {path} with the CPU prompt's shape {tuple(ehs.shape)}"
            else:
                row["note"] += "; reference prompt file not readable here or CPU layout has no encoder_hidden_states"
        except Exception as e:
            row["note"] += f"; prompt file check failed: {type(e).__name__}"
        rows.append(row)
    # start noise: same values? (layouts differ, so sorted values are compared)
    done.add("noise")
    local = []
    dn = safe_load(os.path.join(dev_b, "noise.pt"), local) if os.path.exists(os.path.join(dev_b, "noise.pt")) else None
    for i, nm in enumerate(("condition", "video", "audio")):
        row, cp = new_row(f"noise.pt[{i}] vs noise-{nm}.pt"), os.path.join(cpu_run, f"noise-{nm}.pt")
        try:
            a = tens(dn[i]) if isinstance(dn, (list, tuple)) and i < len(dn) else None
            if a is None or not os.path.exists(cp):
                row["note"] = "not on both sides" + (" (device part is None or noise.pt missing)" if a is None else " (no CPU file)")
            else:
                b = tens(load(cp))
                if b is None or a.numel() != b.numel():
                    row["note"] = f"shapes do not match: dev {shp(a)}, cpu {shp(b)}"
                else:
                    sa, sb = a.float().flatten().sort().values, b.float().flatten().sort().values
                    row["all"] = whole(sa, sb)
                    row["note"] = f"sorted values compared (dev {tuple(a.shape)}, cpu {tuple(b.shape)}); max |diff| {float((sa - sb).abs().max()):.3g}"
        except Exception as e:
            row["note"] = f"error: {type(e).__name__}: {str(e)[:120]}"
        rows.append(row)
    # everything else of the entry
    used_for_map = {"assembly_indices", "video_out_indices", "audio_out_indices"}
    for k in inputs:
        if f"inputs.{k}" not in done:
            extra = " (used for the row map)" if k in used_for_map else (" (None on device)" if inputs[k] is None else "")
            rows.append(new_row(f"entry inputs.{k}", note="no CPU counterpart" + extra))
    for k in entry:
        if k not in done and k != "inputs":
            extra = " (v_len for the row map)" if k == "assembly" else ""
            rows.append(new_row(f"entry {k}", note="no CPU counterpart" + extra))
    for k in ("position_ids", "endpoint_timestep", "timestep"):
        if k in lay and f"inputs.{k}" not in done and not (k == "timestep" and "inputs.timestep" in done):
            notes.append(f"CPU layout '{k}' has no device counterpart in the dump")


# ---------------------------------------------------------------- main compare
def resolve(d):
    b = os.path.join(d, "blocks")
    if os.path.isdir(b):
        return b, d
    return d, os.path.dirname(os.path.abspath(d))


def scan(folder):
    found = {}
    try:
        names = os.listdir(folder)
    except Exception:
        return found
    for fn in names:
        m = re.fullmatch(r"block(\d+)(?:-([a-z0-9]+))?\.pt", fn)
        if m:
            found[(int(m.group(1)), m.group(2) or "out")] = os.path.join(folder, fn)
    return found


def compare(cpu_dir, dev_dir):
    torch.set_num_threads(4)
    notes, rows = [], []
    cpu_b, cpu_run = resolve(cpu_dir)
    dev_b, dev_run = resolve(dev_dir)
    meta = read_json(os.path.join(dev_b, "meta.json"), notes) or {}
    bj = read_json(os.path.join(cpu_b, "blocks.json"), notes) or {}
    kept, dropped = bj.get("kept"), bj.get("dropped") or []
    cpu_f, dev_f = scan(cpu_b), scan(dev_b)
    dev_out = sorted(i for (i, k) in dev_f if k == "out")
    cpu_out = sorted(i for (i, k) in cpu_f if k == "out")
    nb = meta.get("num_blocks")
    if not kept:
        kept = None
        notes.append("block numbers: no kept list in blocks.json: device block i paired with CPU block i")
    elif isinstance(nb, int) and nb == len(kept) + len(dropped) and dropped:
        kept = None
        notes.append(f"block numbers: device has {nb} blocks (none dropped): device block i paired with CPU block i")
    elif isinstance(nb, int) and nb != len(kept):
        notes.append(f"block numbers: device num_blocks {nb} is not the CPU's kept count {len(kept)}: paired by kept list all the same")

    def cpu_no(i):
        return i if kept is None else (kept[i] if i < len(kept) else None)

    lay = safe_load(os.path.join(cpu_b, "layout.pt"), notes)
    entry = safe_load(os.path.join(dev_b, "entry.pt"), notes)
    rm = build_rowmap(entry, lay, meta, notes)
    bin_ = safe_load(os.path.join(cpu_b, "block-in.pt"), notes)
    small = {k: v for k, v in bin_.items() if k != "hidden"} if isinstance(bin_, dict) else {}
    cpu_adaln = small.get("adaln_indices") if torch.is_tensor(small.get("adaln_indices")) else None
    smap, smap_ok = slot_map(entry, lay, cpu_adaln, rm, notes)
    entry_rows(entry, lay, small, rm, smap, dev_b, cpu_run, rows, notes)

    # what enters block 0
    row = new_row("hidden-in.pt vs block-in.pt (enters block 0)", kind="in")
    hid = bin_.get("hidden") if isinstance(bin_, dict) else tens(bin_)
    local = []
    dh = safe_load(os.path.join(dev_b, "hidden-in.pt"), local)
    try:
        if dh is None or hid is None:
            row["note"] = "; ".join(local) or "CPU block-in.pt has no hidden"
        else:
            cmp_rows(row, dh, hid, rm)
    except Exception as e:
        row["note"] = f"error: {type(e).__name__}: {str(e)[:160]}"
    rows.append(row)
    del bin_, hid, dh
    gc.collect()

    # blocks
    one_side = {}
    for i in sorted({i for (i, _k) in dev_f}):
        a = cpu_no(i)
        for kind in KINDS:
            dp, cp = dev_f.get((i, kind)), cpu_f.get((a, kind)) if a is not None else None
            if dp is None and cp is None:
                continue
            if dp is None or cp is None:
                if kind == "out":
                    one_side.setdefault("out", []).append((i, "device only" if cp is None else "CPU only"))
                else:
                    one_side.setdefault(f"{kind}: {'device only' if cp is None else 'CPU only'}", []).append(i)
                continue
            label = f"block {i:02d} (authors' {a:02d}) {kind}"
            row, local = new_row(label, kind=kind, dev_block=i, cpu_block=a), []
            d = c = None
            try:
                d, c = safe_load(dp, local), safe_load(cp, local)
                if d is None or c is None:
                    row["note"] = "; ".join(local)
                elif kind == "mod":
                    cmp_mod(row, d, c, smap, cpu_adaln, rm)
                else:
                    cmp_rows(row, d, c, rm)
            except Exception as e:
                row["note"] = f"error: {type(e).__name__}: {str(e)[:160]}"
            rows.append(row)
            del d, c
            gc.collect()
    for k, v in one_side.items():
        if k == "out":
            notes.append("block outputs on one side only: " + ", ".join(f"device block {i} ({w})" for i, w in v))
        else:
            notes.append(f"inner file {k}, device blocks {ranges(v)}")

    # final outputs
    fwd_path = next((p for p in (os.path.join(cpu_run, "forward00.pt"), os.path.join(cpu_b, "forward00.pt")) if os.path.exists(p)), None)
    fwd = safe_load(fwd_path, notes) if fwd_path else None
    for name, key, seg in (("v.pt", "v", "video"), ("va.pt", "va", "audio")):
        row = new_row(f"{name} vs forward00 {key} (final output)", kind=key)
        dp = os.path.join(dev_b, name)
        try:
            if not isinstance(fwd, dict) or not torch.is_tensor(fwd.get(key)):
                row["note"] = "CPU dump has no forward00.pt yet" if fwd is None else f"forward00.pt has no '{key}'"
            elif not os.path.exists(dp):
                row["note"] = f"device dump has no {name}"
            elif rm is None:
                row["note"] = "no row map"
            else:
                d, c = rows2d(tens(load(dp))), rows2d(fwd[key])
                want = rm.v_len if key == "v" else rm.n_aud
                if key == "v" and c.shape[0] == rm.n_vid and rm.n_cond:
                    c = c[rm.n_cond :]
                    row["note"] = f"CPU's {rm.n_cond} condition rows left out; "
                if c.shape[0] != want or d.shape[0] < want or d.shape[1] != c.shape[1]:
                    row["note"] += f"shapes do not match: dev {tuple(d.shape)}, cpu {tuple(fwd[key].shape)}, target rows {want}"
                else:
                    row[seg] = row["all"] = metric(row_sums(d[:want], c).sum(0), c.numel())
                    row["note"] += f"first {want} device rows (target rows only)"
        except Exception as e:
            row["note"] = f"error: {type(e).__name__}: {str(e)[:160]}"
        rows.append(row)
    del fwd

    # ---- header
    paired = [i for i in dev_out if cpu_no(i) in cpu_out]
    cpu_expected = list(kept) if kept is not None else None
    cpu_missing = [a for a in (cpu_expected or []) if a not in cpu_out]
    dev_expected = list(range(nb)) if isinstance(nb, int) else None
    dev_missing = [i for i in (dev_expected or []) if i not in dev_out]
    partial = meta.get("complete") is not True or bool(cpu_missing) or bool(dev_missing) or len(paired) < len(dev_out)
    head = [f"CPU dump: `{cpu_b}`; device dump: `{dev_b}`"]
    if partial:
        why = []
        if meta.get("complete") is not True:
            why.append(f"device meta.json complete = {meta.get('complete')!r}" + (f", stop = {meta.get('stop')!r}" if meta.get("stop") else ""))
        if dev_missing:
            why.append(f"device blocks missing: {ranges(dev_missing)}")
        if cpu_missing:
            why.append(f"CPU blocks missing (authors' numbers): {ranges(cpu_missing)}")
        head.append("**PARTIAL RUN**: " + "; ".join(why or ["some device blocks have no CPU file"]))
    else:
        head.append("Complete run on both sides.")
    head.append(
        f"Block outputs present: device {ranges(dev_out)} ({len(dev_out)}); CPU, authors' numbers, {ranges(cpu_out)} ({len(cpu_out)}); "
        f"compared: device {ranges(paired)} ({len(paired)})"
    )
    if kept is not None:
        head.append(f"Block numbers: device block i = authors' block kept[i]; the authors' run drops blocks {dropped}")
    for k in ("errors", "missing"):
        if meta.get(k):
            head.append(f"device meta.json {k}: {json.dumps(meta[k], default=str)[:400]}")
    no_audio = rm is not None and rm.n_aud == 0
    if rm is not None:
        head.append(
            f"Rows: {rm.n} logical = {rm.n_text} text + {rm.n_cond} condition video + {rm.n_aud} audio + {rm.v_len} video targets "
            f"(video target count from {rm.src}); device rows past {rm.logical_n} are padding and dropped. "
            "'video' = condition + target rows, 'cond' = condition rows alone."
        )
        if no_audio:
            head.append("**This dump has no audio rows**: the audio columns are empty.")
    if smap_ok:
        head.append(f"Timestep slots, CPU -> device: {smap}")
    head.append("relL2 = ||dev - cpu|| / ||cpu||, all values cast to float32, sums in float64.")
    head += notes

    verdict, vlines = make_verdict(rows)
    return {"partial": partial, "head": head, "rows": rows, "verdict": verdict, "verdict_lines": vlines, "no_audio": no_audio}


def make_verdict(rows):
    def vid(r):
        return r["video"][0] if r and r["video"] is not None else None

    ent = next((r for r in rows if r["kind"] == "in"), None)
    outs = [r for r in rows if r["kind"] == "out" and vid(r) is not None]
    v = {"rule": RULE, "entry_rel": vid(ent), "blocks": [], "jump_block_dev": None, "jump_block_cpu": None}
    lines = [f"Rule: {RULE}."]
    prev, prev_name, jump = vid(ent), "hidden-in", None
    for r in outs:
        cur = vid(r)
        g = cur / prev if prev not in (None, 0) and math.isfinite(cur) else None
        is_jump = (prev is not None and cur >= JUMP_RATIO * prev and cur >= prev + JUMP_ABS) or not math.isfinite(cur)
        v["blocks"].append({"dev": r["dev_block"], "cpu": r["cpu_block"], "rel": cur, "growth": g, "prev": prev_name, "jump": is_jump})
        if is_jump and jump is None:
            jump = v["blocks"][-1]
        prev, prev_name = cur, f"block {r['dev_block']:02d}"
    if not outs:
        lines.append("No block output could be compared: no verdict.")
        return v, lines
    lines.append(
        "Video relL2 per device block, with its growth factor over the block before: "
        + ", ".join(f"{b['dev']:02d}: {fnum(b['rel'])} (x{b['growth']:.2f})" if b["growth"] is not None else f"{b['dev']:02d}: {fnum(b['rel'])}" for b in v["blocks"])
    )
    gaps = [b["dev"] for a, b in zip(v["blocks"], v["blocks"][1:]) if b["dev"] != a["dev"] + 1]
    if gaps:
        lines.append(f"Blocks {gaps} follow a gap: their growth factor is over the last block present, not the one before.")
    if ent is None or vid(ent) is None:
        lines.append("hidden-in could not be compared: block 00 has no previous value and is not judged by the rule.")
    first, last = v["blocks"][0], v["blocks"][-1]
    span = last["dev"] - first["dev"]
    mean = (last["rel"] / first["rel"]) ** (1.0 / span) if span > 0 and first["rel"] > 0 and math.isfinite(last["rel"]) else None
    v["mean_growth"] = mean
    if jump:
        v["jump_block_dev"], v["jump_block_cpu"] = jump["dev"], jump["cpu"]
        g = f"x{jump['growth']:.2f}" if jump["growth"] is not None else "non-finite"
        lines.append(
            f"**First jump: device block {jump['dev']:02d} (authors' block {jump['cpu']:02d})**: video relL2 {fnum(jump['rel'])}, "
            f"{g} over {jump['prev']}."
        )
        later = [b["dev"] for b in v["blocks"] if b["jump"] and b is not jump]
        if later:
            lines.append(f"Later blocks that also meet the rule: {later}.")
    else:
        lines.append(
            "**No block jumps: even growth**; mean growth factor per block "
            + (f"x{mean:.4f}" if mean is not None else "n/a")
            + f" (from block {first['dev']:02d} to block {last['dev']:02d})."
        )
    lines.append(
        f"Video relL2: at entry {fnum(vid(ent))}, after block {first['dev']:02d} {fnum(first['rel'])}, "
        f"after the last compared block ({last['dev']:02d}) {fnum(last['rel'])}."
    )
    aud = [(r["dev_block"], r["audio"][0]) for r in rows if r["kind"] == "out" and r["audio"] is not None]
    if aud:
        ea = ent["audio"][0] if ent and ent["audio"] is not None else None
        lines.append(f"Audio relL2: at entry {fnum(ea)}, after block {aud[0][0]:02d} {fnum(aud[0][1])}, after block {aud[-1][0]:02d} {fnum(aud[-1][1])}.")
    # inside the blocks that have inner files
    by = {}
    for r in rows:
        if r["dev_block"] is not None and r["kind"] in ("n1", "attn", "ares", "n2", "out") and vid(r) is not None:
            by.setdefault(r["dev_block"], []).append((r["kind"], vid(r)))
    prev_of = {b["dev"]: (vid(ent) if b["prev"] == "hidden-in" else next(x["rel"] for x in v["blocks"] if f"block {x['dev']:02d}" == b["prev"])) for b in v["blocks"]}
    v["inside"] = {}
    for i, seq in sorted(by.items()):
        if len(seq) < 2:
            continue
        chain = [("in", prev_of.get(i))] + seq if prev_of.get(i) is not None else seq
        steps = [(chain[k][0], chain[k][1] - chain[k - 1][1]) for k in range(1, len(chain))]
        top = max(steps, key=lambda s: s[1])
        v["inside"][i] = {"chain": chain, "largest_step_at": top[0]}
        lines.append(
            f"Inside block {i:02d} (video relL2): " + " -> ".join(f"{k} {fnum(x)}" for k, x in chain) + f"; largest step up at **{top[0]}**"
            " (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output)."
        )
    for key, seg in (("v", "video"), ("va", "audio")):
        r = next((r for r in rows if r["kind"] == key), None)
        if r is not None and r[seg] is not None:
            v[f"final_{key}"] = r[seg][0]
            lines.append(f"Final {key} against the CPU's: relL2 {fnum(r[seg][0])}, PCC {fnum(r[seg][1], True)}.")
        else:
            lines.append(f"Final {key}: not compared ({r['note'] if r else 'no row'}).")
    return v, lines


def render(res):
    aud = " (none: no audio rows)" if res["no_audio"] else ""
    out = ["# t1577: device against CPU, per block (forward 0)", ""]
    out += [f"- {h}" for h in res["head"]]
    out += ["", f"| item | video relL2 | video PCC | audio relL2{aud} | audio PCC | text relL2 | cond relL2 | all relL2 | all PCC | note |", "|" + "---|" * 10]
    for r in res["rows"]:

        def c(seg, j):
            return fnum(r[seg][j], j == 1) if r[seg] is not None else "-"

        cells = [r["item"], c("video", 0), c("video", 1), c("audio", 0), c("audio", 1), c("text", 0), c("cond", 0), c("all", 0), c("all", 1), r["note"].replace("|", "/")]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "## Verdict", ""] + [f"- {x}" for x in res["verdict_lines"]] + [""]
    return "\n".join(out)


def clean(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def run(cpu_dir, dev_dir, out_path, json_path=None):
    res = compare(cpu_dir, dev_dir)
    text = render(res)
    with open(out_path, "w") as f:
        f.write(text)
    if json_path:
        with open(json_path, "w") as f:
            json.dump(clean({k: res[k] for k in ("partial", "head", "rows", "verdict")}), f, indent=1)
    return res, text


# ---------------------------------------------------------------- selftest
def synth(root):
    """Two tiny dump folders in the real formats. Device block 3 (authors' 4) carries the injected error, inside it at ares."""
    import numpy as np

    g = torch.Generator().manual_seed(1577)
    n_text, n_cond, v_len, n_aud = 5, 4, 12, 3
    N, C, tp, pad_to, v_cap, a_cap = 24, 16, 4, 32, 16, 4
    R, head, D, Dp, local = 4, 6, 6, 8, 4
    kept, dropped = [0, 1, 3, 4, 5], [2]
    cpu, dev = os.path.join(root, "cpu"), os.path.join(root, "dev")
    cb, db = os.path.join(cpu, "blocks"), os.path.join(dev, "blocks")
    os.makedirs(cb), os.makedirs(db)
    rn = lambda *s: torch.randn(*s, generator=g)
    perm = torch.randperm(N, generator=g)
    ti, vi, ai = perm[:n_text], perm[n_text : n_text + n_cond + v_len], perm[n_text + n_cond + v_len :]
    cts, tags = torch.empty(N, dtype=torch.long), torch.empty(N, dtype=torch.long)
    cts[ti], cts[vi[:n_cond]], cts[vi[n_cond:]], cts[ai] = 1, 0, 1, 2  # CPU slots: condition 0, video 1, audio 2
    tags[ti], tags[vi], tags[ai] = 1, 0, 2
    s_map = {0: 2, 1: 0, 2: 1}  # device roles: video 0, audio 1, condition 2
    base = n_text + n_cond
    aout, vout = base + torch.arange(n_aud), base + n_aud + torch.arange(v_len)
    packed = torch.cat([torch.arange(n_text), n_text + torch.arange(n_cond), aout, vout])
    author = torch.cat([ti, vi[:n_cond], ai, vi[n_cond:]])

    def to_dev(c2, rel, dtype=torch.bfloat16):
        d = rn(pad_to, c2.shape[1])  # padding rows hold garbage
        x = c2[author]
        d[packed] = x + rel * x.pow(2).mean().sqrt() * rn(*x.shape)
        return d.to(dtype)

    # CPU side
    ehs = rn(1, n_text, 8)
    torch.save(
        {"timestep": torch.tensor([0.0, 1.0, 1.0]), "endpoint_timestep": torch.zeros(3), "timestep_indices": cts, "token_tags": tags,
         "position_ids": rn(N, 3).double(), "video_indices": vi, "audio_indices": ai, "text_indices": ti,
         "encoder_hidden_states": ehs, "positional_args": 0, "keys": ["hidden_states"]},
        os.path.join(cb, "layout.pt"),
    )
    hid, temb, cos, sin = rn(1, N, C), rn(3, D), rn(N, R).clamp(-1, 1), rn(N, R).clamp(-1, 1)
    torch.save({"hidden": hid, "temb": temb, "adaln_indices": cts * 3 + tags, "rotary": [cos, sin]}, os.path.join(cb, "block-in.pt"))
    with open(os.path.join(cb, "blocks.json"), "w") as f:
        json.dump({"kept": kept, "dropped": dropped}, f)
    cv, cva = rn(1, n_cond + v_len, 6), rn(1, n_aud, 5)
    torch.save({"x": rn(2), "xa": rn(2), "timestep": 1.0, "r": 0.0, "v": cv, "va": cva, "seconds": 1.0}, os.path.join(cpu, "forward00.pt"))
    nz = {"condition": rn(1, 4, 1, 2, 2), "video": rn(1, 4, 1, 3, 4), "audio": rn(n_aud, 2)}
    for k, x in nz.items():
        torch.save(x, os.path.join(cpu, f"noise-{k}.pt"))
    np.savez(os.path.join(root, "ref-prompt.npz"), prompt_embeds=ehs.numpy(), other=np.zeros(3))
    # device side
    perm_r = torch.stack([torch.arange(R // 2), torch.arange(R // 2) + R // 2], dim=1).flatten()
    for name, t, padv in (("rope-cos.pt", cos, 1.0), ("rope-sin.pt", sin, 0.0)):
        d = torch.full((pad_to, head), padv)
        d[packed, :R] = t[author][:, perm_r]
        torch.save(d, os.path.join(db, name))
    dts = torch.zeros(pad_to, dtype=torch.long)
    dts[packed] = torch.tensor([s_map[int(s)] for s in cts[author]])
    dtag = torch.zeros(pad_to, dtype=torch.long)
    dtag[packed] = tags[author]
    dtemb = torch.zeros(1, 1, 3, Dp)
    for s, t in s_map.items():
        dtemb[0, 0, t, :D] = temb[s]
    pad_idx = lambda idx, cap: torch.cat([idx, idx[:1].expand(cap - idx.numel())]).reshape(1, 1, 1, cap)
    entry = {
        "inputs": {"assembly_indices": torch.arange(pad_to).reshape(1, 1, 1, pad_to), "video_out_indices": pad_idx(vout, v_cap),
                   "audio_out_indices": pad_idx(aout, a_cap), "timestep": dtemb.clone(), "adaln_indices": (dts * 3 + dtag).reshape(1, 1, 1, pad_to),
                   "timestep_indices": dts.reshape(1, 1, 1, pad_to), "logical_n": N, "pad_to": pad_to, "endpoint_timestep": None},
        "layout": {"timestep": {"device_shape": [1, 1, 3, Dp], "dtype": "float32", "sp_dim": None}},
        "temb": dtemb, "pad_to": pad_to, "logical_n": N,
        "assembly": [{"args": [[["first", 1]], [v_cap, a_cap], n_text, n_aud, v_len, "rung0"], "kwargs": {}, "out": "tensor"}],
        "output_indices": "tensor", "timestep_rows": [0, 1, 2], "bucket": "b0", "stack_kwargs": {}, "token": "selftest", "job": 0,
        "noise": {"generator": "cpu", "seed": 42, "parts": [None, None, None]},
        "ref_prompt": {"path": os.path.join(root, "ref-prompt.npz"), "used": True, "rows": n_text, "device_rel_to_ref": 0.004, "upload_rel_to_ref": 0.0},
    }
    torch.save(entry, os.path.join(db, "entry.pt"))
    torch.save(to_dev(hid[0], 0.008), os.path.join(db, "hidden-in.pt"))
    torch.save([nz["condition"].reshape(4, 4).clone(), nz["video"].flatten()[torch.randperm(48, generator=g)].reshape(12, 4), nz["audio"].clone()], os.path.join(db, "noise.pt"))
    out_rel = [0.010, 0.011, 0.012, 0.080, 0.085]
    inner = {0: {"n1": 0.009, "ares": 0.010, "n2": 0.010}, 3: {"n1": 0.012, "ares": 0.078, "n2": 0.080}}
    for i, a in enumerate(kept):
        parts = {k: rn(1, N, C) for k in ("n1", "attn", "ares", "n2", "out")}
        mods = list(rn(9, 6 * C).chunk(6, dim=-1))
        for k, x in parts.items():
            torch.save(x, os.path.join(cb, f"block{a:02d}.pt" if k == "out" else f"block{a:02d}-{k}.pt"))
        torch.save(mods, os.path.join(cb, f"block{a:02d}-mod.pt"))
        torch.save(to_dev(parts["out"][0], out_rel[i]), os.path.join(db, f"block{i:02d}.pt"))
        if i in inner:
            for k, rel in inner[i].items():
                torch.save(to_dev(parts[k][0], rel), os.path.join(db, f"block{i:02d}-{k}.pt"))
            dm = torch.zeros(3, 3, 6, C)
            for s, t in s_map.items():
                for m in range(3):
                    for p in range(6):
                        dm[t, m, p] = mods[p][s * 3 + m]
            dm = dm.reshape(3, 3, 6, tp, local).permute(3, 0, 1, 2, 4).reshape(tp, 3, 18 * local)
            torch.save(dm.to(torch.bfloat16), os.path.join(db, f"block{i:02d}-mod.pt"))
    torch.save(rn(pad_to, C + 1).to(torch.bfloat16), os.path.join(db, "block00-n2.pt"))  # odd shape
    with open(os.path.join(cb, "block00-n1.pt"), "wb") as f:  # unreadable
        f.write(b"not a torch file")
    dv, dva = rn(v_cap, 6), rn(a_cap, 5)
    dv[:v_len] = cv[0, n_cond:] + 0.05 * rn(v_len, 6)
    dva[:n_aud] = cva[0] + 0.02 * rn(n_aud, 5)
    torch.save(dv.to(torch.bfloat16), os.path.join(db, "v.pt"))
    torch.save(dva.to(torch.bfloat16), os.path.join(db, "va.pt"))
    meta = {"task": 1577, "tp": [1, tp], "sp": [0, 2], "num_blocks": len(kept), "pad_to": pad_to, "logical_n": N, "complete": True,
            "stop": None, "inside": [0, 3], "errors": [], "missing": [], "notes": []}
    with open(os.path.join(db, "meta.json"), "w") as f:
        json.dump(meta, f)
    return cpu, dev, meta


def selftest():
    fails = []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            fails.append(what)

    with tempfile.TemporaryDirectory(prefix="cmp1577-") as root:
        cpu, dev, meta = synth(root)
        out, js = os.path.join(root, "table.md"), os.path.join(root, "rows.json")
        res, text = run(cpu, os.path.join(dev, "blocks"), out, js)
        rows = {r["item"]: r for r in res["rows"]}
        find = lambda s: next((r for k, r in rows.items() if s in k), None)
        v = res["verdict"]
        check(v["jump_block_dev"] == 3 and v["jump_block_cpu"] == 4, f"verdict names device block 3 / authors' 4 (got {v['jump_block_dev']}/{v['jump_block_cpu']})")
        check("First jump: device block 03 (authors' block 04)" in text and RULE in text, "table text names the block and prints the rule")
        check(v.get("inside", {}).get(3, {}).get("largest_step_at") == "ares", "inside block 3 the largest step is at ares")
        hin = find("hidden-in.pt")
        check(hin["video"] is not None and all(hin[s][0] < 0.02 for s in ("video", "audio", "text", "cond")), "hidden-in maps row for row (all segments under 0.02)")
        b3, b2 = find("block 03 (authors' 04) out"), find("block 02 (authors' 03) out")
        check(b3 and b2 and 0.06 < b3["video"][0] < 0.1 and b2["video"][0] < 0.02, "block rows carry the injected sizes")
        for name in ("entry temb", "entry inputs.timestep vs"):
            r = find(name)
            check(r is not None and r["all"] is not None and r["all"][0] < 1e-6, f"{name}: slots mapped, exact")
        for name in ("rope-cos.pt", "rope-sin.pt"):
            r = find(name)
            check(r["all"] is not None and r["all"][0] < 1e-6 and "interleaved" in r["note"], f"{name}: interleaved columns found, exact")
        for name in ("inputs.adaln_indices", "inputs.timestep_indices"):
            check(find(name).get("match") == 1.0, f"{name}: all rows equal")
        m3 = find("block 03 (authors' 04) mod")
        check(m3 and m3["all"] is not None and m3["all"][0] < 0.01 and m3["video"] is not None, "mod: slots, tags and TP shards line up")
        check(find("ref_prompt")["text"] is not None and find("ref_prompt")["text"][0] < 1e-6, "prompt file against the CPU prompt")
        check(all(find(f"noise.pt[{i}]")["all"][0] < 1e-6 for i in range(3)), "noise: same values on both sides")
        check(abs(find("v.pt")["video"][0] - 0.05) < 0.02 and find("va.pt")["audio"] is not None, "v / va: target rows compared")
        check("shapes do not match" in find("block 00 (authors' 00) n2")["note"], "odd shape: both shapes printed, run goes on")
        check("unreadable" in find("block 00 (authors' 00) n1")["note"], "unreadable file: noted, run goes on")
        check("no CPU counterpart" in find("inputs.assembly_indices")["note"] and "no CPU counterpart" in find("entry bucket")["note"], "entry items without a CPU file are listed")
        check(not res["partial"] and "Complete run" in text, "complete run reported as complete")
        check(os.path.getsize(js) > 0 and json.load(open(js))["verdict"]["jump_block_dev"] == 3, "json written")
        # partial run: device stopped early, one CPU block not written yet, no final outputs
        os.remove(os.path.join(dev, "blocks", "block04.pt"))
        os.remove(os.path.join(cpu, "blocks", "block03.pt"))
        os.remove(os.path.join(cpu, "forward00.pt"))
        os.remove(os.path.join(dev, "blocks", "v.pt"))
        meta.update(complete=False, stop="selftest stop")
        with open(os.path.join(dev, "blocks", "meta.json"), "w") as f:
            json.dump(meta, f)
        res2, text2 = run(os.path.join(cpu, "blocks"), dev, out)
        check(res2["partial"] and "PARTIAL RUN" in text2 and "device blocks missing: 4" in text2 and "CPU blocks missing (authors' numbers): 3" in text2, "partial run reported at the top with the missing blocks")
        check(res2["verdict"]["jump_block_dev"] == 3, "partial run: jump still found, over the last block present")
        # no entry.pt and no layout: nothing can be mapped, nothing crashes
        os.remove(os.path.join(dev, "blocks", "entry.pt"))
        os.remove(os.path.join(cpu, "blocks", "layout.pt"))
        res3, text3 = run(cpu, dev, out)
        check("no row map" in text3 and "No block output could be compared" in text3, "no layout: shapes printed, no crash")
        print(text if fails else "\n".join(text.split("\n")[:12] + ["..."] + res["verdict_lines"]))
    print("SELFTEST " + ("FAILED: " + "; ".join(fails) if fails else "PASSED"))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", help="CPU dump: the run folder or its blocks/ folder")
    ap.add_argument("--dev", help="device dump: the run folder or its blocks/ folder")
    ap.add_argument("--out", help="markdown table to write")
    ap.add_argument("--json", help="rows and verdict as JSON")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.cpu and a.dev and a.out):
        ap.error("--cpu, --dev and --out are needed (or --selftest)")
    res, text = run(a.cpu, a.dev, a.out, a.json)
    print("\n".join(f"- {h}" for h in res["head"][:4]))
    print("\n".join(res["verdict_lines"]))
    print(f"table: {a.out}" + (f"; json: {a.json}" if a.json else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
