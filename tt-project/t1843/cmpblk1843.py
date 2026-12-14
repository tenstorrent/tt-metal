#!/usr/bin/env python3
# t1843: two blocks-fN folders, point by point.
#   cmpblk1843.py A_DIR B_DIR [--points points.json] [--layout-a L] [--layout-b L] [--only REGEX] [--chunk ROWS]
# A is the reference (the authors' fp32 folder). B is the other run: the authors' bf16 folder (the same layout), or
# our device dump (tt-project/t1843/drive1843.py; its layout comes from --points, from ../points.json next to B_DIR,
# or from the index lists in its inputs.pt).
# One line a point, in forward order:  CMPBLK {json}   with, for the text, video and audio rows of the packed
# sequence apart (when the layout of both sides is known) and for all rows:
#   pcc, rel_l2 = |a - b| / |a|, max_abs, rows;   growth = this block's rel_l2 / the block-level point before it.
# Other lines: CMPBLK_LAYOUT (how each side's rows were found), CMPBLK_NOTE, CMPBLK_ONLY (points one side lacks),
# and a last CMPBLK_DONE {json}.
# Rows are matched by stream: row k of a stream on side A against row k of that stream on side B, whatever the
# packed order of each side. Padding rows after the packed length are left out. A point that is packed on one side
# and one stream on the other (proj_out) is compared on the stream both have.
# Sums are float64; every tensor is cast to float32 when it is loaded (bf16 too); files are read on the CPU.
# A layout by hand: --layout-a text:0:100,audio:100:456,video:456:32712
import argparse
import itertools
import json
import math
import re
import sys
from pathlib import Path

import torch

STREAMS = ("text", "video", "audio")
STREAM_OF = {"proj_in": "video", "proj_out": "video", "v": "video", "hidden_states": "video",
             "audio_proj_in": "audio", "audio_proj_out": "audio", "va": "audio", "audio_hidden_states": "audio",
             "context_embedder": "text", "token_refiner": "text", "encoder_hidden_states": "text"}
HEAD = ("context_embedder", "token_refiner", "proj_in", "audio_proj_in", "packed")
TAIL = ("norm_out", "proj_out", "audio_proj_out", "v", "va")
BLOCK = re.compile(r"^block(\d+)(?:\.(.+))?$")


def out(tag, value=None):
    print(tag if value is None else f"{tag} {json.dumps(value, default=str)}", flush=True)


def load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001 (a file of ours that the weights-only reader turns down)
        return torch.load(path, map_location="cpu", weights_only=False)


def rows2d(t):
    """A saved tensor as float32 [rows, C]."""
    t = t.detach()
    if t.dtype != torch.float32:
        t = t.float()
    return t.reshape(-1, t.shape[-1]) if t.dim() >= 2 else t.reshape(-1, 1)


def as_sel(idx):
    """Row numbers as a slice when they are one run, else as they are."""
    idx = torch.as_tensor(idx).reshape(-1).long()
    if idx.numel() and torch.equal(idx, torch.arange(int(idx[0]), int(idx[0]) + idx.numel())):
        return slice(int(idx[0]), int(idx[0]) + idx.numel())
    return idx


def sel_len(sel):
    return sel.stop - sel.start if isinstance(sel, slice) else int(sel.numel())


def take(t, sel, lo, hi):
    return t[sel.start + lo : sel.start + hi] if isinstance(sel, slice) else t[sel[lo:hi]]


def num(x, digits=6):
    if x is None or not math.isfinite(x):
        return None if x is None else str(x)
    return float(f"{x:.{digits}g}")


class Acc:
    """Sums of one comparison, in float64."""

    def __init__(self):
        self.n = 0
        self.sa = self.sb = self.saa = self.sbb = self.sab = self.sdd = self.mx = 0.0
        self.bad_a = self.bad_b = 0
        self.rows = 0

    def add(self, x, y):
        x, y = x.double(), y.double()
        d = x - y
        sums = [float(x.sum()), float(y.sum()), float((x * x).sum()), float((y * y).sum()), float((x * y).sum()),
                float((d * d).sum())]
        if not all(math.isfinite(v) for v in sums):  # leave the cells out where either side is not finite
            fx, fy = torch.isfinite(x), torch.isfinite(y)
            self.bad_a += int((~fx).sum())
            self.bad_b += int((~fy).sum())
            ok = fx & fy
            x, y = torch.where(ok, x, torch.zeros_like(x)), torch.where(ok, y, torch.zeros_like(y))
            d = x - y
            sums = [float(x.sum()), float(y.sum()), float((x * x).sum()), float((y * y).sum()),
                    float((x * y).sum()), float((d * d).sum())]
            self.n += int(ok.sum())
        else:
            self.n += x.numel()
        self.sa, self.sb, self.saa, self.sbb, self.sab, self.sdd = (
            v + s for v, s in zip((self.sa, self.sb, self.saa, self.sbb, self.sab, self.sdd), sums))
        if d.numel():
            self.mx = max(self.mx, float(d.abs().max()))
        self.rows += x.shape[0]

    def merge(self, o):
        for k in ("n", "sa", "sb", "saa", "sbb", "sab", "sdd", "bad_a", "bad_b", "rows"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.mx = max(self.mx, o.mx)

    def rel(self):
        """|a - b| / |a| as a plain float, None when it is not a finite number."""
        if not self.n or not self.saa > 0:
            return None
        value = math.sqrt(self.sdd / self.saa)
        return value if math.isfinite(value) else None

    def result(self):
        if not self.n:
            return {"rows": self.rows}
        n = self.n
        va, vb = self.saa - self.sa * self.sa / n, self.sbb - self.sb * self.sb / n
        cov = self.sab - self.sa * self.sb / n
        pcc = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else None
        r = {"rows": self.rows, "pcc": None if pcc is None else round(pcc, 10),
             "one_minus_pcc": None if pcc is None else num(1.0 - pcc, 4),
             "rel_l2": num(math.sqrt(self.sdd / self.saa)) if self.saa > 0 else None, "max_abs": num(self.mx),
             "rms_a": num(math.sqrt(self.saa / n)), "rms_b": num(math.sqrt(self.sbb / n))}
        if self.bad_a or self.bad_b:
            r["nonfinite_a"], r["nonfinite_b"] = self.bad_a, self.bad_b
        return r


def accumulate(a, b, sa, sb, chunk):
    acc = Acc()
    rows = min(sel_len(sa), sel_len(sb))
    for lo in range(0, rows, chunk):
        hi = min(lo + chunk, rows)
        acc.add(take(a, sa, lo, hi), take(b, sb, lo, hi))
    return acc


class Side:
    """One blocks-fN folder: its files and where the text, video and audio rows sit in its packed points."""

    def __init__(self, folder, tag, layout_arg=None, points=None):
        self.dir, self.tag = Path(folder), tag
        self.names = {p.name[:-3] for p in self.dir.glob("*.pt")}
        self.inputs = {}
        if "inputs" in self.names:
            try:
                value = load(self.dir / "inputs.pt")
                self.inputs = value if isinstance(value, dict) else {}
            except Exception as exc:  # noqa: BLE001
                out("CMPBLK_NOTE", {"side": tag, "inputs.pt": f"not read: {type(exc).__name__}: {str(exc)[:200]}"})
        self.idx, self.counts, self.n, self.src = {}, {}, None, None
        for key, stream in (("hidden_states", "video"), ("audio_hidden_states", "audio"),
                            ("encoder_hidden_states", "text")):
            v = self.inputs.get(key)
            if torch.is_tensor(v) and v.dim() >= 2:
                self.counts[stream] = int(v.reshape(-1, v.shape[-1]).shape[0])
        if layout_arg:
            self._set({s: torch.arange(int(lo), int(hi)) for s, lo, hi in
                       (part.split(":") for part in layout_arg.split(","))}, "the command line")
        if not self.idx and points is None and (self.dir.parent / "points.json").exists():
            points = self.dir.parent / "points.json"
        if not self.idx and points is not None:
            try:
                lay = json.loads(Path(points).read_text())["layout"]
                self._set({s: torch.arange(int(lay[s][0]), int(lay[s][1])) for s in STREAMS}, str(points))
            except Exception as exc:  # noqa: BLE001
                out("CMPBLK_NOTE", {"side": tag, "points": f"{points} not used: {type(exc).__name__}: {str(exc)[:200]}"})
        if not self.idx and all(self.inputs.get(f"{s}_indices") is not None for s in STREAMS):
            self._set({s: self.inputs[f"{s}_indices"] for s in STREAMS}, "the index lists of inputs.pt")
        if not self.idx:
            self._from_tags()

    def _set(self, idx, src):
        self.idx = {s: as_sel(v) for s, v in idx.items() if s in STREAMS}
        self.counts.update({s: sel_len(v) for s, v in self.idx.items()})
        self.n = sum(sel_len(v) for v in self.idx.values())
        self.src = src

    def _from_tags(self):
        """token_tags of inputs.pt: the rows of each tag value, named by their count."""
        tags = self.inputs.get("token_tags")
        if not torch.is_tensor(tags) or "video" not in self.counts or "audio" not in self.counts:
            return
        tags = tags.reshape(-1)
        want = {"video": self.counts["video"], "audio": self.counts["audio"]}
        want["text"] = self.counts.get("text", tags.numel() - want["video"] - want["audio"])
        groups = {int(v): (tags == v).nonzero().reshape(-1) for v in tags.unique()}
        idx = {}
        for stream, count in want.items():
            hit = [v for v, rows in groups.items() if rows.numel() == count]
            if len(hit) != 1 or len(set(want.values())) != 3:
                return
            idx[stream] = groups[hit[0]]
        self._set(idx, "token_tags of inputs.pt, by the row count of each tag")

    def has(self, name):
        return name in self.names

    def get(self, name):
        return load(self.dir / f"{name}.pt")

    def streams_of(self, name, rows):
        """Which rows of a [rows, C] point belong to which stream."""
        if self.idx and self.n and rows >= self.n:
            return dict(self.idx)
        stream = STREAM_OF.get(name.split(".")[-1] if name.startswith("inputs.") else name)
        if stream is not None:
            count = self.counts.get(stream, rows)
            if rows >= count:
                return {stream: slice(0, count)}
        hit = [s for s, c in self.counts.items() if c == rows]
        return {hit[0]: slice(0, rows)} if len(hit) == 1 else {}

    def describe(self):
        return {"side": self.tag, "folder": str(self.dir), "layout_from": self.src, "packed_rows": self.n,
                "rows": {s: (sel_len(v), [v.start, v.stop] if isinstance(v, slice) else "scattered")
                         for s, v in self.idx.items()}, "stream_rows": self.counts}


def guess_layout(side, other, name, chunk):
    """A side without a layout: its packed order as the one of the six stream orders that fits the other side."""
    if side.idx or not other.idx or "video" not in side.counts or "audio" not in side.counts:
        return
    a, b = rows2d(side.get(name)), rows2d(other.get(name))
    rows = a.shape[0]
    counts = {"video": side.counts["video"], "audio": side.counts["audio"]}
    counts["text"] = rows - counts["video"] - counts["audio"]
    if counts["text"] < 0 or a.shape[1] != b.shape[1]:
        return
    scores = {}
    for order in itertools.permutations(STREAMS):
        lo, pcc = 0, []
        for s in order:
            take_rows = min(256, counts[s], sel_len(other.idx[s]))
            if take_rows:
                r = accumulate(a, b, slice(lo, lo + take_rows), other.idx[s] if isinstance(other.idx[s], slice)
                               else other.idx[s][:take_rows], chunk).result()
                pcc.append(r.get("pcc") or 0.0)
            lo += counts[s]
        scores["|".join(order)] = round(sum(pcc) / max(len(pcc), 1), 6)
    best = max(scores, key=scores.get)
    lo, idx = 0, {}
    for s in best.split("|"):
        idx[s] = torch.arange(lo, lo + counts[s])
        lo += counts[s]
    side._set(idx, f"a guess: the stream order that fits side {other.tag} best on {name} (mean PCC of the first rows)")
    out("CMPBLK_LAYOUT", {"side": side.tag, "guessed_order": best, "scores": scores})


def self_layout(side, name, chunk):
    """No layout on either side: the stream order in which a side's own embedded streams (token_refiner, proj_in,
    audio_proj_in) fit the rows of its first block's output best. Used only when the fit is clear."""
    parts = {"text": "token_refiner", "video": "proj_in", "audio": "audio_proj_in"}
    if side.idx or not all(side.has(q) for q in parts.values()):
        return
    a = rows2d(side.get(name))
    streams = {s: rows2d(side.get(q)) for s, q in parts.items()}
    counts = {s: side.counts.get(s, streams[s].shape[0]) for s in ("video", "audio")}
    counts["text"] = a.shape[0] - counts["video"] - counts["audio"]
    if counts["text"] < 0 or any(t.shape[1] != a.shape[1] for t in streams.values()):
        return
    scores = {}
    for order in itertools.permutations(STREAMS):
        lo, pcc = 0, []
        for s in order:
            take_rows = min(256, counts[s], streams[s].shape[0])
            if take_rows:
                r = accumulate(a, streams[s], slice(lo, lo + take_rows), slice(0, take_rows), chunk).result()
                pcc.append(r.get("pcc") or 0.0)
            lo += counts[s]
        scores["|".join(order)] = round(sum(pcc) / max(len(pcc), 1), 6)
    ranked = sorted(scores, key=scores.get, reverse=True)
    best = ranked[0]
    if scores[best] < 0.3 or scores[best] - scores[ranked[1]] < 0.05:
        out("CMPBLK_LAYOUT", {"side": side.tag, "own_streams_fit": "not clear, no layout set", "scores": scores})
        return
    lo, idx = 0, {}
    for s in best.split("|"):
        idx[s] = torch.arange(lo, lo + counts[s])
        lo += counts[s]
    side._set(idx, f"a guess: the stream order in which this side's own token_refiner, proj_in and audio_proj_in fit "
                   f"its {name} best (mean PCC of the first rows)")
    out("CMPBLK_LAYOUT", {"side": side.tag, "guessed_order": best, "scores": scores})


def compare(name, ta, tb, A, B, chunk):
    rec = {"point": name, "shape_a": list(ta.shape), "shape_b": list(tb.shape),
           "dtype_a": str(ta.dtype).replace("torch.", ""), "dtype_b": str(tb.dtype).replace("torch.", "")}
    a, b = rows2d(ta), rows2d(tb)
    if a.shape[1] != b.shape[1]:
        rec["error"] = f"widths differ: {a.shape[1]} and {b.shape[1]}"
        return rec, None
    ma, mb = A.streams_of(name, a.shape[0]), B.streams_of(name, b.shape[0])
    common = [s for s in STREAMS if s in ma and s in mb]
    total = Acc()
    if common:
        for s in common:
            if sel_len(ma[s]) != sel_len(mb[s]):
                rec.setdefault("rows_differ", {})[s] = [sel_len(ma[s]), sel_len(mb[s])]
            acc = accumulate(a, b, ma[s], mb[s], chunk)
            rec[s] = acc.result()
            total.merge(acc)
        if len(ma) != len(mb):
            rec["streams_compared"] = common
    else:
        if a.shape[0] != b.shape[0]:
            rec["rows_differ"] = {"all": [a.shape[0], b.shape[0]]}
        total = accumulate(a, b, slice(0, a.shape[0]), slice(0, b.shape[0]), chunk)
        rec["streams"] = "not known for this point"
    rec["all"] = total.result()
    return rec, total.rel()


def packed_from_streams(side):
    """The blocks' input of a side that did not save it: its stream points placed at their packed rows."""
    parts = {"text": "token_refiner", "video": "proj_in", "audio": "audio_proj_in"}
    if not side.idx or not all(side.has(p) for p in parts.values()):
        return None
    value = None
    for stream, point in parts.items():
        t = rows2d(side.get(point))
        sel = side.idx[stream]
        if value is None:
            value = torch.zeros(side.n, t.shape[1], dtype=torch.float32)
        value[sel] = t[: sel_len(sel)]
    return value.unsqueeze(0)


def gate_rows(side, gate, rows):
    """A block's gate as one row a packed row: as saved, or looked up by slot * 3 + token tag."""
    g = rows2d(gate)
    if g.shape[0] == rows:
        return g
    slot, tags = side.inputs.get("timestep_indices"), side.inputs.get("token_tags")
    if not torch.is_tensor(slot) or not torch.is_tensor(tags):
        raise ValueError(f"gate has {g.shape[0]} rows and inputs.pt has no timestep_indices / token_tags")
    index = slot.reshape(-1).long() * 3 + tags.reshape(-1).long()
    if index.numel() != rows or int(index.max()) >= g.shape[0]:
        raise ValueError(f"gate rows {g.shape[0]}, index up to {int(index.max())} over {index.numel()} rows")
    return g.index_select(0, index)


def derived_mid(side, slot, prev):
    """The hidden state after the attention half of a side that saved the block's children: prev + gate * attn.
    Checked, where the ff child is there too, against the block's own output: mid + gate_mlp * ff."""
    name = f"block{slot:02d}"
    attn = rows2d(side.get(f"{name}.attn"))
    before = rows2d(prev)
    mid = before + gate_rows(side, side.get(f"{name}.adaln_proj.2"), before.shape[0]) * attn
    check = None
    if side.has(f"{name}.ff") and side.has(f"{name}.adaln_proj.5") and side.has(name):
        whole = mid + gate_rows(side, side.get(f"{name}.adaln_proj.5"), before.shape[0]) * rows2d(side.get(f"{name}.ff"))
        block = rows2d(side.get(name))
        check = float((whole - block).double().norm() / block.double().norm().clamp_min(1e-30))
    return mid.unsqueeze(0), check


def compare_inputs(A, B, chunk):
    for key in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        va, vb = A.inputs.get(key), B.inputs.get(key)
        if torch.is_tensor(va) and torch.is_tensor(vb):
            out("CMPBLK", compare(f"inputs.{key}", va, vb, A, B, chunk)[0])
        elif torch.is_tensor(va) or torch.is_tensor(vb):
            out("CMPBLK_NOTE", {"point": f"inputs.{key}", "only_on": "A" if torch.is_tensor(va) else "B"})
    for key in ("timestep", "endpoint_timestep"):
        va, vb = A.inputs.get(key), B.inputs.get(key)
        if va is None and vb is None:
            continue
        fa = None if va is None else [float(x) for x in torch.as_tensor(va).reshape(-1)[:8]]
        fb = None if vb is None else [float(x) for x in torch.as_tensor(vb).reshape(-1)[:8]]
        rec = {"point": f"inputs.{key}", "a": fa, "b": fb}
        if fa and fb and len(fa) == len(fb):
            rec["max_abs"] = num(max(abs(x - y) for x, y in zip(fa, fb)))
        out("CMPBLK", rec)
    if B.inputs.get("layout_matches_device_order") is False or A.inputs.get("layout_matches_device_order") is False:
        out("CMPBLK_NOTE", {"point": "inputs", "row_metadata": "not compared: a side's lists are not in its saved row order"})
        return
    for key in ("token_tags", "timestep_indices", "position_ids"):
        va, vb = A.inputs.get(key), B.inputs.get(key)
        if not (torch.is_tensor(va) and torch.is_tensor(vb) and A.idx and B.idx):
            continue
        try:
            rec = {"point": f"inputs.{key}", "shape_a": list(va.shape), "shape_b": list(vb.shape)}
            ra, rb = per_row(va, A.n), per_row(vb, B.n)
            for s in STREAMS:
                xa, xb = take(ra, A.idx[s], 0, sel_len(A.idx[s])), take(rb, B.idx[s], 0, sel_len(B.idx[s]))
                same = xa.shape == xb.shape and bool(torch.equal(xa.double(), xb.double()))
                rec[s] = {"rows": int(xa.shape[0]), "equal": same}
                if not same and xa.shape == xb.shape:
                    rec[s]["rows_that_differ"] = int((xa.double() != xb.double()).any(dim=1).sum())
                    rec[s]["values_a"] = sorted({float(x) for x in xa.reshape(-1)[:4096].tolist()})[:6]
                    rec[s]["values_b"] = sorted({float(x) for x in xb.reshape(-1)[:4096].tolist()})[:6]
            out("CMPBLK", rec)
        except Exception as exc:  # noqa: BLE001
            out("CMPBLK_NOTE", {"point": f"inputs.{key}", "not_compared": f"{type(exc).__name__}: {str(exc)[:200]}"})


def per_row(t, n):
    """Row metadata as [n, k], whichever axis holds the rows."""
    t = t.squeeze()
    if t.dim() == 1:
        t = t.reshape(-1, 1)
    if t.shape[0] < n and t.shape[-1] >= n:
        t = t.transpose(0, -1)
    if t.shape[0] < n:
        raise ValueError(f"{tuple(t.shape)} has no axis of {n} rows")
    return t.reshape(t.shape[0], -1)[:n]


def compare_temb(A, B):
    """The time embedding: a row a timestep (the authors') against a row an adaLN slot (ours, padded wider)."""
    na = "temb" if A.has("temb") else "temb.0" if A.has("temb.0") else None
    nb = "temb" if B.has("temb") else "temb.0" if B.has("temb.0") else None
    if na is None or nb is None:
        return
    ta, tb = A.get(na), B.get(nb)
    a, b = rows2d(ta).double(), rows2d(tb).double()
    rec = {"point": "temb", "file_a": na, "file_b": nb, "shape_a": list(ta.shape), "shape_b": list(tb.shape),
           "dtype_a": str(ta.dtype).replace("torch.", ""), "dtype_b": str(tb.dtype).replace("torch.", "")}
    w = min(a.shape[1], b.shape[1])
    if w < 8:
        rec["note"] = "a side holds no embedding (width under 8): not compared"
        out("CMPBLK", rec)
        return
    if a.shape[1] != b.shape[1]:
        wide = a if a.shape[1] > w else b
        rec["width_compared"], rec["max_abs_beyond_it"] = w, num(float(wide[:, w:].abs().max()))
    a, b = a[:, :w], b[:, :w]
    rows = []
    for i in range(min(a.shape[0], 16)):
        rel = (b - a[i]).norm(dim=1) / a[i].norm().clamp_min(1e-30)
        j = int(rel.argmin())
        rows.append({"a_row": i, "b_row": j, "rel_l2": num(float(rel[j])), "max_abs": num(float((b[j] - a[i]).abs().max()))})
    rec["rows"] = rows
    rec["b_rows_matched"] = sorted({r["b_row"] for r in rows})
    out("CMPBLK", rec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a_dir")
    p.add_argument("b_dir")
    p.add_argument("--points", help="points.json of side B (our device dump)")
    p.add_argument("--layout-a", help="text:lo:hi,audio:lo:hi,video:lo:hi (row ranges of side A's packed points)")
    p.add_argument("--layout-b")
    p.add_argument("--only", help="only the points whose name matches this regular expression")
    p.add_argument("--chunk", type=int, default=2048, help="rows a step of the sums")
    args = p.parse_args()
    only = re.compile(args.only) if args.only else None
    A = Side(args.a_dir, "A", args.layout_a)
    B = Side(args.b_dir, "B", args.layout_b, args.points)
    for side in (A, B):
        if not side.dir.is_dir():
            out("CMPBLK_NOTE", {"side": side.tag, "error": f"{side.dir} is not a folder"})
            out("CMPBLK_DONE", {"points": 0, "error": "a folder is missing"})
            return 2
    both = (A.names & B.names) - {"inputs", "ours-x-after-f1"}
    blocks = sorted(n for n in both if BLOCK.match(n) and "." not in n)
    if blocks:
        guess_layout(A, B, blocks[0], args.chunk)
        guess_layout(B, A, blocks[0], args.chunk)
        if not A.idx and not B.idx:  # e.g. the authors' fp32 against the authors' bf16
            self_layout(A, blocks[0], args.chunk)
            if not A.idx:
                self_layout(B, blocks[0], args.chunk)
            guess_layout(A, B, blocks[0], args.chunk)
            guess_layout(B, A, blocks[0], args.chunk)
    out("CMPBLK_LAYOUT", A.describe())
    out("CMPBLK_LAYOUT", B.describe())
    if not (A.idx and B.idx):
        out("CMPBLK_NOTE", {"layout": "not known on both sides: packed points are compared over all rows in file "
                                      "order only; give --layout-a / --layout-b or --points"})

    def wanted(name):
        return only is None or only.search(name) is not None

    done, worst, prev_rel, prev_name = 0, None, None, None
    slots = sorted({int(BLOCK.match(n).group(1)) for n in (A.names | B.names) if BLOCK.match(n)})
    order = []
    if wanted("inputs"):
        order.append(("inputs", None))
    if wanted("temb"):
        order.append(("temb", None))
    order += [(n, None) for n in HEAD]
    for s in slots:
        name = f"block{s:02d}"
        kids = sorted(n for n in both if n.startswith(name + ".") and n != f"{name}.mid")
        order += [(n, None) for n in kids] + [(f"{name}.mid", s), (name, s)]
    order += [(n, None) for n in TAIL]
    listed = {n for n, _ in order}
    order += [(n, None) for n in sorted(both - listed - {"temb", "temb.0"})]

    for name, slot in order:
        if not wanted(name):
            continue
        try:
            if name == "inputs":
                compare_inputs(A, B, args.chunk)
                continue
            if name == "temb":
                compare_temb(A, B)
                continue
            ta = tb = None
            rec_extra = {}
            if A.has(name) and B.has(name):
                ta, tb = A.get(name), B.get(name)
            elif name == "packed" and (A.has(name) or B.has(name)):
                have, lack = (A, B) if A.has(name) else (B, A)
                made = packed_from_streams(lack)
                if made is None:
                    continue
                ta, tb = (have.get(name), made) if have is A else (made, have.get(name))
                rec_extra["derived"] = f"side {lack.tag}: token_refiner, proj_in and audio_proj_in at their packed rows"
            elif name.endswith(".mid") and (A.has(name) or B.has(name)):
                have, lack = (A, B) if A.has(name) else (B, A)
                block = name[:-4]
                if not (lack.has(f"{block}.attn") and lack.has(f"{block}.adaln_proj.2")):
                    continue
                earlier = [s for s in slots if s < slot and lack.has(f"block{s:02d}")]
                if earlier:
                    before = lack.get(f"block{earlier[-1]:02d}")
                else:
                    before = packed_from_streams(lack) if not lack.has("packed") else lack.get("packed")
                if before is None:
                    out("CMPBLK_NOTE", {"point": name, "not_derived": f"side {lack.tag} has no input of this block"})
                    continue
                made, check = derived_mid(lack, slot, before)
                ta, tb = (have.get(name), made) if have is A else (made, have.get(name))
                rec_extra["derived"] = f"side {lack.tag}: the block's input + gate (adaln_proj.2) * attn"
                rec_extra["derived_check_rel_l2"] = num(check)
            else:
                continue
            if not (torch.is_tensor(ta) and torch.is_tensor(tb)):
                out("CMPBLK_NOTE", {"point": name, "not_compared": "not a tensor on both sides"})
                continue
            rec, rel = compare(name, ta, tb, A, B, args.chunk)
            rec.update(rec_extra)
            is_block = bool(BLOCK.match(name)) and "." not in name
            if is_block or name == "packed":
                if is_block and prev_rel and rel is not None:
                    growth = rel / prev_rel["all"]
                    rec["growth"], rec["growth_from"] = num(growth, 5), prev_name
                    for s in STREAMS:
                        now = rec[s].get("rel_l2") if s in rec else None
                        if isinstance(now, float) and isinstance(prev_rel.get(s), float) and prev_rel[s] > 0:
                            rec[s]["growth"] = num(now / prev_rel[s], 5)
                    if worst is None or growth > worst[1]:
                        worst = (name, growth)
                prev_rel = None if not rel else {"all": rel, **{s: rec[s].get("rel_l2") for s in STREAMS if s in rec}}
                prev_name = name
            out("CMPBLK", rec)
            done += 1
        except Exception as exc:  # noqa: BLE001 (one point's failure is a line, the rest goes on)
            out("CMPBLK_NOTE", {"point": name, "not_compared": f"{type(exc).__name__}: {str(exc)[:300]}"})
    only_a, only_b = sorted(A.names - B.names), sorted(B.names - A.names)
    if only_a or only_b:
        out("CMPBLK_ONLY", {"only_in_a": only_a[:400], "only_in_b": only_b[:400]})
    out("CMPBLK_DONE", {"points": done, "a": str(A.dir), "b": str(B.dir),
                        "largest_growth": None if worst is None else {"point": worst[0], "growth": num(worst[1], 5)}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
