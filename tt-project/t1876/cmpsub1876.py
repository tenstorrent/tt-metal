#!/usr/bin/env python3
# FastH3 task 1876: cmpsub1876.py --ours SUB --fp32 SUB --bf16 SUB [--ours-fed SUB] --out TABLE.md
# Compares row subsets written by sub1876.py (ours = the device dump; fp32 and bf16 = the authors' two runs).
# Per point and per stream (video, text, audio apart): rel L2 in % (|x - ref| / |ref|, float64) and PCC for
#   ours vs fp32 | bf16 vs fp32 | ours vs bf16 | ratio (ours vs fp32) / (bf16 vs fp32)   (and the same for --ours-fed)
# One row per point in the order proj_in, audio_proj_in, context_embedder, token_refiner, (packed), each block,
# norm_out, proj_out, audio_proj_out, v, va. Any two of the arms are enough; a missing arm leaves empty cells.
# Also an alignment check at proj_in (min and median per-row PCC of the first 1008, the middle and the last 1008
# video rows), so a different row order of the start picture's condition rows shows. Writes TABLE.json beside it.
import argparse
import json
import re
from pathlib import Path

import torch

STREAMS = ("video", "text", "audio")
HEAD = ("proj_in", "audio_proj_in", "context_embedder", "token_refiner", "packed")
TAIL = ("norm_out", "proj_out", "audio_proj_out", "v", "va")
BLOCK = re.compile(r"^block(\d+)$")
PACKED_AS = {"proj_in": "video", "audio_proj_in": "audio", "token_refiner": "text"}
COND = 1008  # rows of the start picture's latent frame, the first rows of the authors' video stream
FRAME_GROUPS = (("picture rows", -1, -1), ("frame 0", 0, 0), ("frames 1-7", 1, 7), ("frames 8-15", 8, 15),
                ("frames 16-23", 16, 23), ("frames 24-31", 24, 31))


def same_rows(tx, tr):
    """v is kept in full: the device has the 32256 target rows, the authors [1008 picture rows | 32256 target rows]."""
    if tx.shape != tr.shape and tx.dim() == 2 and tr.dim() == 2 and tx.shape[1] == tr.shape[1]:
        if tr.shape[0] - tx.shape[0] == COND:
            return tx, tr[COND:]
        if tx.shape[0] - tr.shape[0] == COND:
            return tx[COND:], tr
    return tx, tr


def load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001
        return torch.load(path, map_location="cpu", weights_only=False)


class Arm:
    def __init__(self, tag, folder):
        self.tag, self.dir = tag, Path(folder)
        self.doc = json.loads((self.dir / "rows.json").read_text())
        self.names = {p.name[:-3] for p in self.dir.glob("*.pt")}

    def get(self, name):
        if name not in self.names:
            # the device dump has no stream point for the whole video stream: its block 0 input (packed) holds the
            # projected rows of each stream in the same kept rows
            if name in PACKED_AS and "packed" in self.names and self.tag in ("ours", "fed"):
                packed = load(self.dir / "packed.pt")
                return {PACKED_AS[name]: packed[PACKED_AS[name]]} if PACKED_AS[name] in packed else None
            return None
        return load(self.dir / f"{name}.pt")


def metrics(x, ref):
    x, ref = x.double().reshape(-1), ref.double().reshape(-1)
    if x.numel() != ref.numel() or x.numel() == 0:
        return {"error": f"sizes {x.numel()} and {ref.numel()}"}
    denom = float(ref.norm())
    xc, rc = x - x.mean(), ref - ref.mean()
    d = float(xc.norm() * rc.norm())
    return {"rel": 100.0 * float((x - ref).norm()) / denom if denom else None,
            "pcc": float((xc * rc).sum()) / d if d else None}


def row_pcc(x, ref):
    x, ref = x.double(), ref.double()
    xc, rc = x - x.mean(1, keepdim=True), ref - ref.mean(1, keepdim=True)
    return (xc * rc).sum(1) / (xc.norm(dim=1) * rc.norm(dim=1)).clamp_min(1e-300)


def fmt(v, digits=4):
    return "" if v is None else f"{v:.{digits}g}"


def main():
    p = argparse.ArgumentParser()
    for arm in ("ours", "fp32", "bf16", "ours-fed"):
        p.add_argument(f"--{arm}")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    arms = {tag: Arm(tag, folder) for tag, folder in (("ours", a.ours), ("fp32", a.fp32), ("bf16", a.bf16),
                                                      ("fed", a.ours_fed)) if folder}
    if len(arms) < 2:
        raise SystemExit("CMPSUB1876 needs at least two arms")
    notes = []
    first = next(iter(arms.values()))
    for arm in arms.values():  # the same rows on every side, or nothing is comparable
        for key in ("stream_rows", "rows"):
            if arm.doc.get(key) != first.doc.get(key):
                notes.append(f"{key} of {arm.tag} differ from {first.tag}: {arm.doc.get('stream_rows')} and {first.doc.get('stream_rows')}")
    pairs = [("ours", "fp32"), ("bf16", "fp32"), ("ours", "bf16")] + ([("fed", "fp32"), ("fed", "bf16")] if "fed" in arms else [])
    names = set().union(*(arm.names for arm in arms.values()))
    blocks = sorted((n for n in names if BLOCK.match(n)), key=lambda n: int(BLOCK.match(n).group(1)))
    order = [n for n in HEAD if n in names] + blocks + [n for n in TAIL if n in names]
    result = {"task": 1876, "arms": {t: str(arm.dir) for t, arm in arms.items()}, "notes": notes,
              "stream_rows": first.doc.get("stream_rows"), "kept_rows": {s: len(r) for s, r in first.doc.get("rows", {}).items()},
              "metric": "rel = 100 * |x - ref| / |ref| over the kept rows (float64); pcc over the same cells",
              "points": {}}
    krows_v = (first.doc.get("rows") or {}).get("video") or []
    kv = torch.tensor(krows_v, dtype=torch.long)
    kf = torch.where(kv < COND, torch.full_like(kv, -1), (kv - COND) // COND)  # latent frame of each kept video row
    frames = {}
    for name in order:
        vals = {t: arm.get(name) for t, arm in arms.items()}
        rec = {}
        for s in STREAMS:
            cell = {}
            for x, ref in pairs:
                tx = vals.get(x, {}).get(s) if isinstance(vals.get(x), dict) else None
                tr = vals.get(ref, {}).get(s) if isinstance(vals.get(ref), dict) else None
                if tx is not None and tr is not None:
                    tx, tr = same_rows(tx, tr)
                    cell[f"{x}_vs_{ref}"] = metrics(tx, tr) if tx.shape == tr.shape else {"error": f"shapes {list(tx.shape)} and {list(tr.shape)}"}
                    if s == "video" and tx.shape == tr.shape and tx.shape[0] == len(krows_v):
                        for g, lo, hi in FRAME_GROUPS:
                            m = (kf >= lo) & (kf <= hi)
                            if int(m.sum()):
                                frames.setdefault(name, {}).setdefault(g, {})[f"{x}_vs_{ref}"] = metrics(tx[m], tr[m])["rel"]
            base = cell.get("bf16_vs_fp32", {}).get("rel")
            for x in ("ours", "fed"):
                mine = cell.get(f"{x}_vs_fp32", {}).get("rel")
                if base and mine is not None:
                    cell[f"{x}_over_bf16"] = mine / base
            if cell:
                rec[s] = cell
        result["points"][name] = rec
        del vals
    # alignment at proj_in: per-row PCC of the kept video rows, by where they sit in the video stream
    align = {}
    nv = (first.doc.get("stream_rows") or {}).get("video")
    krows = (first.doc.get("rows") or {}).get("video")
    if nv and krows and "proj_in" in names:
        k = torch.tensor(krows)
        groups = {"first 1008": k < 1008, "middle": (k >= 1008) & (k < nv - 1008), "last 1008": k >= nv - 1008}
        vals = {t: arm.get("proj_in") for t, arm in arms.items()}
        for x, ref in pairs:
            tx = vals.get(x, {}).get("video") if isinstance(vals.get(x), dict) else None
            tr = vals.get(ref, {}).get("video") if isinstance(vals.get(ref), dict) else None
            if tx is None or tr is None or tx.shape != tr.shape or tx.shape[0] != k.numel():
                continue
            pcc = row_pcc(tx, tr)
            align[f"{x}_vs_{ref}"] = {g: {"rows": int(m.sum()), "min_row_pcc": float(pcc[m].min()), "median_row_pcc": float(pcc[m].median())}
                                      for g, m in groups.items() if int(m.sum())}
    result["alignment_proj_in_video"] = align
    lines = ["# Task 1876: forward 1, per point and stream, on the kept row subset", ""]
    lines += [f"- {t}: {arm.dir}" for t, arm in arms.items()]
    lines += [f"- stream rows {result['stream_rows']}; kept rows {result['kept_rows']}; rel = 100 * |x - ref| / |ref| in % (float64), PCC over the same cells"]
    lines += [f"- NOTE: {n}" for n in notes]
    lines += ["", "## Alignment check at proj_in (per-row PCC of the kept video rows)", "",
              "| pair | rows group | rows | min row PCC | median row PCC |", "| --- | --- | --- | --- | --- |"]
    for pair, groups in align.items():
        for g, v in groups.items():
            lines.append(f"| {pair.replace('_', ' ')} | {g} | {v['rows']} | {v['min_row_pcc']:.6f} | {v['median_row_pcc']:.6f} |")
    fed = "fed" in arms
    for s in STREAMS:
        lines += ["", f"## {s}", "",
                  "| point | ours vs fp32 rel % | PCC | bf16 vs fp32 rel % | PCC | ours vs bf16 rel % | PCC | ours/bf16 ratio |"
                  + (" fed vs fp32 rel % | PCC | fed vs bf16 rel % | PCC | fed/bf16 ratio |" if fed else ""),
                  "| --- | --- | --- | --- | --- | --- | --- | --- |" + (" --- | --- | --- | --- | --- |" if fed else "")]
        for name in order:
            cell = result["points"][name].get(s)
            if not cell:
                continue
            row = [name]
            for key in ("ours_vs_fp32", "bf16_vs_fp32", "ours_vs_bf16"):
                m = cell.get(key, {})
                row += [fmt(m.get("rel")), fmt(m.get("pcc"), 7)]
            row.append(fmt(cell.get("ours_over_bf16"), 3))
            if fed:
                for key in ("fed_vs_fp32", "fed_vs_bf16"):
                    m = cell.get(key, {})
                    row += [fmt(m.get("rel")), fmt(m.get("pcc"), 7)]
                row.append(fmt(cell.get("fed_over_bf16"), 3))
            lines.append("| " + " | ".join(row) + " |")
    result["video_by_frame_group"] = frames
    result["frame_group_rows"] = {g: int(((kf >= lo) & (kf <= hi)).sum()) for g, lo, hi in FRAME_GROUPS}
    shown = [p for p in ("ours_vs_fp32", "bf16_vs_fp32", "ours_vs_bf16", "fed_vs_fp32") if any(p in c for f in frames.values() for c in f.values())]
    for pair in shown:
        lines += ["", f"## video rows by latent frame: {pair.replace('_', ' ')}, rel % (kept rows per group: {result['frame_group_rows']})", "",
                  "| point | " + " | ".join(g for g, _, _ in FRAME_GROUPS) + " |", "| --- |" + " --- |" * len(FRAME_GROUPS)]
        for name in order:
            if name in frames:
                lines.append(f"| {name} | " + " | ".join(fmt(frames[name].get(g, {}).get(pair)) for g, _, _ in FRAME_GROUPS) + " |")
    out = Path(a.out)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"CMPSUB1876 {len(order)} points, arms {list(arms)}; alignment {json.dumps(align)}; notes {notes}; table {out}")


if __name__ == "__main__":
    main()
