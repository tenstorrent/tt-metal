# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Attribute the raw realtime-profiler windows of test_stage_depth_profile.py (5nmd.3.8 investigation tooling).

Each probe file holds one traced replay of one stage: every program's record on every chip. Per program (runtime id),
in dispatch order:
  * label: the op directory of its kernel sources (``.../operations/<op path>/device/kernels/...``);
  * dur_max / dur_min / dur_med: (end - start) / AICLK over the chips. A record's interval starts before the program's
    dispatch wait, and a program overlapped by another in the replay (sub-device work) can end before it starts:
    such records are counted in ``neg`` and left out of the duration statistics;
  * c2c: completion-to-completion time on each chip (this program's end minus the chip's previous record's end), the
    median over chips. It charges each program only its exposed time, so a replay's c2c values sum to its span.

The replay is one capture, so program k of every probe and repeat is the same program; ``--layers`` cuts the sequence
into layers at each program whose label contains ``--layer-marker`` (the first program of each layer).

Usage: analyze_stage_depth_profile.py <raw dir> [--layers N --layer-marker S] [--out <file prefix>]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

_OP_RE = re.compile(r"operations/(.+?)/(?:device|kernels)/")


def label_of(sources: list[str]) -> str:
    ops = []
    for s in sources:
        m = _OP_RE.search(s)
        op = m.group(1) if m else Path(s).parent.name or s
        if op not in ops:
            ops.append(op)
    return "+".join(ops) if ops else "?"


def programs(records: list[dict]) -> list[dict]:
    """One entry per program of a replay, in dispatch (runtime id) order."""
    by_chip = defaultdict(list)
    for r in records:
        by_chip[r["chip_id"]].append(r)
    c2c = {}
    for chip, recs in by_chip.items():
        recs.sort(key=lambda r: r["end"])
        prev = None
        for r in recs:
            if prev is not None:
                c2c[(chip, r["runtime_id"])] = (r["end"] - prev) / r["frequency"]
            prev = r["end"]
    per = defaultdict(list)
    for r in records:
        per[r["runtime_id"]].append(r)
    out = []
    for rid in sorted(per):
        recs = per[rid]
        durs = [(r["end"] - r["start"]) / r["frequency"] for r in recs if r["end"] > r["start"]]
        exposed = [c2c[(r["chip_id"], rid)] for r in recs if (r["chip_id"], rid) in c2c]
        out.append(
            {
                "runtime_id": rid,
                "label": label_of(recs[0]["kernel_sources"]),
                "chips": len(recs),
                "neg": sum(1 for r in recs if r["end"] <= r["start"]),
                "dur_max": max(durs) if durs else float("nan"),
                "dur_min": min(durs) if durs else float("nan"),
                "dur_med": statistics.median(durs) if durs else float("nan"),
                "c2c": statistics.median(exposed) if exposed else float("nan"),
                "mhz": statistics.median(r["frequency"] for r in recs) * 1e3,
            }
        )
    return out


def categories(progs: list[dict], layers: list[int]) -> list[str]:
    """A coarse role per program, from its label and its place in its layer: what the gap readings group by.

    kv_prefix_gather: an all-gather after the layer's last KV-cache write (the prefix KV every chip needs for attention);
    attn_out: the all-to-all after attention (in an overlapped replay its exposed time also covers the attention it
    waits for); moe_*: the MoE block's four programs."""
    out = []
    last_write = {}
    for i, (p, lay) in enumerate(zip(progs, layers)):
        if "update_padded_kv_cache" in p["label"]:
            last_write[lay] = i
    seen_attn = defaultdict(bool)
    for i, (p, lay) in enumerate(zip(progs, layers)):
        lab = p["label"]
        if "moe_block/" in lab:
            cat = "moe_" + lab.split("moe_block/")[1].split("+")[0]
        elif "indexer_score" in lab:
            cat = "indexer_score"
        elif "topk_large_indices" in lab:
            cat = "topk"
        elif "sparse_kv_dispatch" in lab:
            cat = "kv_dispatch"
        elif lab == "transformer/sdpa":
            cat = "sdpa"
            seen_attn[lay] = True
        elif "high_bw_all_gather" in lab and i > last_write.get(lay, 1 << 30):
            cat = "kv_prefix_gather"
        elif "all_to_all_matmul" in lab and seen_attn[lay]:
            cat = "attn_out"
        elif "matmul" in lab or "all_to_all" in lab or "all_gather" in lab:
            cat = "proj_ccl"
        elif "rmsnorm" in lab or "layernorm" in lab:
            cat = "norm"
        else:
            cat = "other"
        out.append(cat)
    return out


def layer_of(progs: list[dict], layers: int, marker: str) -> list[int]:
    """Layer index of each program: a new layer starts at each program labelled with ``marker`` (-1 before the first)."""
    idx, out = -1, []
    for p in progs:
        if marker and marker in p["label"] and idx < layers - 1:
            idx += 1
        out.append(idx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--layer-marker", default="")
    ap.add_argument(
        "--layer-starts",
        default="",
        help="comma-separated program indices where each layer starts; the last one starts the stage tail (staging)",
    )
    ap.add_argument("--first-layer", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="prefix for <prefix>-programs.tsv / -summary.tsv")
    args = ap.parse_args()
    files = sorted(args.raw.glob("*-c[0-9][0-9][0-9]-r[0-9].json"))
    probes = {}
    for f in files:
        d = json.loads(f.read_text())
        progs = programs(d["records"])
        probes[(d["chunk"], d["repeat"])] = {"progs": progs, "wall_s": d["wall_s"], "dropped": d["dropped"]}
    keys = sorted(probes)
    counts = {k: len(v["progs"]) for k, v in probes.items()}
    lines = [f"# {args.raw}", f"# programs per probe: {counts}"]
    if len(set(counts.values())) != 1:
        lines.append("# WARNING: program counts differ between probes; alignment by index is not valid")
    ref = probes[keys[0]]["progs"]
    if args.layer_starts:
        starts = [int(x) for x in args.layer_starts.split(",")]
        layers = [sum(1 for st in starts if st <= i) - 1 for i in range(len(ref))]
        tail = len(starts) - 1
        layers = [9999 - args.first_layer if lay == tail else lay for lay in layers]  # 9999: the stage tail
    elif args.layers:
        layers = layer_of(ref, args.layers, args.layer_marker)
    else:
        layers = [0] * len(ref)
    # per-program table: index, layer, label, then per probe dur_max / c2c
    head = ["idx", "layer", "label"] + [f"c{c}r{r}_{m}" for c, r in keys for m in ("max", "min", "c2c", "neg")]
    rows = ["\t".join(head)]
    for i, p in enumerate(ref):
        row = [str(i), str(args.first_layer + layers[i] if layers[i] >= 0 else -1), p["label"]]
        for k in keys:
            q = probes[k]["progs"][i] if i < len(probes[k]["progs"]) else None
            if q is None or q["label"] != p["label"]:
                row += ["?", "?", "?", "?"]
            else:
                row += [
                    f"{q['dur_max'] / 1e3:.1f}",
                    f"{q['dur_min'] / 1e3:.1f}",
                    f"{q['c2c'] / 1e3:.1f}",
                    str(q["neg"]),
                ]
        rows.append("\t".join(row))
    # summary per probe: span (sum c2c), sum of dur_max, per layer and per (layer, label)
    summ = ["probe\twall_ms\tsum_c2c_ms\tsum_durmax_ms\tsum_durmin_ms\tneg_records\tmhz_med"]
    per_group = defaultdict(lambda: defaultdict(float))
    for k in keys:
        pr = probes[k]["progs"]
        summ.append(
            f"c{k[0]}r{k[1]}\t{probes[k]['wall_s'] * 1e3:.2f}\t{sum(p['c2c'] for p in pr if p['c2c'] == p['c2c']) / 1e6:.3f}\t"
            f"{sum(p['dur_max'] for p in pr if p['dur_max'] == p['dur_max']) / 1e6:.3f}\t"
            f"{sum(p['dur_min'] for p in pr if p['dur_min'] == p['dur_min']) / 1e6:.3f}\t{sum(p['neg'] for p in pr)}\t"
            f"{statistics.median(p['mhz'] for p in pr):.0f}"
        )
        for i, p in enumerate(pr):
            lay = args.first_layer + layers[i] if i < len(layers) and layers[i] >= 0 else -1
            if p["c2c"] == p["c2c"]:
                per_group[(lay, p["label"])][k] += p["c2c"]
    per_layer = defaultdict(lambda: defaultdict(float))
    for (lay, lab), vals in per_group.items():
        for k, v in vals.items():
            per_layer[lay][k] += v
    summ.append("")
    summ.append("layer\t" + "\t".join(f"c{c}r{r}_c2c_ms" for c, r in keys))
    for lay, vals in sorted(per_layer.items()):
        summ.append(f"{lay}\t" + "\t".join(f"{vals.get(k, 0) / 1e6:.3f}" for k in keys))
    cats = categories(ref, [args.first_layer + lay if lay >= 0 else -1 for lay in layers])
    per_cat = defaultdict(lambda: defaultdict(float))
    for k in keys:
        for i, p in enumerate(probes[k]["progs"]):
            lay = args.first_layer + layers[i] if layers[i] >= 0 else -1
            if p["c2c"] == p["c2c"]:
                per_cat[(lay, cats[i])][k] += p["c2c"]
    summ.append("")
    summ.append("layer\tcategory\t" + "\t".join(f"c{c}r{r}_c2c_us" for c, r in keys))
    for (lay, cat), vals in sorted(per_cat.items()):
        summ.append(f"{lay}\t{cat}\t" + "\t".join(f"{vals.get(k, 0) / 1e3:.1f}" for k in keys))
    summ.append("")
    summ.append("layer\tlabel\t" + "\t".join(f"c{c}r{r}_c2c_us" for c, r in keys))
    for (lay, lab), vals in sorted(per_group.items()):
        summ.append(f"{lay}\t{lab}\t" + "\t".join(f"{vals.get(k, 0) / 1e3:.1f}" for k in keys))
    text = "\n".join(lines + summ)
    print(text)
    if args.out:
        Path(f"{args.out}-programs.tsv").write_text("\n".join(rows) + "\n")
        Path(f"{args.out}-summary.tsv").write_text(text + "\n")


if __name__ == "__main__":
    main()
