# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7 CENSUS, pure host side (no ttnn import): program naming, op-type / family classification, name-to-program alignment, in-trace slot times, aggregation and the markdown report.

A row = one device program of one decode step, as ``census.py --mode eager`` records it (the step run eagerly, the device profiler read after every segment: one HC read, one mixer, one MoE ... so
every program is attributed to its segment; names come from a ttnn graph capture of the same segment, generic_op programs by their kernel directory):

    dict(B, stage ('A' | 'P' | 'B'), seg, layer (-1 = outside the layers), kind ('gdn' | 'qsa' | ''), sub, idx, name, kernel_ns, fw_ns, start_ns, end_ns, cores)

``census.py --mode replay`` (TT_METAL_TRACE_PROFILER=1) replays every stage trace once under the profiler: the programs of one replay in trace order with start / end; ``attach_slots`` adds to the eager rows
``slot_ns`` (start of the next program - start of this one: the time the program holds the device in the trace, launch floor and gap included) and ``gap_ns`` (idle before the program).
"""

from __future__ import annotations

import re
from collections import defaultdict

FLOOR_US = 5.3  # stock program floor (b6 brief: 5.2-5.4 us launch-to-launch of a trivial program in a trace)
SMALL_US = 8.0  # a program whose kernel is this short or shorter is launch-floor bound

KIND_BLOCK = {"gdn": "GDN", "qsa": "QSA"}
SUB_BLOCK = {
    "hc_read_attn": "HC read",
    "hc_read_mlp": "HC read",
    "hc_write_attn": "HC write",
    "hc_write_mlp": "HC write",
    "moe": "MoE",
    "embed": "embedding",
    "ple": "PLE",
    "head_logits": "head tail",
    "tail": "head tail",
    "gather": "head tail",
    "resolve": "head tail",
    "copy": "head tail",
}

# cross-cutting families: small ops are pulled out of the blocks they sit in (the lever list of the fusion brief names them as items of their own)
SMALL_FAMILIES = {
    "typecast": "typecasts",
    "norm": "norms",
    "eltwise": "adds / muls (eltwise)",
    "unary": "unary / activations",
    "layout": "layout / data movement",
}
FAMILY_ORDER = [
    "GDN", "QSA", "MoE experts", "MoE other", "router", "HC read", "HC write", "norms", "adds / muls (eltwise)", "unary / activations",
    "typecasts", "layout / data movement", "PLE", "embedding", "head tail", "reduce / softmax", "ccl", "other",
]  # fmt: skip


def _tokens(name: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", name.lower())) - {""}


def clean_name(raw: str) -> str:
    n = raw
    for p in (
        "ttnn::prim::",
        "ttnn::experimental::prim::",
        "ttnn::experimental::",
        "ttnn::",
        "tt::tt_metal::operation::",
    ):
        if n.startswith(p):
            n = n[len(p) :]
            break
    return n


def kernel_label(sources) -> str:
    """``generic:<dir>`` of a generic_op program from the paths of its kernels (the package directory above ``kernels/``: ``.../gdn_step/kernels/reader.cpp`` -> ``generic:gdn_step``)."""
    for s in sources:
        s = str(s)
        if "\n" in s or len(s) > 400:
            continue  # inline kernel source
        parts = [p for p in re.split(r"[\\/]", s) if p]
        if "kernels" in parts:
            i = len(parts) - 1 - parts[::-1].index("kernels")
            if i >= 1:
                return f"generic:{parts[i - 1]}"
        if parts:
            return f"generic:{parts[-1].rsplit('.', 1)[0]}"
    return "generic:?"


def op_type(name: str) -> str:
    """Coarse op type of a (cleaned) program name."""
    n, tok = name.lower(), _tokens(name)
    if n.startswith("generic:"):
        return "custom"
    if "typecast" in n:
        return "typecast"
    if "norm" in n:
        return "norm"
    if "matmul" in n or "linear" in n:
        return "matmul"
    if "embedding" in n:
        return "embedding"
    if tok & {"topk", "sort", "argmax", "argmin"} or "top_k" in n:
        return "topk"
    if any(k in n for k in ("all_reduce", "all_gather", "reduce_scatter", "ccl")):
        return "ccl"
    if "softmax" in n or "reduce" in tok or tok & {"sum", "mean", "max", "min"}:
        return "reduce"
    if "binary" in n or "ternary" in n or tok & {"add", "sub", "mul", "multiply", "div", "where", "eltwise"}:
        return "eltwise"
    if "unary" in n or tok & {
        "exp",
        "silu",
        "sigmoid",
        "softplus",
        "gelu",
        "relu",
        "rsqrt",
        "recip",
        "neg",
        "abs",
        "sqrt",
        "log",
    }:
        return "unary"
    if any(
        k in n
        for k in (
            "tilize", "to_layout", "slice", "concat", "permute", "copy", "transpose", "move", "interleaved_to_sharded", "sharded_to_interleaved",
            "reshard", "repeat", "clone", "fill", "paged", "scatter", "gather", "pad", "reshape", "view",
        )
    ):  # fmt: skip
        return "layout"
    return "other"


def block_of(row: dict) -> str:
    sub = row.get("sub", "")
    if sub == "mixer":
        return KIND_BLOCK.get(row.get("kind", ""), "mixer")
    return SUB_BLOCK.get(sub, sub or "other")


def family_of(block: str, name: str) -> str:
    n, ot = name.lower(), op_type(name)
    if block in ("embedding", "PLE", "head tail"):
        return block
    if "moe_front" in n or "router" in n or ot == "topk":
        return "router"
    if block == "MoE" and ("expert" in n or "moe_compute" in n):
        return "MoE experts"
    if ot in SMALL_FAMILIES:
        return SMALL_FAMILIES[ot]
    if ot == "reduce":
        return "reduce / softmax"
    if ot == "ccl":
        return "ccl"
    if block == "MoE":
        return "MoE other"
    return block if block in ("GDN", "QSA", "HC read", "HC write") else "other"


def name_programs(prim_names: list[str], generic_labels: list[str]) -> list[str]:
    """Cleaned names of the programs of a segment from its graph-capture primitives; the k-th generic_op primitive takes the k-th recorded kernel label."""
    out, k = [], 0
    for raw in prim_names:
        if "generic_op" in raw.lower() or "genericop" in raw.lower():
            out.append(generic_labels[k] if k < len(generic_labels) else "generic:?")
            k += 1
        else:
            out.append(clean_name(raw))
    return out


def align(names: list[str], n_programs: int) -> tuple[list[str], bool]:
    """Names for ``n_programs`` profiler programs: in order; ``ok`` False when the counts differ (the surplus is dropped / the missing ones are '?', the segment is reported)."""
    if len(names) == n_programs:
        return list(names), True
    return (list(names[:n_programs]) + ["?"] * max(0, n_programs - len(names))), False


def make_rows(B: int, stage: str, seg: dict, progs: list[dict], names: list[str]) -> tuple[list[dict], bool]:
    """Census rows of one segment: ``seg`` = dict(label, layer, kind, sub); ``progs`` = profiler programs in dispatch order (dict(kernel_ns, fw_ns, start_ns, end_ns, cores))."""
    names, ok = align(names, len(progs))
    rows = []
    for i, (p, nm) in enumerate(zip(progs, names)):
        r = dict(
            B=B,
            stage=stage,
            seg=seg["label"],
            layer=seg.get("layer", -1),
            kind=seg.get("kind", ""),
            sub=seg.get("sub", ""),
            idx=i,
            name=nm,
            aligned=ok,
        )
        r.update({k: p.get(k) for k in ("kernel_ns", "fw_ns", "start_ns", "end_ns", "cores")})
        r["block"] = block_of(r)
        r["optype"] = op_type(nm)
        r["family"] = family_of(r["block"], nm)
        rows.append(r)
    return rows, ok


def replay_slots(progs: list[dict]) -> list[dict]:
    """``slot_ns`` / ``gap_ns`` of every program of one replay (trace order).  Timestamps are converted with the ratio of the programs' own durations to their (end - start): the unit of
    ``start_timestamp`` is not assumed."""
    span = sum(max(p["end_ns"] - p["start_ns"], 0) for p in progs)
    dur = sum(p["kernel_ns"] for p in progs)
    scale = dur / span if span > 0 else 1.0
    out = []
    for i, p in enumerate(progs):
        nxt = progs[i + 1]["start_ns"] if i + 1 < len(progs) else p["end_ns"]
        prev_end = progs[i - 1]["end_ns"] if i else p["start_ns"]
        out.append(
            dict(
                slot_ns=max(nxt - p["start_ns"], 0) * scale,
                gap_ns=max(p["start_ns"] - prev_end, 0) * scale,
                trace_kernel_ns=p["kernel_ns"],
            )
        )
    return out


def attach_slots(rows: list[dict], replay: dict[str, list[dict]]) -> dict:
    """Adds ``slot_ns`` / ``gap_ns`` / ``trace_kernel_ns`` to the rows of every stage whose replay has as many programs as the eager rows; returns {stage: (eager, replay, attached)}."""
    status = {}
    for st, progs in replay.items():
        mine = [r for r in rows if r["stage"] == st]
        ok = len(mine) == len(progs) and bool(progs)
        status[st] = (len(mine), len(progs), ok)
        if ok:
            for r, s in zip(mine, replay_slots(progs)):
                r.update(s)
    return status


def rank_us(r: dict) -> float:
    """What a program costs the step: its in-trace slot when the replay profile is attached, else its kernel time or the launch floor, whichever is larger."""
    if r.get("slot_ns") is not None:
        return r["slot_ns"] / 1e3
    return max((r.get("kernel_ns") or 0) / 1e3, FLOOR_US)


def aggregate(rows: list[dict], key) -> list[dict]:
    out: dict = {}
    for r in rows:
        k = key(r)
        a = out.setdefault(
            k, dict(key=k, programs=0, kernel_us=0.0, floor_adj_us=0.0, slot_us=0.0, slotted=0, gap_us=0.0, small=0)
        )
        ku = (r.get("kernel_ns") or 0) / 1e3
        a["programs"] += 1
        a["kernel_us"] += ku
        a["floor_adj_us"] += max(ku, FLOOR_US)
        a["small"] += ku <= SMALL_US
        if r.get("slot_ns") is not None:
            a["slot_us"] += r["slot_ns"] / 1e3
            a["gap_us"] += (r.get("gap_ns") or 0) / 1e3
            a["slotted"] += 1
    for a in out.values():
        a["rank_us"] = a["slot_us"] if a["slotted"] == a["programs"] else a["floor_adj_us"]
        a["floor_us"] = a["programs"] * FLOOR_US
    return sorted(out.values(), key=lambda a: -a["rank_us"])


def layer_kind_table(rows: list[dict]) -> dict:
    """Per layer kind: layers, programs / kernel us / rank us per layer, per sub-block (mean over the layers of the kind)."""
    kinds: dict = defaultdict(lambda: dict(layers=set(), sub=defaultdict(lambda: [0, 0.0, 0.0])))
    for r in rows:
        if r["layer"] < 0:
            continue
        k = kinds[r["kind"]]
        k["layers"].add(r["layer"])
        s = k["sub"][r["sub"]]
        s[0] += 1
        s[1] += (r.get("kernel_ns") or 0) / 1e3
        s[2] += rank_us(r)
    out = {}
    for kind, k in kinds.items():
        n = len(k["layers"])
        out[kind] = dict(
            layers=n,
            per_layer={
                sub: dict(programs=round(v[0] / n, 2), kernel_us=round(v[1] / n, 2), rank_us=round(v[2] / n, 2))
                for sub, v in k["sub"].items()
            },
        )
        tot = [
            sum(v["programs"] for v in out[kind]["per_layer"].values()),
            sum(v["kernel_us"] for v in out[kind]["per_layer"].values()),
            sum(v["rank_us"] for v in out[kind]["per_layer"].values()),
        ]
        out[kind]["total_per_layer"] = dict(
            programs=round(tot[0], 2), kernel_us=round(tot[1], 2), rank_us=round(tot[2], 2)
        )
    return out


def step_summary(rows: list[dict], timing: dict | None = None, host: dict | None = None) -> dict:
    n = len(rows)
    ks = sum((r.get("kernel_ns") or 0) for r in rows) / 1e3
    out = dict(
        programs=n,
        kernel_us=round(ks, 1),
        floor_us=round(n * FLOOR_US, 1),
        floor_adj_us=round(sum(max((r.get("kernel_ns") or 0) / 1e3, FLOOR_US) for r in rows), 1),
        small_programs=sum((r.get("kernel_ns") or 0) / 1e3 <= SMALL_US for r in rows),
        by_stage={st: sum(1 for r in rows if r["stage"] == st) for st in sorted({r["stage"] for r in rows})},
    )
    slotted = [r for r in rows if r.get("slot_ns") is not None]
    if slotted:
        out["slot_us_attached"] = round(sum(r["slot_ns"] for r in slotted) / 1e3, 1)
        out["slotted_programs"] = len(slotted)
        out["gap_us_attached"] = round(sum(r.get("gap_ns") or 0 for r in slotted) / 1e3, 1)
    if timing:
        out["timing"] = timing
        rt = timing.get("replay_only_median_us")
        if rt:
            out["trace_minus_kernel_us"] = round(rt - ks, 1)
            out["trace_overhead_per_program_us"] = round((rt - ks) / max(n, 1), 2)
    if host:
        out["host_feed"] = host
    return out


def _fmt_rows(table: list[dict], limit: int | None = None, name="key") -> list[str]:
    lines = [
        f"| {name} | programs | kernel us | floor-adj us | in-trace us | idle before us | rank us | programs x {FLOOR_US} us | <= {SMALL_US:g} us |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in table[:limit]:
        slot = f"{a['slot_us']:.1f}" if a["slotted"] == a["programs"] else "-"
        gap = f"{a['gap_us']:.1f}" if a["slotted"] == a["programs"] else "-"
        k = a["key"] if isinstance(a["key"], str) else " / ".join(map(str, a["key"]))
        lines.append(
            f"| {k} | {a['programs']} | {a['kernel_us']:.1f} | {a['floor_adj_us']:.1f} | {slot} | {gap} | {a['rank_us']:.1f} | {a['floor_us']:.1f} | {a['small']} |"
        )
    return lines


def render_md(sets: dict[int, dict], floor_us: float = FLOOR_US) -> str:
    """``sets[B]`` = dict(rows, timing (replay-only etc., optional), host (host-feed copies, optional), mismatch (segments whose names did not align), slots (attach_slots status))."""
    out = ["# CENSUS: programs per decode step (one chip slice, plain decode)", ""]
    out.append(
        f"Method: the step runs eagerly with the device profiler read after every segment (HC read / mixer / HC write / MoE per layer, embedding, PLE, head tail), so each program is attributed to its "
        f"segment; names from a graph capture of the segment (generic_op programs: kernel directory).  `kernel us` = DEVICE KERNEL DURATION.  `floor-adj us` = sum of max(kernel, {floor_us} us).  "
        f"`in-trace us` / `idle before us` = start-to-start slot / gap of the program in a profiled TRACE replay (TT_METAL_TRACE_PROFILER=1; '-' = no replay profile for that group).  "
        f"`rank us` = in-trace us when attached, else floor-adj us.  `programs x {floor_us} us` = what the group costs if every program only paid the launch floor."
    )
    for B in sorted(sets):
        s = sets[B]
        rows = s["rows"]
        sm = step_summary(rows, s.get("timing"), s.get("host"))
        out += ["", f"## B = {B}", "", "```json", _json(sm), "```"]
        if s.get("slots"):
            out.append(
                "replay profile vs eager programs per stage (eager, replay, attached): "
                + ", ".join(f"{k}: {v}" for k, v in s["slots"].items())
            )
        if s.get("mismatch"):
            out.append(
                f"segments whose graph-capture names did not match the profiler program count (names unreliable there): {len(s['mismatch'])}: "
                + ", ".join(s["mismatch"][:12])
            )
        out += ["", f"### B = {B}: families ranked by us (the lever list)", ""]
        fam = aggregate(rows, lambda r: r["family"])
        out += _fmt_rows(fam, name="family")
        host = s.get("host")
        if host:
            out.append(
                f"| host-feed copies (no program: H2D writes of the step's feeds) | {host.get('copies')} copies | {host.get('bytes', 0) / 1e3:.0f} KB | host enqueue {host.get('host_us', 0):.0f} us |"
            )
        out += ["", f"### B = {B}: blocks (who owns the programs)", ""]
        out += _fmt_rows(aggregate(rows, lambda r: r["block"]), name="block")
        out += ["", f"### B = {B}: op types", ""]
        out += _fmt_rows(aggregate(rows, lambda r: r["optype"]), name="op type")
        out += ["", f"### B = {B}: per layer kind (mean over the layers of the kind)", ""]
        out += [
            "| layer kind | layers | programs / layer | kernel us / layer | rank us / layer | sub-block: programs, kernel us, rank us |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for kind, k in layer_kind_table(rows).items():
            subs = "; ".join(
                f"{sub}: {v['programs']:g}, {v['kernel_us']:g}, {v['rank_us']:g}" for sub, v in k["per_layer"].items()
            )
            t = k["total_per_layer"]
            out.append(
                f"| {kind or '-'} | {k['layers']} | {t['programs']:g} | {t['kernel_us']:g} | {t['rank_us']:g} | {subs} |"
            )
        out += ["", f"### B = {B}: top 40 programs by (family, name), ranked", ""]
        out += _fmt_rows(aggregate(rows, lambda r: (r["family"], r["name"])), limit=40, name="family / program")
        out += ["", f"### B = {B}: stages", ""]
        out += _fmt_rows(aggregate(rows, lambda r: r["stage"]), name="stage")
    return "\n".join(out) + "\n"


def _json(d) -> str:
    import json

    return json.dumps(d, indent=1, default=str)
