# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The program config and device time of each serving-decode matmul of tt/matmul_configs.py in a profiled model run
(bench.py --profile under Tracy, eager or traced): which config the real decode path ran, and how long it took there.

The matmuls are found in the Tracy ops report by their weight (in1) shape per chip and dtype, [batch, k, n] and
weight_dtype of DECODE_MATMULS (the router's bf16 weight and the attention k / v bf8_b weights have one shape), with one
tile row of activations (in0). Each match is grouped by the program config the op ran (from its ATTRIBUTES:
the config the call passed, or the one the default program resolved to), its input / output memory and output dtype,
so a run where calls of one matmul got different programs shows one row per program. Per group:
- calls: ops in the group, per chip (every chip runs every MoE / attention layer);
- kernel us: device kernel time per call, median over all chips and calls; the median and the slowest of the per-chip
  medians (a 32-chip profile that takes the slowest chip per op reads higher than a one-chip sweep);
- whether the program is the DECODE_CONFIGS one (grid and in0_block_w), for the DECODE_CONFIGS matmuls.

By default only the ops between the `QWEN38_PROFILE_BEGIN decode` / `QWEN38_PROFILE_END decode` signposts count (the
profiled decode step); --all-ops takes every op of the report (the warm-up steps too, e.g. when a traced replay's ops
are not between the signposts).

  python models/demos/qwen38_flash_next/perf/analyze_decode_matmuls.py <ops_perf_results.csv | report dir> \
      [--profile-json <bench out>/profile.json] [--all-ops] [--out report.md]
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL, ops_csv
from models.demos.qwen38_flash_next.tt.matmul_configs import DECODE_CONFIGS, DECODE_MATMULS, TILE

PHASE_BEGIN, PHASE_END = "QWEN38_PROFILE_BEGIN decode", "QWEN38_PROFILE_END decode"
MATMUL_OP = "Matmul"
# The m = 8 sweep entries have the weights of their m = 32 namesakes: one name per weight shape.
SWEEP_ONLY_SUFFIX = "_m8"
TRACE_ID = "METAL TRACE ID"
_PROGRAM = re.compile(r"'program_config': '(\w+)\(([^)]*)\)")
_FIELD = re.compile(r"(\w+)=([^;]*)")


def weight_shapes():
    """{(batch, k, n, weight dtype name): matmul name} of DECODE_MATMULS (one name per weight shape and dtype)."""
    shapes = {}
    for name, mm in DECODE_MATMULS.items():
        if not name.endswith(SWEEP_ONLY_SUFFIX):
            shapes.setdefault((mm.batch, mm.k, mm.n, mm.weight_dtype.name), name)
    return shapes


def _logical(value):
    """'32[8]' (padded[logical]) or '32' -> the logical size."""
    text = str(value)
    inner = re.search(r"\[(\d+)\]", text)
    return int(inner.group(1) if inner else float(text))


def _padded(value):
    return int(float(str(value).split("[")[0]))


def program(attributes):
    """(kind, {field: value}) of the op's program_config attribute, or ("none", {}) without one."""
    match = _PROGRAM.search(str(attributes))
    if match is None:
        return "none", {}
    return match.group(1), dict(_FIELD.findall(match.group(2)))


def describe(kind, fields):
    """'1D 8x5 in0_block_w 10' style, from the attribute's kind and fields (grid printed as '8-5')."""
    short = {
        "MatmulMultiCoreReuseMultiCast1DProgramConfig": "1D",
        "MatmulMultiCoreReuseMultiCastProgramConfig": "2D",
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig": "DRAM-sharded",
    }.get(kind, kind)
    grid = fields.get("compute_with_storage_grid_size", "").replace("-", "x")
    block = fields.get("in0_block_w")
    return " ".join(part for part in (short, grid, f"in0_block_w {block}" if block else "") if part)


def expected(name):
    """The DECODE_CONFIGS program of matmul name, as describe() prints it, or None (not a DECODE_CONFIGS matmul)."""
    if name not in DECODE_CONFIGS:
        return None
    (cols, rows), block = DECODE_CONFIGS[name]
    return f"1D {cols}x{rows} in0_block_w {block}"


def decode_ops(df, all_ops=False):
    """The op rows of the profiled decode step (between the decode phase signposts), or every op row with all_ops."""
    is_signpost = df["OP TYPE"] == "signpost"
    if all_ops:
        return df[~is_signpost]
    inside, keep = False, []
    for i, (code, signpost) in enumerate(zip(df["OP CODE"], is_signpost)):
        if signpost:
            name = str(code).strip().strip("`").strip()
            if name == PHASE_BEGIN:
                inside = True
            elif name == PHASE_END:
                inside = False
        elif inside:
            keep.append(i)
    return df.iloc[keep]


def decode_matmuls(df):
    """Matmul rows with one tile row of activations whose weight is a DECODE_MATMULS shape and dtype, with columns name,
    program, expected, in_memory, out_memory, out_dtype, device, kernel_us, traced."""
    shapes = weight_shapes()
    rows = []
    matmuls = df[df["OP CODE"].astype(str).str.contains(MATMUL_OP)].copy()
    matmuls[KERNEL] = pd.to_numeric(matmuls[KERNEL], errors="coerce").fillna(0.0)
    has_trace_column = TRACE_ID in matmuls.columns
    for _, op in matmuls.iterrows():
        if _padded(op["INPUT_0_Y_PAD[LOGICAL]"]) != TILE:
            continue
        key = (_logical(op["INPUT_1_Z_PAD[LOGICAL]"]), _logical(op["INPUT_1_Y_PAD[LOGICAL]"]))
        key += (_logical(op["INPUT_1_X_PAD[LOGICAL]"]), str(op["INPUT_1_DATATYPE"]))
        name = shapes.get(key)
        if name is None:
            continue
        kind, fields = program(op["ATTRIBUTES"])
        rows.append(
            {
                "name": name,
                "program": describe(kind, fields),
                "expected": expected(name),
                "in_memory": str(op["INPUT_0_MEMORY"]).split("_", 2)[-1],  # DEV_0_L1_INTERLEAVED -> L1_INTERLEAVED
                "out_memory": str(op["OUTPUT_0_MEMORY"]).split("_", 2)[-1],
                "out_dtype": str(op["OUTPUT_0_DATATYPE"]),
                "device": op["DEVICE ID"],
                "kernel_us": float(op[KERNEL]) / 1e3,
                "traced": has_trace_column and pd.notna(op[TRACE_ID]) and str(op[TRACE_ID]).strip() != "",
            }
        )
    return pd.DataFrame(rows)


def summarize(matmuls):
    """One row per (matmul, program, placement, output dtype): see the module docstring."""
    keys = ["name", "program", "in_memory", "out_memory", "out_dtype"]
    out = []
    for key, group in matmuls.groupby(keys, sort=True):
        per_chip = group.groupby("device")["kernel_us"].median()
        name = key[0]
        exp = expected(name)
        out.append(
            {
                **dict(zip(keys, key)),
                "chips": int(per_chip.size),
                "calls_per_chip": int(group.groupby("device").size().max()),
                "median_us": float(group["kernel_us"].median()),
                "chip_median_us": float(per_chip.median()),
                "slowest_chip_us": float(per_chip.max()),
                "traced_calls": int(group["traced"].sum()),
                "is_decode_config": "n/a" if exp is None else ("yes" if key[1] == exp else f"no (expected {exp})"),
            }
        )
    return out


def markdown(summary, meta=None):
    lines = []
    if meta:
        active = meta.get("active_config", {})
        lines.append(
            f"batch {meta.get('batch')}, trace {meta.get('trace')}, layers {meta.get('n_layers')}, "
            f"decode_matmul_configs={active.get('decode_matmul_configs')}, moe_decode_l1={active.get('moe_decode_l1')}, "
            f"moe_decode_glue={active.get('moe_decode_glue')}, layout={active.get('layout')}"
        )
        for call, chosen in sorted(meta.get("decode_matmul_selected", {}).items()):
            lines.append(f"- selected at {call}: {chosen}")
        lines.append("")
    lines += [
        "| matmul | program | DECODE_CONFIGS | in | out | dtype | chips | calls/chip | median us | chip median us "
        "| slowest chip us | traced calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['name']} | {r['program']} | {r['is_decode_config']} | {r['in_memory']} | {r['out_memory']} | "
            f"{r['out_dtype']} | {r['chips']} | {r['calls_per_chip']} | {r['median_us']:.1f} | "
            f"{r['chip_median_us']:.1f} | {r['slowest_chip_us']:.1f} | {r['traced_calls']} |"
        )
    if not summary:
        lines.append("| (no decode matmul found: try --all-ops) |  |  |  |  |  |  |  |  |  |  |  |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", help="the Tracy report directory or its ops_perf_results_*.csv")
    p.add_argument("--profile-json", type=Path, help="bench.py --profile's profile.json (batch, switches, selections)")
    p.add_argument("--all-ops", action="store_true", help="every op of the report, not only the profiled decode step")
    p.add_argument("--out", type=Path, help="also write the report to this markdown file")
    a = p.parse_args(argv)
    df = pd.read_csv(ops_csv(a.run), low_memory=False)
    summary = summarize(decode_matmuls(decode_ops(df, a.all_ops)))
    meta = json.loads(a.profile_json.read_text()) if a.profile_json else None
    md = markdown(summary, meta)
    print(md)
    if a.out:
        a.out.write_text(md)


if __name__ == "__main__":
    main()
