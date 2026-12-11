#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: trace_to_kernels.py TRACE_DIR [--ops-report CSV ...] [--report-trace DIR ...] [--model-config YAML] [--evidence PATH]
                           [--out kernels.json] [--reconcile-out FILE] [--include-llk2]
       trace_to_kernels.py --parts-env YAML      # print the TT_LLK2_TRACE_PARTS value for a model config

Turns the LLK 2.0 trace hook's logs (TT_LLK2_TRACE_DIR: kernels-<pid>.jsonl from the compile hook, launches-<pid>.jsonl
from the launch hook) and, optionally, a tracy ops report (ops_perf_results*.csv, run with --no-op-info-cache) into
a kernels.json as docs/contracts.md describes, and prints a reconciliation table: per kernel, the programs the
compile hook saw, the launches the launch hook counted and the launches the ops report has.

- id: <op>_<kernel stem>_<8 hex>, computed by the C++ hook (tt-metalium/experimental/llk2_switch.hpp kernel_id), so
  a factory can compute the same id from its 1.0 ComputeConfig.
- calls: launches from the launch hook; without launch logs, distinct runtime ids in the ops report.
- shapes: per-device input/output tensors per distinct call ({"inputs": [...], "outputs": [...], "calls": n}), from
  the launch hook, else from the ops report.
- The ops report joins on COMPUTE KERNEL HASH. The device profiler changes the JIT hash dirs, so when the report
  comes from another run than TRACE_DIR, run that tracy run with TT_LLK2_TRACE_DIR too and pass it as --report-trace.
- device_time_share: needs an ops report. Each row's DEVICE KERNEL DURATION is split evenly over the row's compute
  kernels; a kernel's share is (mean duration per launch x calls) over the same sum for every op of the run (ops
  without compute kernels included). Without an ops report it is null.
- part: from TT_LLK2_PART (set by the llk2_trace_parts pytest plugin) when the hook saw one; if several, the part
  with most calls. Else null, for the orchestrator to fill.
- 2.0 kernels (under tt_metal/tt-llk/llk2/kernels/) are left out unless --include-llk2, and runtime kernels under
  tt_metal/impl/ (the dispatch subordinate on the TRISCs) unless --include-runtime.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

LLK2_DIR = "tt_metal/tt-llk/llk2/kernels/"
RUNTIME_DIR = "tt_metal/impl/"  # runtime kernels on the TRISCs (dispatch subordinate): not op kernels
DEVICE_ID_BITS = 10  # tt_metal/impl/profiler/tt_metal_profiler.cpp EncodePerDeviceProgramID


def read_jsonl(paths):
    out = []
    for p in paths:
        with open(p) as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"warning: {p}:{n}: bad JSON line skipped ({e})", file=sys.stderr)
    return out


def parse_list_cell(cell):
    """COMPUTE KERNEL HASH / SOURCE cells: a Python list repr, or a single value."""
    cell = (cell or "").strip()
    if not cell:
        return []
    if cell.startswith("["):
        try:
            v = ast.literal_eval(cell)
            return [str(x) for x in v]
        except (ValueError, SyntaxError):
            return [x.strip(" '\"") for x in cell.strip("[]").split(",") if x.strip(" '\"")]
    return [x for x in cell.replace(";", " ").split() if x]


def report_tensors(row, prefix):
    out = []
    for i in range(16):
        x = row.get(f"{prefix}_{i}_X_PAD[LOGICAL]")
        if x is None or str(x).strip() == "":
            break

        def logical(v):
            v = str(v)
            return v.split("[")[1].rstrip("]") if "[" in v else v

        dims = [logical(row.get(f"{prefix}_{i}_{d}_PAD[LOGICAL]", "1")) for d in "WZYX"]
        desc = "x".join(dims)
        for k in ("DATATYPE", "LAYOUT", "MEMORY"):
            v = row.get(f"{prefix}_{i}_{k}")
            if v:
                desc += f":{v}"
        out.append(desc)
    return out


def parts_env(model_yaml):
    import yaml

    cfg = yaml.safe_load(Path(model_yaml).read_text())
    return ";".join(f"{p['name']}={','.join(p['paths'])}" for p in cfg.get("parts", []))


def build(trace_dir, reports, include_llk2=False, evidence=None, include_runtime=False, report_traces=()):
    kfiles = sorted(glob.glob(os.path.join(trace_dir, "kernels-*.jsonl")))
    lfiles = sorted(glob.glob(os.path.join(trace_dir, "launches-*.jsonl")))
    if not kfiles:
        raise SystemExit(f"error: no kernels-*.jsonl in {trace_dir} (was TT_LLK2_TRACE_DIR set?)")
    klines = [r for r in read_jsonl(kfiles) if r.get("ev") == "kernel"]
    llines = [r for r in read_jsonl(lfiles) if r.get("ev") == "launch"]
    llines_present = bool(llines)

    runtime_skipped = set()
    full = {}  # hash -> full record
    for r in klines:
        if not r.get("ref") and r["hash"] not in full:
            full[r["hash"]] = r
    by_hash_op = {}  # (hash, op) -> id
    by_rt = defaultdict(set)  # runtime id -> ids
    entries = {}
    programs = Counter()
    for r in klines:
        f = full.get(r["hash"])
        if f is None:
            print(f"warning: no full record for {r['hash']}", file=sys.stderr)
            continue
        if f.get("llk2") and not include_llk2:
            continue
        if f["source"].startswith(RUNTIME_DIR) and not include_runtime:
            runtime_skipped.add(f["source"])
            continue
        kid = r["id"]
        by_hash_op[(r["hash"], r.get("op"))] = kid
        by_rt[r["runtime_id"]].add(kid)
        programs[kid] += 1
        e = entries.get(kid)
        if e is None:
            e = entries[kid] = {
                "id": kid,
                "op": r.get("op") or "unknown",
                "part": None,
                "source": f["source"],
                "defines": f.get("defines", {}),
                "compile_args": f.get("compile_args", []),
                "named_compile_args": f.get("named_compile_args", {}),
                "math_fidelity": f.get("math_fidelity"),
                "fp32_dest_acc_en": f.get("fp32_dest_acc_en"),
                "dst_full_sync_en": f.get("dst_full_sync_en"),
                "math_approx_mode": f.get("math_approx_mode"),
                "unpack_to_dest_mode": f.get("unpack_to_dest_mode", "Default"),
                "formats": [],
                "shapes": [],
                "calls": 0,
                "device_time_share": None,
                "found_by": "trace",
                "evidence": evidence,
                "_hashes": set(),
                "_parts": Counter(),
                "_shape_calls": Counter(),
                "_devices": set(),
            }
        if r["hash"] not in e["_hashes"]:
            e["_hashes"].add(r["hash"])
            if f.get("formats") not in e["formats"]:
                e["formats"].append(f.get("formats"))
        e["_devices"].add(r.get("device_id"))
        if r.get("part") and not llines_present:
            e["_parts"][r["part"]] += 1  # without launch logs, parts are weighted by programs

    # The JIT hash dir depends on the build env, which the device profiler changes: an ops report from a tracy run
    # joins on the hash dirs that run's own hook logged (same ids, other hashes).
    for d in report_traces:
        for r in read_jsonl(sorted(glob.glob(os.path.join(d, "kernels-*.jsonl")))):
            if r.get("ev") == "kernel" and r["id"] in entries:
                by_hash_op.setdefault((r["hash"], r.get("op")), r["id"])

    def ids_for(hashes, op):
        out = []
        for h in hashes:
            kid = by_hash_op.get((h, op))
            if kid is None:
                cands = {v for (hh, _), v in by_hash_op.items() if hh == h}
                kid = next(iter(cands)) if len(cands) == 1 else None
            if kid is not None:
                out.append(kid)
        return out

    # ---- launches (launch hook)
    hook_calls = Counter()
    hook_op_calls = Counter()
    hook_other_calls = Counter()  # launches with no traced compute kernel, per op
    hook_launches = 0
    unmatched_launch_kernels = Counter()
    for r in llines:
        hook_launches += r["calls"]
        hook_op_calls[r["op"]] += r["calls"]
        ids = ids_for(r["kernels"], r["op"])
        if not ids:
            hook_other_calls[r["op"]] += r["calls"]
        for h in r["kernels"]:
            f = full.get(h, {})
            if ids_for([h], r["op"]) or f.get("llk2") or f.get("source", "").startswith(RUNTIME_DIR):
                continue
            unmatched_launch_kernels[h] += r["calls"]
        for kid in set(ids):
            e = entries[kid]
            hook_calls[kid] += r["calls"]
            e["_shape_calls"][json.dumps({"inputs": r["inputs"], "outputs": r["outputs"]})] += r["calls"]
            if r.get("part"):
                e["_parts"][r["part"]] += r["calls"]

    # ---- ops report(s)
    rep_rt = defaultdict(set)  # id -> runtime ids
    rep_rows = Counter()
    rep_dur = Counter()  # id -> ns
    rep_op_dur = Counter()  # op code -> ns (all rows)
    rep_op_rt = defaultdict(set)
    rep_shape_calls = defaultdict(Counter)
    rep_unmatched = Counter()
    rep_other_dur = Counter()  # op code -> ns of rows without a traced compute kernel
    rep_other_rt = defaultdict(set)
    rep_rows_total = 0
    for path in reports:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    gcc = int(float(row.get("GLOBAL CALL COUNT") or 0))
                except ValueError:
                    continue
                rep_rows_total += 1
                rt = gcc >> DEVICE_ID_BITS
                op = (row.get("OP CODE") or "").strip()
                try:
                    dur = float(row.get("DEVICE KERNEL DURATION [ns]") or 0)
                except ValueError:
                    dur = 0.0
                rep_op_dur[op] += dur
                rep_op_rt[op].add(rt)
                hashes = parse_list_cell(row.get("COMPUTE KERNEL HASH"))
                ids = ids_for(hashes, op)
                if not ids and not hashes:
                    # Kernel info dropped (64 KiB message limit): the programs the hook saw compile for this runtime
                    # id (only meaningful when the report and TRACE_DIR come from the same run).
                    ids = sorted(by_rt.get(rt, ()))
                if not ids:
                    if parse_list_cell(row.get("COMPUTE KERNEL SOURCE")):
                        rep_unmatched[op] += 1
                    rep_other_dur[op] += dur
                    rep_other_rt[op].add(rt)
                    continue
                share = dur / len(set(ids))
                for kid in set(ids):
                    rep_rt[kid].add(rt)
                    rep_rows[kid] += 1
                    rep_dur[kid] += share
                    shape = json.dumps(
                        {"inputs": report_tensors(row, "INPUT"), "outputs": report_tensors(row, "OUTPUT")}
                    )
                    rep_shape_calls[kid][shape] += 1

    # ---- fill
    have_launches = bool(llines)
    for kid, e in entries.items():
        e["calls"] = hook_calls[kid] if have_launches else len(rep_rt[kid])
        shapes = e["_shape_calls"] if have_launches else rep_shape_calls[kid]
        e["shapes"] = [dict(json.loads(s), calls=n) for s, n in sorted(shapes.items(), key=lambda kv: -kv[1])]
        if e["_parts"]:
            e["part"] = e["_parts"].most_common(1)[0][0]
    if reports:
        weight = {}
        for kid, e in entries.items():
            if rep_rt[kid]:
                mean = rep_dur[kid] / len(rep_rt[kid])
                weight[kid] = mean * (e["calls"] if have_launches else len(rep_rt[kid]))
            else:
                weight[kid] = 0.0
        # Device time of launches without a traced compute kernel (data movement, CCL): mean per launch x calls.
        other = 0.0
        for op, dur in rep_other_dur.items():
            n = len(rep_other_rt[op])
            calls = hook_other_calls.get(op, n) if have_launches else n
            other += (dur / n) * calls if n else 0.0
        total = sum(weight.values()) + other
        for kid, e in entries.items():
            e["device_time_share"] = round(weight[kid] / total, 6) if total > 0 else None

    rows = []
    for kid, e in sorted(entries.items()):
        rows.append(
            {
                "id": kid,
                "op": e["op"],
                "programs_compiled": programs[kid],
                "hook_calls": hook_calls[kid] if have_launches else None,
                "report_calls": len(rep_rt[kid]) if reports else None,
                "report_rows": rep_rows[kid] if reports else None,
                "devices": sorted(d for d in e["_devices"] if d is not None),
            }
        )
    recon = {
        "kernel_files": kfiles,
        "launch_files": lfiles,
        "reports": list(reports),
        "kernels": rows,
        "hook_launches": hook_launches if have_launches else None,
        "report_rows": rep_rows_total if reports else None,
        "report_launches": len({rt for s in rep_op_rt.values() for rt in s}) if reports else None,
        "hook_op_calls": dict(hook_op_calls),
        "report_op_calls": {op: len(s) for op, s in rep_op_rt.items()},
        "unmatched_launch_kernels": dict(unmatched_launch_kernels),
        "unmatched_report_rows": dict(rep_unmatched),
        "runtime_kernels_skipped": sorted(runtime_skipped),
    }
    ok = True
    if have_launches and reports:
        for r in rows:
            if r["hook_calls"] != r["report_calls"]:
                ok = False
        for op in set(hook_op_calls) | set(recon["report_op_calls"]):
            if hook_op_calls.get(op, 0) != recon["report_op_calls"].get(op, 0):
                ok = False
    if unmatched_launch_kernels or rep_unmatched:
        ok = False
    recon["reconciled"] = ok if (have_launches and reports) else None

    kernels = []
    for kid in sorted(entries, key=lambda k: (-(entries[k]["device_time_share"] or 0), -entries[k]["calls"], k)):
        e = {k: v for k, v in entries[kid].items() if not k.startswith("_")}
        if len(e["formats"]) == 1:
            e["formats"] = e["formats"][0]
        kernels.append(e)
    return {"kernels": kernels}, recon


def print_recon(recon, out=sys.stdout):
    print("Reconciliation: kernels seen by the hooks vs. the ops report", file=out)
    hdr = f"{'id':<60} {'programs':>8} {'hook':>8} {'report':>8} {'rows':>6}  devices"
    print(hdr, file=out)
    print("-" * len(hdr), file=out)

    def s(v):
        return "-" if v is None else str(v)

    for r in recon["kernels"]:
        flag = ""
        if r["hook_calls"] is not None and r["report_calls"] is not None and r["hook_calls"] != r["report_calls"]:
            flag = "  MISMATCH"
        print(
            f"{r['id']:<60} {r['programs_compiled']:>8} {s(r['hook_calls']):>8} {s(r['report_calls']):>8} "
            f"{s(r['report_rows']):>6}  {','.join(map(str, r['devices']))}{flag}",
            file=out,
        )
    print(
        f"launches: hook {s(recon['hook_launches'])}, ops report {s(recon['report_launches'])} "
        f"({s(recon['report_rows'])} per-device rows)",
        file=out,
    )
    ops = sorted(set(recon["hook_op_calls"]) | set(recon["report_op_calls"]))
    if ops:
        print(f"{'op':<50} {'hook':>8} {'report':>8}", file=out)
        for op in ops:
            h, r = recon["hook_op_calls"].get(op), recon["report_op_calls"].get(op)
            flag = (
                "  MISMATCH"
                if (recon["report_launches"] is not None and recon["hook_launches"] is not None and h != r)
                else ""
            )
            print(f"{op:<50} {s(h):>8} {s(r):>8}{flag}", file=out)
    if recon["unmatched_launch_kernels"]:
        print(f"launch kernels with no compile record: {recon['unmatched_launch_kernels']}", file=out)
    if recon["unmatched_report_rows"]:
        print(f"ops report rows with compute kernels not matched: {recon['unmatched_report_rows']}", file=out)
    if recon.get("runtime_kernels_skipped"):
        print(f"runtime kernels left out (not op kernels): {recon['runtime_kernels_skipped']}", file=out)
    print(f"RECONCILED: {'-' if recon['reconciled'] is None else ('yes' if recon['reconciled'] else 'NO')}", file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("trace_dir", nargs="?")
    ap.add_argument("--ops-report", action="append", default=[], help="ops_perf_results*.csv (repeatable)")
    ap.add_argument(
        "--report-trace",
        action="append",
        default=[],
        help="TT_LLK2_TRACE_DIR of the tracy run that wrote the ops report, when it is not TRACE_DIR (repeatable)",
    )
    ap.add_argument("--model-config", help="model config YAML (only checks that every traced part is one of its parts)")
    ap.add_argument("--evidence", help="evidence path or run URL to put in every entry")
    ap.add_argument("--out", default="-", help="kernels.json path (default stdout)")
    ap.add_argument("--reconcile-out", help="write the reconciliation as JSON here")
    ap.add_argument("--include-llk2", action="store_true", help="keep kernels under tt_metal/tt-llk/llk2/kernels/")
    ap.add_argument("--include-runtime", action="store_true", help="keep runtime kernels under tt_metal/impl/")
    ap.add_argument("--parts-env", metavar="YAML", help="print TT_LLK2_TRACE_PARTS for a model config and exit")
    a = ap.parse_args(argv)
    if a.parts_env:
        print(parts_env(a.parts_env))
        return 0
    if not a.trace_dir:
        ap.error("TRACE_DIR is required")
    data, recon = build(a.trace_dir, a.ops_report, a.include_llk2, a.evidence, a.include_runtime, a.report_trace)
    if a.model_config:
        import yaml

        names = {p["name"] for p in yaml.safe_load(Path(a.model_config).read_text()).get("parts", [])}
        bad = {k["part"] for k in data["kernels"] if k["part"] is not None and k["part"] not in names}
        if bad:
            print(f"warning: parts not in the model config: {sorted(bad)}", file=sys.stderr)
    text = json.dumps(data, indent=1)
    if a.out == "-":
        print(text)
    else:
        Path(a.out).write_text(text + "\n")
    print_recon(recon, out=sys.stderr if a.out == "-" else sys.stdout)
    if a.reconcile_out:
        Path(a.reconcile_out).write_text(json.dumps(recon, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
