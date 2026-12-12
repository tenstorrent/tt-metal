#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: trace_phase_share.py KERNELS_JSON --e2e-trace DIR [--report-trace DIR (--ops-report CSV ... |
                            --device-report CSV[.gz] ... [--ops-data CSV[.gz] ...])]
                            --steps N --report-steps M [--load-parts PART=A-B,...] [--null-part PART]
                            [--out kernels.json] [--recon-out FILE]

Second pass over trace_to_kernels.py's output when the ops report (device times) comes from a shorter profiled run
(M denoising steps, device-perf job) than the trace (N steps, e2e job), and both processes also ran a model load and
an untimed warm-up call before the timed call (the Wan perf test does: pipeline construction runs a 2-step warm-up).

Phases of the profiled run come from the ops report rows in runtime-id order: each row is labelled with the model part
of its compute kernels when the report run's own launch hook saw those kernels under exactly one part; unlabelled rows
(no compute kernel, shared kernels, ops outside every part such as the solver) take the label of the previous labelled
row. The timed call is the last run of `text_encoder` rows and everything after it; inside it, `dit` starts at the
first dit-labelled row and `vae` at the first vae-labelled row after that. Everything before is load + warm-up.

For every kernel id (and every op without a compute kernel, for the denominator):
- pre  = launches before the timed call in the profiled run (load + warm-up; the same in both jobs),
- te/dit/vae = launches of each phase of the profiled timed call, with their mean device time per launch,
- timed N-step launches = e2e hook launches - pre; of these, text encoder and VAE launches equal the profiled run's
  (they do not depend on the step count) and the rest are denoising launches,
- device time over the N-step timed call = sum over phases of (mean per launch x launches),
- device_time_share = that / the same sum over every kernel and every op without a compute kernel,
- part = the phase with most device time (the hook's own part wins when the kernel ran in one part only); ops outside
  every part (the solver, pipeline code) land in the phase they run in, i.e. `dit` for the denoising loop; other
  parts a kernel is used by are appended to its evidence.
It rewrites calls (N-step timed call), device_time_share and part, and writes a reconciliation with the raw numbers.

Launches the e2e hook saw outside every part (part null) take a part before any of this: --load-parts maps e2e runtime-id
ranges of the model load (weight conversion runs in shared code outside the part modules) to parts, and --null-part
names the part of the remaining ones (ops of the pipeline and solver code, which run in the denoising loop).
A kernel that is not in the timed call at all (model load only, or the first call only, which the perf test spends on
its warm-up) keeps its e2e launch count as calls, gets device_time_share 0.0 and says so in its evidence.
Without --ops-report only parts are filled; calls stay the e2e hook totals and device_time_share stays null.

Without the ops report (report assembly died, or never ran), the same join runs on what the profiled run wrote before
report assembly: --device-report takes the device profiler's own files, cpp_device_perf_report.csv (one row per
program and device: GLOBAL CALL COUNT, OP NAME, DEVICE KERNEL DURATION [ns]; the C++ post-process appends to it at
every profiler read) or profile_log_device.csv (one row per device marker; device kernel duration = last *-KERNEL zone
end - first *-KERNEL zone start over all cores of the program, in cycles at the CHIP_FREQ of its first line), gzipped
or not. The compute kernels of each runtime id come from --ops-data, tracy's op messages (tracy-csvexport -m -s ";"
output, tracy_ops_data.csv: the same kernel_info the ops report's COMPUTE KERNEL HASH column is built from). Without
--ops-data they come from the report run's own launch hook, which only has the first and last runtime id of each
(op, kernels, shapes) record: a launch then goes to the records of its op whose range covers it, split by their call
counts (approximate; the reconciliation counts the launches that had more than one candidate).
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_to_kernels import DEVICE_ID_BITS, parse_list_cell, read_jsonl  # noqa: E402

PHASES = ("text_encoder", "dit", "vae")


def load_trace(d):
    kl = [r for r in read_jsonl(sorted(glob.glob(os.path.join(d, "kernels-*.jsonl")))) if r.get("ev") == "kernel"]
    ll = [r for r in read_jsonl(sorted(glob.glob(os.path.join(d, "launches-*.jsonl")))) if r.get("ev") == "launch"]
    hash_to_id = {}
    for r in kl:
        hash_to_id.setdefault(r["hash"], set()).add(r["id"])
    return kl, ll, hash_to_id


def ids_of(hashes, hash_to_id):
    out = set()
    for h in hashes:
        out |= hash_to_id.get(h, set())
    return out


def num(x):
    """A launch count: weighted counts (hook-range source) are fractional, the others whole."""
    if isinstance(x, int):
        return x
    return int(x) if float(x).is_integer() else round(x, 1)


def open_text(path):
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")


def to_float(v):
    try:
        return float(v or 0)
    except ValueError:
        return 0.0


# Launch sources. Each returns {runtime id: {"op", "dur" (ns, summed over devices), "rows", "alts"}}, where alts is a
# list of (weight, frozenset of compute kernel hashes) whose weights sum to 1: one entry unless the source cannot tell.


def launches_from_ops_report(paths):
    launches = {}
    for path in paths:
        with open_text(path) as f:
            for row in csv.DictReader(f):
                try:
                    rt = int(float(row.get("GLOBAL CALL COUNT") or 0)) >> DEVICE_ID_BITS
                except ValueError:
                    continue
                L = launches.setdefault(
                    rt, {"op": (row.get("OP CODE") or "").strip(), "dur": 0.0, "rows": 0, "h": set()}
                )
                L["dur"] += to_float(row.get("DEVICE KERNEL DURATION [ns]"))
                L["rows"] += 1
                L["h"] |= set(parse_list_cell(row.get("COMPUTE KERNEL HASH")))
    for L in launches.values():
        L["alts"] = [(1, frozenset(L.pop("h")))]
    return launches


def device_rows(paths):
    """(runtime id, device) -> [op or None, device kernel duration ns] from the device profiler's own files."""
    rows = {}
    for path in paths:
        with open_text(path) as f:
            first = f.readline()
            if first.startswith("ARCH:"):  # profile_log_device.csv
                mhz = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
                span = {}
                for r in csv.DictReader(f, skipinitialspace=True):
                    zone = r.get("zone name") or ""
                    if not zone.endswith("-KERNEL"):
                        continue
                    key = (int(r["run host ID"]) >> DEVICE_ID_BITS, int(r["PCIe slot"]))
                    t = int(r["time[cycles since reset]"])
                    s = span.setdefault(key, [t, t])
                    if r["type"] == "ZONE_START":
                        s[0] = min(s[0], t)
                    else:
                        s[1] = max(s[1], t)
                for key, (lo, hi) in span.items():
                    rows[key] = [None, (hi - lo) * 1000.0 / mhz]
            else:  # cpp_device_perf_report.csv
                for r in csv.DictReader(_chain(first, f)):
                    try:
                        gcc = int(float(r.get("GLOBAL CALL COUNT") or 0))
                    except ValueError:
                        continue
                    key = (gcc >> DEVICE_ID_BITS, int(r.get("DEVICE ID") or gcc & ((1 << DEVICE_ID_BITS) - 1)))
                    rows[key] = [
                        (r.get("OP NAME") or "").strip() or None,
                        to_float(r.get("DEVICE KERNEL DURATION [ns]")),
                    ]
    return rows


def _chain(first, f):
    yield first
    yield from f


def ops_data_kernels(paths):
    """(runtime id, device) -> (op, frozenset of compute kernel hashes) from tracy's op messages."""
    out = {}
    for path in paths:
        cache = {}
        with open_text(path) as f:
            for d in csv.DictReader(f, delimiter=";", quotechar="`"):
                s = d.get("MessageName") or ""
                if "TT_DNN" not in s and "TT_METAL" not in s or "OP" not in s:
                    continue
                head, _, body = s.partition(" ->\n")
                if body:
                    try:
                        j = json.loads(body)
                    except json.JSONDecodeError:  # truncated at tracy's 64 KiB message limit
                        continue
                    info = (
                        j.get("op_code"),
                        frozenset(k["name"] for k in (j.get("kernel_info") or {}).get("compute_kernels", [])),
                    )
                    if "op_hash" in j:
                        cache[(int(j["device_id"]), int(j["op_hash"]))] = info
                    gcc = int(j["global_call_count"])
                else:  # cached op: `TT_DNN_DEVICE_OP: "name", op_hash, device, cache hit, global call count`
                    f5 = head.split(":", 1)[-1].split(",")
                    if len(f5) < 5:
                        continue
                    info = cache.get((int(f5[2]), int(f5[1])))
                    if info is None:
                        continue
                    gcc = int(f5[4])
                out[(gcc >> DEVICE_ID_BITS, gcc & ((1 << DEVICE_ID_BITS) - 1))] = info
    return out


def launches_from_device_report(dev_paths, ops_data_paths, hook_launches, recon):
    rows = device_rows(dev_paths)
    kern = ops_data_kernels(ops_data_paths) if ops_data_paths else {}
    by_rt = defaultdict(set)
    for (rt, _), (op, h) in kern.items():
        by_rt[rt].add((op, h))
    by_op = defaultdict(list)
    for r in hook_launches:
        by_op[r["op"]].append(r)
    launches = {}
    for (rt, dev), (op, dur) in sorted(rows.items()):
        L = launches.setdefault(rt, {"op": op, "dur": 0.0, "rows": 0, "alts": None})
        L["dur"] += dur
        L["rows"] += 1
        if L["alts"] is not None:
            continue
        info = kern.get((rt, dev)) or (next(iter(by_rt[rt])) if by_rt.get(rt) else None)
        if info is not None:
            L["op"] = L["op"] or info[0]
            L["alts"] = [(1, info[1])]
            continue
        if ops_data_paths:
            recon["launches_without_op_message"] = recon.get("launches_without_op_message", 0) + 1
        cands = [
            r
            for r in (by_op.get(L["op"], []) if L["op"] else hook_launches)
            if r["first_runtime_id"] <= rt <= r["last_runtime_id"]
        ]
        if not cands:
            recon["launches_without_hook_record"] = recon.get("launches_without_hook_record", 0) + 1
            L["alts"] = [(1, frozenset())]
            continue
        if len(cands) > 1:
            recon["launches_with_several_hook_records"] = recon.get("launches_with_several_hook_records", 0) + 1
        tot = sum(r["calls"] for r in cands)
        L["alts"] = [(r["calls"] / tot, frozenset(r["kernels"])) for r in cands]
    return launches


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kernels_json")
    ap.add_argument("--e2e-trace", required=True)
    ap.add_argument("--report-trace")
    ap.add_argument("--ops-report", action="append", default=[])
    ap.add_argument("--device-report", action="append", default=[], help="used when there is no --ops-report")
    ap.add_argument("--ops-data", action="append", default=[], help="tracy_ops_data.csv for --device-report")
    ap.add_argument(
        "--load-parts", default="", help="PART=FIRST-LAST runtime ids of the e2e model load, comma-separated"
    )
    ap.add_argument("--null-part", help="part for the other e2e launches outside every part")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--report-steps", type=int, required=True)
    ap.add_argument("--out", default="-")
    ap.add_argument("--recon-out")
    a = ap.parse_args(argv)

    data = json.load(open(a.kernels_json))
    entries = {k["id"]: k for k in data["kernels"]}

    # ---- e2e launches per id (and per op for launches without a known compute kernel), per hook part
    _, e2e_l, e2e_h2i = load_trace(a.e2e_trace)
    e2e_calls = Counter()
    e2e_parts = defaultdict(Counter)
    e2e_first = {}
    load_ranges = []
    for item in filter(None, a.load_parts.split(",")):
        name, _, rng = item.partition("=")
        lo, _, hi = rng.partition("-")
        load_ranges.append((int(lo), int(hi), name.strip()))
    load_end = max((hi for _, hi, _ in load_ranges), default=0)
    load_calls = Counter()
    for r in e2e_l:
        ids = ids_of(r["kernels"], e2e_h2i) & set(entries) if r["kernels"] else set()
        keys = ids or {f"op:{r['op']}"}
        part = r.get("part")
        if part is None:
            part = next((n for lo, hi, n in load_ranges if lo <= r["first_runtime_id"] <= hi), a.null_part)
        for k in keys:
            e2e_calls[k] += r["calls"]
            e2e_parts[k][part] += r["calls"]
            e2e_first[k] = min(e2e_first.get(k, 1 << 62), r["first_runtime_id"])
            if r["last_runtime_id"] <= load_end:
                load_calls[k] += r["calls"]

    if not a.ops_report and not a.device_report:
        for k, e in entries.items():
            hook = {p: n for p, n in e2e_parts[k].items() if p}
            if hook:
                e["part"] = max(hook, key=hook.get)
                others = [p for p in hook if p != e["part"]]
                if others and e.get("evidence"):
                    e["evidence"] += "; also used by " + ", ".join(f"{p} ({hook[p]} launches)" for p in others)
            if load_calls[k] == e2e_calls[k] and e2e_calls[k] and e.get("evidence"):
                e["evidence"] += "; model load only (weight conversion)"
        text = json.dumps(data, indent=1) + "\n"
        (sys.stdout.write(text) if a.out == "-" else open(a.out, "w").write(text))
        return 0

    # ---- profiled run: hook parts per id, then the report rows
    _, rep_l, rep_h2i = load_trace(a.report_trace)
    rep_hook_parts = defaultdict(Counter)
    for r in rep_l:
        for k in ids_of(r["kernels"], rep_h2i):
            rep_hook_parts[k][r.get("part")] += r["calls"]

    recon_src = {}
    if a.ops_report:
        recon_src["launch_source"] = "ops report"
        launches = launches_from_ops_report(a.ops_report)
    else:
        recon_src["launch_source"] = "device report + " + (
            "op messages" if a.ops_data else "launch hook ranges (approximate)"
        )
        launches = launches_from_device_report(a.device_report, a.ops_data, rep_l, recon_src)
    # alts -> [(weight, set of ids)]; a launch without a known compute kernel counts under its op
    for L in launches.values():
        L["keys"] = [(w, ids_of(h, rep_h2i) or {f"op:{L['op']}"}) for w, h in L["alts"]]

    def label(keys):
        parts = set()
        for k in keys:
            ps = {p for p, n in rep_hook_parts.get(k, {}).items() if n and p}
            if len(ps) != 1 or None in rep_hook_parts.get(k, {}):
                return None
            parts |= ps
        return parts.pop() if len(parts) == 1 else None

    rts = sorted(launches)
    labels = []
    cur = None
    for rt in rts:
        lab = label(set().union(*(ks for _, ks in launches[rt]["keys"])))
        if lab is not None:
            cur = lab
        labels.append(cur)

    # timed call: start of the last text_encoder run
    start = None
    for i in range(len(rts) - 1, -1, -1):
        if labels[i] == "text_encoder" and (i == 0 or labels[i - 1] != "text_encoder"):
            start = i
            break
    if start is None:
        raise SystemExit("error: no text_encoder phase found in the ops report")
    dit_i = next((i for i in range(start, len(rts)) if labels[i] == "dit"), None)
    vae_i = next((i for i in range(dit_i or start, len(rts)) if labels[i] == "vae"), None)
    if dit_i is None or vae_i is None:
        raise SystemExit("error: timed call has no dit or no vae phase in the ops report")

    pre = Counter()
    ph_n = defaultdict(Counter)
    ph_d = defaultdict(Counter)
    for i, rt in enumerate(rts):
        L = launches[rt]
        phase = None if i < start else ("text_encoder" if i < dit_i else ("dit" if i < vae_i else "vae"))
        for w, ks in L["keys"]:
            share = w * L["dur"] / len(ks)
            for k in ks:
                if phase is None:
                    pre[k] += w
                else:
                    ph_n[phase][k] += w
                    ph_d[phase][k] += share

    keys = set(e2e_calls) | set(pre) | {k for p in PHASES for k in ph_n[p]}
    recon = {
        "timed_call_first_runtime_id": rts[start],
        "dit_first_runtime_id": rts[dit_i],
        "vae_first_runtime_id": rts[vae_i],
        "report_launches": len(rts),
        "steps": a.steps,
        "report_steps": a.report_steps,
        **recon_src,
        "keys": {},
    }
    time40 = {}
    for k in sorted(keys):
        te_n, vae_n, dit_n = ph_n["text_encoder"][k], ph_n["vae"][k], ph_n["dit"][k]
        timed = e2e_calls[k] - pre[k]
        dit40 = timed - te_n - vae_n
        mean = {p: (ph_d[p][k] / ph_n[p][k] if ph_n[p][k] else None) for p in PHASES}
        if dit40 > 0 and mean["dit"] is None:
            # denoising launches the profiled timed call did not have: take any phase's mean (flagged)
            known = [m for m in mean.values() if m is not None]
            mean["dit"] = sum(known) / len(known) if known else 0.0
        t = {
            "text_encoder": (mean["text_encoder"] or 0.0) * te_n,
            "dit": (mean["dit"] or 0.0) * max(dit40, 0),
            "vae": (mean["vae"] or 0.0) * vae_n,
        }
        time40[k] = t
        expect = dit_n * a.steps / a.report_steps if a.report_steps else None
        recon["keys"][k] = {
            "e2e_hook_calls": e2e_calls[k],
            "pre_timed": pre[k],
            "timed_calls": timed,
            "report": {"text_encoder": te_n, "dit": dit_n, "vae": vae_n},
            "dit_calls_timed": dit40,
            "dit_calls_if_per_step": expect,
            "mean_ns": mean,
            "time_ns": t,
            "e2e_hook_parts": {str(p): n for p, n in e2e_parts[k].items()},
        }
    total = sum(sum(t.values()) for t in time40.values())
    recon["total_device_ns_timed"] = total
    for k, e in entries.items():
        t = time40.get(k, {p: 0.0 for p in PHASES})
        r = recon["keys"].get(k, {})
        e["calls"] = max(round(r.get("timed_calls", 0)), 0)
        e["device_time_share"] = round(sum(t.values()) / total, 6) if total else None
        if e["calls"] == 0:
            # not in the timed call: model load only, or the first call only (the perf test's warm-up)
            e["calls"] = e2e_calls[k]
            e["device_time_share"] = 0.0
            where = (
                "model load only (weight conversion)"
                if load_calls[k] == e2e_calls[k]
                else ("first pipeline call only (the warm-up; cached for later calls)")
            )
            if e.get("evidence"):
                e["evidence"] += f"; not in the timed call: {where}, calls = e2e launches"
        hook = {p: n for p, n in e2e_parts[k].items() if p and n}
        if len(hook) == 1 and None not in e2e_parts[k]:
            e["part"] = next(iter(hook))
        elif sum(t.values()) > 0:
            e["part"] = max(PHASES, key=lambda p: t[p])
        elif hook:
            e["part"] = max(hook, key=hook.get)
        r["part_chosen"] = e["part"]
        r["part_times"] = t
        # A kernel id is one entry (the id is what the factory computes), so a kernel used by several parts keeps
        # the part with most device time and names the others in its evidence.
        n_by = {
            "text_encoder": r.get("report", {}).get("text_encoder", 0),
            "vae": r.get("report", {}).get("vae", 0),
            "dit": max(r.get("dit_calls_timed", 0), 0),
        }
        others = [p for p in PHASES if p != e["part"] and n_by[p] > 0]
        if others and e.get("evidence"):
            e["evidence"] = (
                e["evidence"]
                + "; also used by "
                + ", ".join(
                    f"{p} ({num(n_by[p])} calls, {t[p] / total if total else 0:.2e} of device time)" for p in others
                )
            )
    data["kernels"] = sorted(entries.values(), key=lambda e: (-(e["device_time_share"] or 0), -e["calls"], e["id"]))
    text = json.dumps(data, indent=1) + "\n"
    if a.out == "-":
        sys.stdout.write(text)
    else:
        open(a.out, "w").write(text)
    if a.recon_out:
        open(a.recon_out, "w").write(json.dumps(recon, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
