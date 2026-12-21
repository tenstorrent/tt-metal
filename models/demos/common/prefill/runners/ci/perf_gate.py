# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import argparse
import json
import math
import os
import sys

METRICS = {
    "throughput_tok_s": ("TPS", "tok/s", ",.0f", True),
    "ttfs_ms": ("TTFS", "ms", ",.2f", False),
    "ttft_s": ("TTFT", "s", ",.2f", False),
    "chunk_time_ms": ("CHUNK TIME", "ms", ",.0f", False),
}


def fail(msg):
    """Print a gate failure; under GitHub Actions also annotate it so log summaries see it."""
    print(msg, file=sys.stderr)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        escaped = msg.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title=Prefill perf gate::{escaped}")


def fail_deterministic(msg):
    """fail() for a verdict a re-run of the same commit would repeat; also tells CI auto-retry to skip it."""
    fail(msg)
    try:
        from models.common.ci_failure import record_deterministic_failure
    except ImportError:  # run outside the repo's PYTHONPATH; only the auto-retry skip is lost
        return
    record_deterministic_failure(msg)


def power_class():
    """This host's power class: 14kw, 8kw, or unknown when tt-smi cannot report the TDP (no tt-smi here,
    or it timed out). An unreadable TDP is not evidence of a low-power host."""
    try:
        from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import get_tdp_limit_max

        tdp = get_tdp_limit_max()
    except Exception as e:
        tdp = f"unreadable ({type(e).__name__})"
    cls = "unknown" if not isinstance(tdp, int) else "14kw" if tdp >= 130 else "8kw"
    print(f"perf baseline: TDP_LIMIT_MAX={tdp} -> {cls} (14kw needs >= 130 W)", file=sys.stderr)
    return cls


def probe_tokens(label):
    """Tokens a probe label stands for ("@5k" -> 5 * 1024, "@1M" -> 1048576, "@123" -> 123); -1 if unparsable."""
    scale = {"k": 1024, "M": 1048576}.get(label[-1:], 1)
    try:
        return int(label[1 : -1 if scale > 1 else None]) * scale
    except ValueError:
        return -1


class GateError(Exception):
    """The leg is baselined but cannot be gated on this host."""


def lookup(table, model, config, cls):
    """[(probe label, {metric: (expected, margin)})] for this model/config/power class, or None when the
    leg has no baseline. Raises GateError when it has one but not for this host's power class.

    An entry either names one "probe" (the deepest) with its metrics flat under the power class, or keys
    the power class by probe label to gate every probe. A per-entry "margin" {label: {metric: margin}}
    overrides the table-wide per-metric margin at that probe."""
    entry = table["baselines"].get(model, {}).get(config)
    if entry is None:
        return None
    cls = cls or power_class()
    classes = ", ".join(sorted(k for k in entry if k in ("8kw", "14kw")))
    if cls == "unknown":
        raise GateError(
            f"{model} {config} is baselined on {classes} but this host's power class could not be determined "
            "(TDP unreadable: tt-smi missing or timed out)"
        )
    if cls not in entry:
        # Baselined, just not for this power class: the leg ran on the wrong pool (an sc1 perf leg on an
        # 8kw host), so fail rather than pass ungated.
        raise GateError(
            f"{model} {config} is baselined on {classes} only but this host is {cls}; "
            "the runner is misrouted or mislabeled"
        )
    by_probe = {entry["probe"]: entry[cls]} if "probe" in entry else entry[cls]
    margins = entry.get("margin", {})
    print(f"perf baseline: {model} {config} on {cls}: {by_probe}", file=sys.stderr)
    return [
        (label, {m: (v, {**table["margin"], **margins.get(label, {})}[m]) for m, v in metrics.items()})
        for label, metrics in by_probe.items()
    ]


def check(rec, path, label, metric, expected, margin):
    """Gate one metric at one probe. Returns (ok, job-summary table row)."""
    name, unit, fmt, higher_is_better = METRICS[metric]
    value = (rec.get(metric) or {}).get(label)
    lo, hi = expected * (1 - margin), expected * (1 + margin)
    band = f"{expected:{fmt}} +/- {margin * 100:g}% [{lo:{fmt}}, {hi:{fmt}}]"
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        fail(f"{name} GATE FAIL: {path} has no finite {metric} at {label}: {value!r}")
        return False, [label, f"{name} ({unit})", "missing", band, "FAIL"]
    print(f"{name} GATE {label}: {value:{fmt}} {unit} vs {band}")
    if value < lo or value > hi:
        faster = (value > hi) == higher_is_better
        hint = "; faster than the baseline, update the configured baseline in this change" if faster else ""
        fail_deterministic(f"{name} GATE FAIL: {value:{fmt}} outside [{lo:{fmt}}, {hi:{fmt}}]{hint}")
        return False, [label, f"{name} ({unit})", f"{value:{fmt}}", band, "FAIL (faster)" if faster else "FAIL"]
    print(f"{name} GATE PASS")
    return True, [label, f"{name} ({unit})", f"{value:{fmt}}", band, "PASS"]


def publish_verdicts(perf_json, rows, about=""):
    """Write the gate table to PREFILL_SUMMARIES/perf/<run>_gate.md, which CI adds to the job summary. `about` names
    what ran and the baseline it is held to, above the table."""
    root = os.environ.get("PREFILL_SUMMARIES")
    if not root or not rows:
        return
    run = os.path.splitext(os.path.basename(perf_json))[0]
    table = [about, ""] if about else []
    table += ["| probe | metric | measured | expected | verdict |", "|---|---|---|---|---|"]
    table += ["| " + " | ".join(row) + " |" for row in rows]
    try:
        out = os.path.join(root, "perf")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{run}_gate.md"), "w") as fh:
            fh.write(f"### perf gate -- {run}\n\n" + "\n".join(table) + "\n")
    except OSError as exc:
        print(f"perf gate summary not persisted ({exc})", file=sys.stderr)


def report_unbaselined(rec, args):
    """Fail a leg that must be gated but has no baseline, listing every probe it measured (in the log and the job
    summary) so the baseline can be taken from this run."""
    index = rec.get("chunk_index") or {}
    metrics = {m: spec for m, spec in METRICS.items() if isinstance(rec.get(m), dict)}
    labels = sorted({label for metric in metrics for label in rec[metric]}, key=lambda k: index.get(k, -1))
    rows = []
    for label in labels:
        for metric, (name, unit, fmt, _) in metrics.items():
            value = (rec.get(metric) or {}).get(label)
            if isinstance(value, (int, float)) and math.isfinite(value):
                print(f"{name} {label}: {value:{fmt}} {unit} (no baseline)")
                rows.append([label, f"{name} ({unit})", f"{value:{fmt}}", "-", "FAIL (no baseline)"])
    about = f"no baseline {args.model}/{args.config}" + (f" on the {args.power} power class" if args.power else "")
    publish_verdicts(args.perf_json, rows, f"run: {rec['setup']}; {about}" if rec.get("setup") else about)
    fail_deterministic(
        f"PERF GATE FAIL: {args.model} {args.config} has no baseline in perf_baselines.json; "
        "add one from the measurements above"
    )
    return 1


def require_prompt(rec, labels, chunks, baselines):
    """Require full retirement, all requested rates and first chunk completion, even during calibration."""

    def positive(v):
        return type(v) in (int, float) and math.isfinite(v) and v > 0

    if rec.get("expected_chunks") != chunks or rec.get("num_chunks") != chunks:
        raise GateError(f"expected {chunks} retired chunks, got {rec.get('num_chunks')}")
    probes = rec.get("throughput_tok_s")
    if not isinstance(probes, dict) or set(probes) != set(labels) or not all(map(positive, probes.values())):
        raise GateError(f"expected finite positive throughput at {labels}, got {probes}")
    if not positive(rec.get("ttfs_ms")):
        raise GateError("missing or invalid first chunk completion (ttfs_ms)")
    # TTFS measures submission to the first full retirement. It is independent of TTFT.
    rec["ttfs_ms"] = {labels[0]: rec["ttfs_ms"]}
    if baselines is not None:
        # As in GLM-5.3 SC1, gate throughput at every probe. Other metrics depend
        # on the run's completion granularity and are optional in the table.
        targets = dict(baselines)
        for label in labels:
            if "throughput_tok_s" not in targets.get(label, {}):
                raise GateError(f"missing baseline for throughput_tok_s at {label}")
        for label, metrics in baselines:
            for metric, (expected, margin) in metrics.items():
                if not positive(expected) or not positive(margin) or margin >= 1:
                    raise GateError(f"invalid baseline for {metric} at {label}")


def main():
    parser = argparse.ArgumentParser(description="Gate a prefill run's perf JSON against its baseline.")
    parser.add_argument("perf_json", nargs="?")
    parser.add_argument("--print-power", action="store_true", help="print this host's power class and exit")
    parser.add_argument("--table", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--power", default="", choices=["", "8kw", "14kw"], help="skip the tt-smi TDP probe")
    parser.add_argument("--expected-tps", default="", help="explicit tok/s target; overrides the table")
    parser.add_argument(
        "--margin", default="", help="margin for --expected-tps (default 0.15); the table carries its own"
    )
    parser.add_argument("--require", default="0", help="1 fails the run if nothing was measured")
    parser.add_argument(
        "--require-baseline", default="0", help="1 fails the run if the leg has no baseline, after reporting it"
    )
    parser.add_argument("--prompt-probes", nargs="+", help="ordered throughput labels, also require TTFS at the first")
    parser.add_argument("--prompt-chunks", type=int, help="required prompt length in chunks for --prompt-probes")
    args = parser.parse_args()
    if args.print_power:
        print(power_class())
        return 0

    baselines = None
    if args.expected_tps:
        baselines = [(None, {"throughput_tok_s": (float(args.expected_tps), float(args.margin or 0.15))})]
    elif args.table and os.path.isfile(args.table):
        with open(args.table) as f:
            table = json.load(f)
        try:
            baselines = lookup(table, args.model, args.config, args.power)
        except GateError as e:
            fail(f"PERF GATE FAIL: {e}")
            publish_verdicts(args.perf_json, [["-", "-", "-", "-", f"FAIL: {e}"]])
            return 1
    if not args.prompt_probes and baselines is None and args.require != "1" and args.require_baseline != "1":
        return 0

    try:
        with open(args.perf_json) as f:
            rec = json.load(f)
    except Exception as e:
        fail(f"TPS GATE FAIL: no perf metrics at {args.perf_json}: {type(e).__name__}: {e}")
        return 1

    if args.prompt_probes:
        if not args.prompt_chunks:
            parser.error("--prompt-probes requires --prompt-chunks")
        try:
            require_prompt(rec, args.prompt_probes, args.prompt_chunks, baselines)
        except GateError as e:
            fail(f"PERF GATE FAIL: {e}")
            return 1
    probes, index = rec.get("throughput_tok_s") or {}, rec.get("chunk_index") or {}
    label = max(probes, key=lambda k: index.get(k, -1), default=None)
    if label is None:
        fail(f"TPS GATE FAIL: {args.perf_json} has no throughput probes; the run measured nothing")
        return 1

    if baselines is None:
        # No baseline's deepest probe to check depth against: the whole request must have retired, or a run cut short
        # would report a shallow rate and pass.
        expected, measured = rec.get("expected_chunks", 0), rec.get("num_chunks", 0)
        if expected and measured < expected:
            fail(f"TPS GATE FAIL: {measured} of the request's {expected} chunks retired; the run did not finish")
            return 1
        if args.require_baseline == "1":
            return report_unbaselined(rec, args)
        print(f"TPS: {probes[label]:,.0f} tok/s {label} (no PREFILL_EXPECTED_TPS set -- reporting, not gating)")
        return 0

    gated = [probe for probe, _ in baselines if probe is not None]
    if gated and label not in gated:
        msg = f"TPS GATE FAIL: baseline covers {', '.join(gated)} but the deepest probe is {label}"
        if probe_tokens(label) > max(map(probe_tokens, gated)):
            fail_deterministic(f"{msg}; the context length changed, so re-measure and update perf_baselines.json")
        else:
            # Shallower than the baseline: as likely a lost deep sample as a shorter context, so retryable.
            fail(f"{msg}; the deeper probes were not measured or the context length shrank")
        return 1

    results = [
        check(rec, args.perf_json, probe or label, metric, expected, margin)
        for probe, baseline in baselines
        for metric, (expected, margin) in baseline.items()
    ]
    if args.expected_tps:
        held_to = "explicit PREFILL_EXPECTED_TPS"
    else:
        held_to = f"baseline {args.model}/{args.config}" + (f" on the {args.power} power class" if args.power else "")
    about = f"run: {rec['setup']}; {held_to}" if rec.get("setup") else held_to
    publish_verdicts(args.perf_json, [row for _, row in results], about)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
