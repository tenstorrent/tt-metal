# SPDX-License-Identifier: Apache-2.0
"""Rebuild the comparison of served runs from their frozen job folders."""

import argparse
from pathlib import Path

from .eval.common import interval
from .eval.common import score as task_score
from .serving.analyze import analyze, benchmark, lines, read
from .serving.review import review
from .serving.scan import scan


def breakdown(raw, audited):
    levels = raw["by_difficulty"]
    if not levels or levels.keys() != audited["by_difficulty"].keys():
        raise ValueError("Missing or different difficulty levels")
    for result in (raw, audited):
        for field in ("n", "correct"):
            if sum(r[field] for r in result["by_difficulty"].values()) != result["overall"][field]:
                raise ValueError(f"Difficulty counts disagree on {field}")
    for level, original in levels.items():
        score = audited["by_difficulty"][level]
        n = score["n"]
        if not (n == original["n"] and n > 0 and 0 <= score["correct"] <= original["correct"] <= n):
            raise ValueError(f"Inconsistent audit for {level}")
        for grade in (score, original):
            low, high = grade["wilson_95"]
            if not 0 <= low <= grade["rate"] == grade["correct"] / n <= high <= 1:
                raise ValueError(f"Invalid confidence interval for {level}")
        yield level, original, score


def device_table(jobs):
    """Resolve controls explicitly to avoid counting the two sides of a marker comparison."""
    logs = []
    for job in jobs:
        control = job / "unmarked"
        logs.append((control if control.is_dir() else job) / "output.log")
    return benchmark(logs) if logs else {}


def gpqa_details(rows, manifest, summary):
    """Disjoint miss classes, with every capped answer retained in the score."""
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(manifest["task_ids"]):
        raise ValueError("GPQA tasks differ from the manifest")
    cap = manifest["max_tokens"]
    groups = {"All": []}
    for row in rows:
        if row["domain"] == "All" or not row["domain"]:
            raise ValueError("Expected a GPQA domain")
        if row["correct"] != (row["prediction"] == row["gold"] and row["error"] is None):
            raise ValueError("GPQA answer and recorded score disagree")
        n = (row["usage"] or {}).get("completion_tokens", 0)
        length = row["finish_reason"] == "length"
        if not 0 <= n <= cap or (row["error"] is None and length and n != cap):
            raise ValueError("GPQA length disagrees with the configured output budget")
        miss = None
        if not row["correct"]:
            if row["error"] is not None:
                miss = "request"
            elif length:
                miss = "length"
            elif row["prediction"] is None:
                miss = "format"
            else:
                miss = "choice"
        result = dict(correct=row["correct"], output=n, length=length, miss=miss)
        groups["All"].append(result)
        groups.setdefault(row["domain"], []).append(result)
    if any(value != summary[field] for field, value in task_score(rows).items()):
        raise ValueError("GPQA task scores disagree with summary")
    if sum(r["output"] for r in groups["All"]) != summary["output_tokens"]:
        raise ValueError("GPQA usage disagrees with summary")
    for domain, group in sorted(groups.items()):
        yield dict(
            domain=domain,
            cap=cap,
            grade=interval(group, "correct"),
            output=sum(r["output"] for r in group),
            limited=sum(r["length"] for r in group),
            spent=sum(r["output"] for r in group if r["length"]),
            misses=[sum(r["miss"] == name for r in group) for name in ("length", "format", "choice", "request")],
        )


def measurements(root, table=None):
    report = analyze(root, table or {})
    task = report["task"]
    data = read(root / task / "summary.json")
    if not data or not report["complete_metrics"]:
        raise ValueError(f"{root} has no complete score or timing")
    swe = task.startswith("swe")
    if swe:
        detail = review(root)
        if detail["awaiting_audit"] or not data.get("audited"):
            raise ValueError(f"{root} has unresolved fetched-fix audits")
        flags = detail["scan"]
        score = data["audited"]["overall"]
        original = data["raw"]["overall"]
        if original["n"] != score["n"]:
            raise ValueError("Mismatched audited and raw workloads")
        serving = detail["aggregate"]["vllm"]
        rate = serving["decode_tps"]["mean"]
        ttft = serving["ttft_s"]["mean"]
        verification = report["verification_s"]
        if verification is None or read(root / task / "verify_timing.json")["returncode"]:
            raise ValueError(f"{root} verifier did not complete")
    else:
        flags = scan(root)
        score = original = data["overall"]
        rate = data["mean_user_output_tokens_per_s_after_first"]
        ttft = data["mean_ttft_s"]
        verification = None
    if flags["missing_tasks"] or flags["missing_captures"]:
        raise ValueError(f"Incomplete reply log for {root}")
    values = report["buckets"].values()
    steps = sum(b["steps"] for b in values)
    host = sum(b["host"] for b in values)
    if not 0 <= host <= steps or steps == 0:
        raise ValueError("Invalid sampler counts")
    return dict(
        name=root.name,
        task=task,
        calls=flags["captures"],
        score=score,
        original=original,
        levels=list(breakdown(data["raw"], data["audited"]) if swe else breakdown(data, data)),
        ttft=ttft,
        rate=rate,
        host=host,
        steps=steps,
        verify=verification,
        flags=flags["flag_counts"],
        report=report,
        domains=[]
        if swe
        else list(gpqa_details(list(lines(root / task / "tasks.jsonl")), read(root / task / "manifest.json"), data)),
    )


def render(items):
    yield "| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for row in items:
        r = row["report"]
        low, high = row["score"]["wilson_95"]
        grade = row["score"]
        verify = "included" if row["verify"] is None else f"{row['verify']:.2f}"
        yield (
            f"| {row['task']} {row['name']} | {row['original']['correct']}/{grade['n']} | {grade['correct']}/{grade['n']} "
            f"| {low:.2%}–{high:.2%} | {r['wall_s']:.2f} | {verify} | {r['output']} | {row['ttft']:.3f} "
            f"| {row['rate']:.2f} | {r['aggregate_tokens_s']:.2f} | {row['host']}/{row['steps']} ({row['host']/row['steps']:.2%}) |"
        )
    yield ""
    yield "Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings."
    yield ""
    yield "| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for row in items:
        for level, original, audited in row["levels"]:
            line = f"| {row['task']} {row['name']} | {level} |"
            for grade in (original, audited):
                low, high = grade["wilson_95"]
                line += f" {grade['correct']}/{grade['n']} | {low:.2%}–{high:.2%} |"
            yield line + " — |"
    yield ""
    if any(row["domains"] for row in items):
        yield "| GPQA run | Domain | Score | 95% Wilson | Cap | Hit cap | Output | At cap | Misses by cause |"
        yield "|---|---|---:|---:|---:|---:|---:|---:|---|"
        for row in items:
            for d in row["domains"]:
                grade = d["grade"]
                lo, hi = grade["wilson_95"]
                counts = " / ".join(map(str, d["misses"]))
                yield (
                    f"| {row['task']} {row['name']} | {d['domain']} | {grade['correct']}/{grade['n']} | {lo:.2%}–{hi:.2%} | "
                    f"{d['cap']} | {d['limited']} | {d['output']} | {d['spent']} | {counts} |"
                )
        yield ""
        yield (
            "At cap counts all tokens from length-limited responses. Misses list capped replies, "
            "other unparsed answers, wrong letters and request errors in that order. "
            "Request errors take precedence. All responses remain in the denominator."
        )
        yield ""
    yield "No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md)."
    yield ""
    yield "| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |"
    yield "|---|---:|---:|---:|---:|---:|---:|---|"
    for row in items:
        r = row["report"]
        flags = ", ".join(f"{k} × {v}" for k, v in sorted(row["flags"].items())) or "None"
        yield (
            f"| {row['task']} {row['name']} | {r['workers']} | {r['prompt']} | {r['cached_prompt_tokens']} "
            f"| {r['excess_prefill_tokens']} | {r['preemptions']:.0f} | {r['http']['wall_without_http_s']:.2f} | {flags} |"
        )

    yield ""
    yield "| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for row in items:
        r = row["report"]
        b = r["benchmark"]
        matched = b["matched_steps"]
        steady = sum(c.get("steady_steps", 0) for c in r["buckets"].values())
        intervals = r["intervals_s"]
        prefill = intervals.get("prefill_to_next", 0)
        fraction = prefill / sum(intervals.values())
        per_call = r["cached_prompt_tokens"] / row["calls"]
        times = " | ".join(
            f"{b[k]:.4f}" if matched else "—"
            for k in ("matched_step_ms", "estimated_device_step_ms", "estimated_gap_ms")
        )
        yield (
            f"| {row['task']} {row['name']} | {row['calls']} | {per_call:.1f} | {r['prefill']['call_s']:.2f} "
            f"| {r['prefill_call_wall_fraction']:.2%} | {fraction:.2%} | {matched}/{steady} | {times} |"
        )
    yield ""
    yield (
        "Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. "
        "The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. "
        "The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded."
    )

    hardware = [(row, row["report"].get("hardware")) for row in items]
    if any(h for _, h in hardware):
        yield ""
        yield "| Run | Steady sampled steps timed | Missing | Long gaps | Submit ms | Device period ms | Lookup to sampler ms | Between ms |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|"
        for row, h in hardware:
            if h:
                times = " | ".join(
                    f"{h[k]:.4f}" if h["steps"] else "—"
                    for k in ("submitted_ms", "cadence_ms", "device_ms", "between_ms")
                )
                yield (
                    f"| {row['task']} {row['name']} | {h['steps']}/{h['eligible']} | {h['missing']} | "
                    f"{h['censored']} | {times} |"
                )
        yield ""
        yield (
            "Times match consecutive sampled steps in the same bucket using the token readback. "
            "Device periods use successive lookup starts on one rank at 1.35 GHz. "
            "Between covers the final sampler store, any uncovered host or dispatch time and the next lookup launch. "
            "Pairs with missing records or submission intervals of at least three seconds are excluded."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    parser.add_argument(
        "--bench", type=Path, nargs="+", default=[], help="Release decode job folders for the host gap estimate"
    )
    args = parser.parse_args()
    table = device_table(args.bench)
    print("\n".join(render([measurements(root, table) for root in args.jobs])))
