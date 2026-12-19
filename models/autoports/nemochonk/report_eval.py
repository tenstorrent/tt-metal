# SPDX-License-Identifier: Apache-2.0
"""Rebuild the comparison of served runs from their frozen job folders."""

import argparse
from pathlib import Path

from .serving.analyze import analyze, read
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


def measurements(root):
    report = analyze(root, {})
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    print("\n".join(render([measurements(root) for root in parser.parse_args().jobs])))
