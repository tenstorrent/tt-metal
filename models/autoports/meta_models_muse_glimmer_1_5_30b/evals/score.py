# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Score table of one results folder: score.md and score.json. Usage: score.py <work>/results/<eval>/<label>

Pass rates carry 95% Wilson intervals, the Omniscience index a 95% bootstrap interval over questions. A trial that
ended in a harness error counts as not solved and is listed, so a score never hides it.
"""
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import qa

CARD = {"deepswe": 74.1, "omniscience": -5.9}
GATE = {"deepswe": 11, "terminal-bench": 3}
AGENTIC = ("deepswe", "terminal-bench", "swe-bench-pro-short")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if not n:
        return 0.0, 100.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f}% [{lo:.1f}, {hi:.1f}]"


def trials(job: Path) -> dict[str, dict]:
    """Task id -> what harbor recorded. The task's folder name is its id."""
    out = {}
    for f in sorted(job.glob("*/result.json")):
        r = json.loads(f.read_text())
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        error = (r.get("exception_info") or {}).get("exception_type")
        out[Path(r["task_id"]["path"]).name] = {
            "trial": r["trial_name"],
            "reward": float(rewards.get("reward", 0)),
            "error": error,
            "dir": f.parent,
        }
    return out


def usage(rows: list[dict]) -> dict:
    """Tokens per task over every reply, including those of a timed-out or repeated trial."""
    per = defaultdict(Counter)
    for r in rows:
        if r["status"] == 200:
            u, t = r["response"]["usage"], per[r["task"]]
            t["calls"] += 1
            t["prompt"] += u["prompt_tokens"]
            t["output"] += u["completion_tokens"]
            t["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            t["seconds"] += r["seconds"]
            t["peak"] = max(t["peak"], u["total_tokens"])
    return per


def spread(values: list) -> str:
    if not values:
        return "-"
    v = sorted(values)
    return f"{statistics.median(v):,.0f} / {v[min(len(v) - 1, int(0.9 * len(v)))]:,.0f} / {v[-1]:,.0f}"


def usage_table(rows: list[dict]) -> list[str]:
    per = usage([r for r in rows if not (r["task"] or "").startswith("grade/")])
    if not per:
        return []
    begin, end = min(r["start"] for r in rows), max(r["start"] + r["seconds"] for r in rows)
    total = sum(t["output"] for t in per.values())
    lines = ["", "| per task | median / p90 / max |", "|---|---|"]
    for key, label in (
        ("output", "output tokens"),
        ("prompt", "prompt tokens, summed over calls"),
        ("cached", "of them cached"),
        ("peak", "largest context"),
        ("calls", "model calls"),
        ("seconds", "seconds in the server"),
    ):
        lines.append(f"| {label} | {spread([t[key] for t in per.values()])} |")
    lines.append("")
    lines.append(
        f"Output tokens in total {total:,}; first request to last reply {(end - begin) / 3600:.2f} h "
        f"= {total / (end - begin):.1f} tokens/s."
    )
    return lines


def score_agentic(name: str, out: Path) -> tuple[dict, list[str]]:
    tasks = json.loads((out / "tasks.json").read_text())["tasks"]
    first = trials(out / "job")
    # SWE-bench Pro is scored on the clean image.
    final = trials(out / "regrade") if (out / "regrade").exists() else first
    audit = json.loads((out / "audit.json").read_text()) if (out / "audit.json").exists() else {}
    rows, levels = [], defaultdict(list)
    for t in tasks:
        a, b = first.get(t["id"]), final.get(t["id"])
        solved = bool(b and b["reward"] >= 1)
        state = "not run" if not a else a["error"] or "finished"
        kept = solved and audit.get(t["id"], {}).get("verdict", "clean") == "clean"
        levels[t["level"]].append(solved)
        rows.append({"id": t["id"], "level": t["level"], "solved": solved, "audited": kept, "state": state})
    n, k = len(rows), sum(r["solved"] for r in rows)
    audited = sum(r["audited"] for r in rows)
    result = {"eval": name, "solved": k, "audited": audited, "tasks": n, "wilson95": wilson(k, n), "rows": rows}
    lines = [f"Solved {rate(k, n)}; after the fetch audit {rate(audited, n)}."]
    if name in GATE:
        waiting = [t["id"] for t in tasks if t["id"] in audit and audit[t["id"]]["verdict"] is None]
        result["gate"] = {"needed": GATE[name], "met": audited >= GATE[name], "waiting_for_audit": waiting}
        verdict = "met" if audited >= GATE[name] else "MISSED"
        if verdict == "MISSED" and audited + len(waiting) >= GATE[name]:
            verdict = f"NOT DECIDED, {len(waiting)} solved tasks need a verdict in audit.json"
        lines.append(f"Gate: at least {GATE[name]} solved: {verdict}.")
    if name in CARD:
        lines.append(f"Card: {CARD[name]}% (113 tasks, 4 attempts each).")
    errors = [r for r in rows if r["state"] not in ("finished", "AgentTimeoutError", "not run")]
    timeouts = sum(r["state"] == "AgentTimeoutError" for r in rows)
    lines.append(f"Agent timeouts: {timeouts}. Harness errors: {len(errors)}. Not run: {sum(r['state'] == 'not run' for r in rows)}.")
    lines += ["", "| level | solved |", "|---|---|"]
    lines += [f"| {level} | {rate(sum(v), len(v))} |" for level, v in sorted(levels.items())]
    lines += ["", "| task | level | solved | audited | ended |", "|---|---|---|---|---|"]
    lines += [
        f"| {r['id']} | {r['level']} | {'yes' if r['solved'] else 'no'} | {'yes' if r['audited'] else 'no'} | {r['state']} |"
        for r in rows
    ]
    return result, lines


def score_gpqa(name: str, out: Path, qs: list[dict], have: dict) -> tuple[dict, list[str]]:
    groups, rows = defaultdict(list), []
    for q in qs:
        r = have.get(q["id"])
        got = qa.letter(qa.content(r)) if r else None
        ok = got == q["gold"]
        finish = r["response"]["choices"][0]["finish_reason"] if r else "not run"
        rows.append({"id": q["id"], "level": q["level"], "gold": q["gold"], "answer": got, "ok": ok, "finish": finish})
        for g in (("all", ""), ("level", q["level"]), ("domain", q["domain"])):
            groups[g].append(ok)
    k, n = sum(groups["all", ""]), len(qs)
    lines = [
        f"Correct {rate(k, n)}. The card has no score.",
        f"No reply: {sum(r['finish'] == 'not run' for r in rows)}. Capped: {sum(r['finish'] == 'length' for r in rows)}. "
        f"No letter found: {sum(r['answer'] is None and r['finish'] != 'not run' for r in rows)}.",
        "",
        "| group | correct |",
        "|---|---|",
    ]
    lines += [f"| {g[1]} | {rate(sum(v), len(v))} |" for g, v in sorted(groups.items()) if g[1]]
    return {"eval": name, "correct": k, "questions": n, "wilson95": wilson(k, n), "rows": rows}, lines


def score_omniscience(out: Path, qs: list[dict], have: dict) -> tuple[dict, list[str]]:
    rows = []
    for q in qs:
        r = have.get(q["id"])
        answer = qa.content(r).strip() if r else ""
        if not r:
            grade = "NOT_RUN"
        elif not answer:
            grade = "NOT_ATTEMPTED"  # the grader's own rule for an empty reply
        else:
            g = have.get(f"grade/{q['id']}/{r['id']}")
            letter = qa.content(g).strip().strip("\"'.*")[:1].upper() if g else ""
            grade = qa.GRADES.get(letter, "UNGRADED")
        rows.append(
            {"id": q["id"], "domain": q["level"], "grade": grade, "exact_match": qa.exact_match(answer, q["gold"]),
             "question": q["question"], "gold": q["gold"], "answer": answer}
        )

    def index(part: list[dict]) -> float:
        c = Counter(r["grade"] for r in part)
        return 100 * (c["CORRECT"] - c["INCORRECT"]) / len(part)

    rng = random.Random(0)
    boot = sorted(index(rng.choices(rows, k=len(rows))) for _ in range(10_000))
    ci = (boot[250], boot[9749])
    c = Counter(r["grade"] for r in rows)
    wrong = len(rows) - c["CORRECT"]
    lines = [
        f"AA-Omniscience index {index(rows):.1f} [{ci[0]:.1f}, {ci[1]:.1f}] on the {len(rows)} public questions. "
        f"Card: {CARD['omniscience']} on the private set, graded by GPT-5.6 Luna (medium).",
        f"Accuracy {rate(c['CORRECT'], len(rows))}. Hallucination rate (incorrect among not correct) {rate(c['INCORRECT'], wrong)}.",
        f"Grades: {dict(c)}. The grader here is the served model itself.",
        "",
        "| domain | questions | index | correct |",
        "|---|---|---|---|",
    ]
    for d in sorted({r["domain"] for r in rows}):
        part = [r for r in rows if r["domain"] == d]
        lines.append(f"| {d} | {len(part)} | {index(part):.1f} | {rate(sum(r['grade'] == 'CORRECT' for r in part), len(part))} |")
    odd = [r for r in rows if r["exact_match"] != (r["grade"] == "CORRECT") and r["grade"] != "NOT_RUN"]
    match_not = [r for r in odd if r["exact_match"]]
    lines += [
        "",
        f"Cross-check by normalised match: {sum(r['exact_match'] for r in rows)} replies contain the gold answer; "
        f"{len(match_not)} of them are not graded CORRECT; {len(odd) - len(match_not)} are graded CORRECT without it. "
        "Both lists are in disagreements.jsonl for a second reader.",
    ]
    with (out / "disagreements.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in odd)
    return {"eval": "omniscience", "index": index(rows), "bootstrap95": ci, "grades": c, "rows": rows}, lines


def main(out: Path) -> None:
    flags = json.loads((out / "flags.json").read_text())
    name = flags["eval"]
    log = out / "replies.jsonl"
    rows = [json.loads(line) for line in log.open()] if log.exists() else []
    if name in AGENTIC:
        result, lines = score_agentic(name, out)
    else:
        qs = qa.questions(name, out.parents[2] / "data", json.loads((qa.Path(__file__).parent / "tasks.json").read_text()))
        have = qa.replies(log)
        result, lines = score_omniscience(out, qs, have) if name == "omniscience" else score_gpqa(name, out, qs, have)
    text = "\n".join([f"# {name}, {flags['label']}", "", *lines, *usage_table(rows)]) + "\n"
    (out / "score.md").write_text(text)
    (out / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
