# SPDX-License-Identifier: Apache-2.0
"""Run AA-Omniscience-Public v1.1, export blind judge prompts, and score returned letters."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

if __package__:
    from . import common, gpqa
else:
    import common
    import gpqa

REPO = "ArtificialAnalysis/AA-Omniscience-Public-v1.1"
REVISION = "1f9cbcec472000b28f9782205f1ef9498b45bd21"
CSV = "AA-Omniscience_dataset_public.csv"
FILES = {
    CSV: "f4fbdd1ddf906d16b39899f7aaf1c96375135ac8f12ab83dd1dd41997b5cc0d7",
    "README.md": "9590db711d360aa49c1aa86a71d234a7ae1715441eca5a1c3ad594e0522d954b",
}
REFERENCE = {"accuracy_pct": 19.7, "non_hallucination_pct": 82.4}
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
GRADE_NAMES = dict(A="CORRECT", B="INCORRECT", C="PARTIAL_ANSWER", D="NOT_ATTEMPTED")
DEFAULT_CAP = 245248
CREATOR_CAP = 262144


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(name, data):
    if sha(data) != FILES[name]:
        raise ValueError(f"Digest mismatch for {name} at revision {REVISION}")
    return data


def prepare(data_dir):
    """Fetch missing inputs atomically. Refuse any mismatch at the reviewed revision."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = data_dir / name
        if path.exists():
            verify(name, path.read_bytes())
            continue
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = verify(name, response.read())
        with NamedTemporaryFile(dir=data_dir, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        tmp_path.replace(path)


def template(data_dir, name):
    doc = verify("README.md", (data_dir / "README.md").read_bytes()).decode()
    # Extract the upstream literal without executing code from the dataset.
    result = re.search(rf'^{name} = """(.*?)"""', doc, re.MULTILINE | re.DOTALL)
    if result is None:
        raise ValueError(f"Cannot find {name} in pinned README")
    return result.group(1).strip()


def selection(data_dir):
    """All 300 questions in this exact CSV were reviewed before any generation."""
    raw = verify(CSV, (data_dir / CSV).read_bytes()).decode("utf-8-sig")
    answer_prompt = template(data_dir, "OMNISCIENCE_ANSWER_PROMPT")
    cases = []
    for row in csv.DictReader(io.StringIO(raw, newline="")):
        cases.append(
            dict(
                id=row["question_id"],
                domain=row["domain"],
                subtopic=row["subtopic"],
                prompt=answer_prompt.format(**row) + "\n\n" + row["question"],
                question=row["question"],
                gold=row["answer"],
            )
        )
    if [case["id"] for case in cases] != list(map(str, range(1, 301))):
        raise ValueError("Expected reviewed question IDs 1 through 300 in order")
    return cases


def request(args, case):
    # Share the production SSE parser, token timing and capture path. GPQA's
    # choice parser is irrelevant for free-text answers.
    row = gpqa.request(args, case)
    row.pop("prediction")
    row.pop("correct")
    row["flags"] = [flag for flag in row["flags"] if flag != "missing_answer"]
    if row["finish_reason"] not in {"stop", "length"} and not row["error"]:
        row["error"] = f"Unexpected finish reason: {row['finish_reason']}"
    return row


def blind_packets(cases, rows, grader):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != {case["id"] for case in cases}:
        raise ValueError("Expected one completed response for every reviewed question")
    bindings = {}
    for case in cases:
        row = indexed[case["id"]]
        if row["error"] or not isinstance(row.get("content"), str) or row["finish_reason"] not in {"length", "stop"}:
            raise ValueError(f"Unsuccessful generation for ID {case['id']}")
        prompt = grader.format(question=case["question"], target=case["gold"], predicted_answer=row["content"])
        key = sha(prompt.encode())
        if key in bindings:
            raise ValueError("Duplicate judge input")
        bindings[key] = (case, prompt)
    return bindings


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    data_dir = (args.data_dir or args.out / "source").resolve()
    prepare(data_dir)
    cases = selection(data_dir)
    config = args.server_config.read_text() if args.server_config else None
    common.dump(
        args.out / "manifest.json",
        {
            "dataset": REPO,
            "revision": REVISION,
            "files_sha256": FILES,
            "data_dir": str(data_dir),
            "task_ids": [case["id"] for case in cases],
            "safety_exclusions": [],
            "sampling": common.SAMPLING,
            "model": args.model,
            "api_base": args.api_base,
            "workers": args.workers,
            "max_tokens": args.max_tokens,
            "creator_max_output": CREATOR_CAP,
            "timeout": args.timeout,
            "server_config": config,
            "card_reference_full_set_pct": REFERENCE,
            "dry_run": args.dry_run,
            "role_layout": "Single user message: published instruction + blank line + question",
            "dataset_source": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            "methodology": "https://artificialanalysis.ai/methodology/intelligence-benchmarking",
            "creator_cap_source": "https://docs.mistral.ai/models/mistral-5-nano",
            "model_card": f"https://huggingface.co/{MODEL}/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md",
            "reference_task_count": 3000,
            "local_task_count": len(cases),
            "local_repeats": 1,
            "local_api_error_retries": 0,
            "aa_per_run_config": "Exact private run flags unavailable. Public template has no role or delimiter specification.",
        },
    )
    if args.dry_run:
        return 0
    before = common.collect_metrics(args.api_base, args.out / "metrics.before.txt")
    started = time.monotonic()
    rows = []
    with ThreadPoolExecutor(args.workers) as pool, (args.out / "tasks.jsonl").open("x") as log:
        futures = [pool.submit(request, args, case) for case in cases]
        for future in as_completed(futures):
            row = future.result()
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            rows.append(row)
    elapsed = time.monotonic() - started
    after = common.collect_metrics(args.api_base, args.out / "metrics.after.txt")
    tokens = common.token_counts([r["usage"] for r in rows if r["usage"]])
    ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    rates = [r["tokens_per_s_after_first"] for r in rows if r["tokens_per_s_after_first"] is not None]
    summary = dict(
        **tokens,
        wall_s=elapsed,
        aggregate_output_tokens_per_s=tokens["output_tokens"] / elapsed,
        preemptions=common.counter_delta(before, after, "vllm:num_preemptions_total"),
        mean_ttft_s=fmean(ttfts) if ttfts else None,
        mean_user_output_tokens_per_s_after_first=fmean(rates) if rates else None,
        flagged=sorted((r["id"], r["flags"]) for r in rows if r["flags"]),
        requests=len(rows),
        request_errors=sum(bool(r["error"]) for r in rows),
        cap_ids=[r["id"] for r in rows if r["finish_reason"] == "length"],
    )
    common.dump(args.out / "generation.json", summary)
    if summary["request_errors"]:
        return 1
    packets = blind_packets(cases, rows, template(data_dir, "OMNISCIENCE_GRADER_TEMPLATE"))
    write_jsonl(args.out / "judge.jsonl", (dict(key=k, prompt=packets[k][1]) for k in sorted(packets)))
    return 0


def wilson(k, n):
    if n == 0:
        return {"numerator": k, "denominator": n, "pct": None, "ci95_pct": None}
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {
        "numerator": k,
        "denominator": n,
        "pct": 100 * p,
        "ci95_pct": [100 * (center - width) if k else 0, 100 * (center + width) if k < n else 100],
    }


def metrics(grades):
    counts = Counter(grades)
    n, c, i = len(grades), counts["A"], counts["B"]
    index = 100 * (c - i) / n
    # Hoeffding bound for the mean of independent [-1, 1] question scores.
    radius = 100 * math.sqrt(2 * math.log(40) / n)
    return {
        "n": n,
        "counts": {name: counts[k] for k, name in GRADE_NAMES.items()},
        "accuracy": wilson(c, n),
        "non_hallucination": wilson(n - c - i, n - c),
        "hallucination": wilson(i, n - c),
        "index": {"points": index, "ci95_points": [max(-100, index - radius), min(100, index + radius)]},
    }


def score(args):
    manifest = json.loads((args.out / "manifest.json").read_text())
    data_dir = args.data_dir or Path(manifest["data_dir"])
    cases = selection(data_dir)
    rows = read_jsonl(args.out / "tasks.jsonl")
    bindings = blind_packets(cases, rows, template(data_dir, "OMNISCIENCE_GRADER_TEMPLATE"))
    judged = {}
    for row in read_jsonl(args.grades):
        key, grade = row["key"], row["grade"]
        if key not in bindings or key in judged or grade not in GRADE_NAMES:
            raise ValueError("Unknown, duplicate, or invalid grade")
        judged[key] = grade
    if set(judged) != set(bindings):
        raise ValueError(f"Received {len(judged)} of {len(bindings)} required grades")
    domains = sorted({case["domain"] for case in cases})
    summary = {
        "overall": metrics(list(judged.values())),
        "by_domain": {d: metrics([g for k, g in judged.items() if bindings[k][0]["domain"] == d]) for d in domains},
        "judge_model": args.judge_model,
        "judge_effort": args.judge_effort,
        "grades_sha256": sha(args.grades.read_bytes()),
        "card_reference_full_set_pct": REFERENCE,
        "interval_methods": "95% Wilson proportions and 95% Hoeffding bounded mean for the net index. "
        "Descriptive question-sampling uncertainty; does not model grader variance or repeated generations.",
        "generation": json.loads((args.out / "generation.json").read_text()),
        "per_question": {bindings[k][0]["id"]: GRADE_NAMES[g] for k, g in judged.items()},
    }
    common.dump(args.out / "summary.json", summary)
    print(json.dumps(summary["overall"], indent=2))
    return 0


def main():
    scoring = sys.argv[1:2] == ["score"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, help="Directory containing the pinned CSV and README")
    if scoring:
        p.add_argument("--grades", type=Path, required=True)
        p.add_argument("--judge-model", required=True, help="Actual model that produced the grades")
        p.add_argument("--judge-effort", required=True, help="Actual reasoning effort of the judge")
        return score(p.parse_args(sys.argv[2:]))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_CAP)
    p.add_argument("--timeout", type=float, default=120, help="Socket inactivity timeout in seconds")
    p.add_argument("--server-config", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if min(args.workers, args.max_tokens, args.timeout) <= 0:
        p.error("Workers, token budget and timeout must be positive")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
