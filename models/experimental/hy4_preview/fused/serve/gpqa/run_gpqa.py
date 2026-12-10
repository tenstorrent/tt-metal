#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GPQA-Diamond against an OpenAI-compatible endpoint, the way tt-inference-server runs it for MiMo
(``gpqa_diamond_openrouter``: llm_module/openbench_tasks/gpqa_shuffled.py + llm_module/openbench_eval.py, the same
task as tt-metal's mimo_v2_6_flash/tests/evals/run_eval.sh ``gpqa_diamond``), with every question's record kept on
disk so that a run can be resumed and compared with another run. PLAN.md section 10 has the protocol and its sources.

    run_gpqa.py --base-url http://127.0.0.1:18750/v1 --out <dir> [--data questions.jsonl] [--concurrency 8]
                [--epochs 1] [--limit N] [--max-tokens N] [--reasoning-effort no_think] [--timeout 7200]
    run_gpqa.py --diff <dir A> <dir B>

The protocol (what makes a number comparable with the team's):
  data      nmayorga7/gpqa_diamond, split train (198 questions), in dataset order, ids 1 .. N
  options   Correct Answer + Incorrect Answer 1..3, shuffled per question by random.Random(first 8 bytes of
            sha256(question)); the target is the letter the correct answer lands on
  request   chat completion: system "You are a helpful assistant.", user = openbench's multiple-choice prompt
            ("... The last line of your response should be of the following format: 'Answer: $LETTER' ...");
            temperature 0.5; no max_tokens; no reasoning switch (the model's default: thinking on)
  score     openbench's extract_mcq_answer on the message CONTENT (reasoning is not scored); correct when the
            letter equals the target; no answer found = incorrect
  metric    accuracy = mean over questions of the mean over epochs; the team runs 10 epochs
The prompt text and the answer extraction are openbench's own objects, imported, not copied: run this with the
eval environment's interpreter (/path/to/evalenv/bin/python; run_gpqa.sh does). When the team's task file is
on the host, every sample built here is checked against the one its record_to_mcq_sample builds.

The data is read from --data (jsonl / json / csv / parquet with the dataset's columns) or from the Hugging Face
cache, OFFLINE: this script never goes to the network for it and never uses a token. If the dataset is in neither
place it stops and says what to fetch.

Files in --out: config.json (the protocol of the run; a resume with another protocol is refused), records.jsonl
(one line per question and epoch, appended as each finishes: prompt, target, extracted answer, correct, content,
reasoning, finish_reason, usage, latency, error), summary.json. A rerun of the same command asks only what has no
record yet or whose record is an error.
"""

from __future__ import annotations

import os

# Before anything that imports huggingface_hub (openbench and inspect-ai do): it reads these when it is first
# imported, and a later assignment is ignored. With them set, the datasets library reads its cache or fails; it
# opens no connection. (Set after the import, as a first version of this script did, they do nothing: that run
# fetched the public dataset from the Hub without being asked to. PLAN.md 10.4.)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import hashlib
import json
import math
import random  # the per-question option shuffle must be reproducible: a seeded PRNG, as the team's task uses
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "nmayorga7/gpqa_diamond"
COLUMNS = ("Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
TEAM_TASK_FILES = (
    "/path/to/tt-inference-server/llm_module/openbench_tasks/gpqa_shuffled.py",
    "/path/to/tt-metal/models/experimental/mimo_v2_6_flash/tests/evals/openbench_tasks/gpqa_shuffled.py",
)
MISSING = f"""The GPQA-Diamond questions are not on this host.

Looked for: --data, then the Hugging Face cache (HF_HOME={{hf_home}}) for the dataset {DATASET}, offline.
What the owner has to do (this script does not download, and uses no credentials):
  * put the dataset into a Hugging Face cache and run this script with that HF_HOME:
      HF_HOME=<cache dir> python -c "import datasets; datasets.load_dataset('{DATASET}', split='train')"
    (tt-metal's models/experimental/mimo_v2_6_flash/tests/evals/prefetch_datasets.py gpqa does exactly this;
    {DATASET} is a public re-upload that answered without a login on 2026-11-23, PLAN.md 10.4); or
  * export the 198 rows with the columns {", ".join(COLUMNS)}
    to a jsonl / csv / parquet file and pass it with --data.
The original source, Idavidrein/gpqa (config gpqa_diamond), is gated: its terms have to be accepted by the account
that fetches it, and they ask that its questions are not published in plain text.
"""


# ---- the protocol ---------------------------------------------------------------------------------------------------
def openbench_objects():
    """(prompt template, system message, answer extractor): openbench's own."""
    try:
        from openbench.scorers.mcq import extract_mcq_answer
        from openbench.utils.text import MULTIPLE_CHOICE_PROMPT_TEMPLATE, SIMPLE_EVALS_SYSTEM_MESSAGE
    except ImportError as e:
        sys.exit(
            f"openbench is not importable here ({e}): run with the eval environment, "
            "e.g. /path/to/evalenv/bin/python (run_gpqa.sh)"
        )
    return MULTIPLE_CHOICE_PROMPT_TEMPLATE, SIMPLE_EVALS_SYSTEM_MESSAGE, extract_mcq_answer


def build_sample(record: dict, template: str) -> tuple:
    """(user prompt, target letter) of one dataset row: gpqa_shuffled.py's record_to_mcq_sample."""
    options = [
        record["Correct Answer"],
        record["Incorrect Answer 1"],
        record["Incorrect Answer 2"],
        record["Incorrect Answer 3"],
    ]
    seed = int.from_bytes(hashlib.sha256(record["Question"].encode("utf-8")).digest()[:8], "big")
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    random.Random(seed).shuffle(options)
    prompt = template.format(
        prompt=record["Question"], option_a=options[0], option_b=options[1], option_c=options[2], option_d=options[3]
    )
    return prompt, "ABCD"[options.index(record["Correct Answer"])]


def team_task():
    """The team's record_to_mcq_sample when its file is on this host, with the file's path; else (None, None)."""
    import importlib.util

    candidates = []
    if os.environ.get("GPQA_TEAM_TASK_DIR"):
        candidates.append(str(Path(os.environ["GPQA_TEAM_TASK_DIR"]) / "gpqa_shuffled.py"))
    candidates.extend(TEAM_TASK_FILES)

    for path in candidates:
        if os.path.exists(path):
            try:
                spec = importlib.util.spec_from_file_location("team_gpqa_shuffled", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module.record_to_mcq_sample, path
            except Exception as e:  # its imports are not here: the samples are then not cross-checked
                print(f"note: {path} could not be imported ({type(e).__name__}: {e})", file=sys.stderr)
    return None, None


# ---- data -----------------------------------------------------------------------------------------------------------
def load_records(data: str | None) -> tuple:
    """(rows as dicts in dataset order, where they came from)."""
    if data:
        path = Path(data)
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        elif path.suffix == ".json":
            rows = json.loads(path.read_text())
        elif path.suffix == ".csv":
            import csv

            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        elif path.suffix == ".parquet":
            import pyarrow.parquet as pq

            rows = pq.read_table(path).to_pylist()
        else:
            sys.exit(f"--data {data}: expected .jsonl, .json, .csv or .parquet")
        source = str(path.resolve())
    else:
        try:
            import datasets
            import huggingface_hub.constants as hub

            # the cache or nothing: no request leaves this host for the data
            assert hub.HF_HUB_OFFLINE, "huggingface_hub was imported before HF_HUB_OFFLINE was set"
            rows = list(datasets.load_dataset(DATASET, split="train"))
        except AssertionError:
            raise
        except Exception as e:
            print(f"({type(e).__name__}: {str(e).splitlines()[0][:200]})", file=sys.stderr)
            hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            sys.exit(MISSING.format(hf_home=hf_home))
        source = f"{DATASET} (Hugging Face cache, offline)"
    for i, row in enumerate(rows, 1):
        missing = [c for c in COLUMNS if not isinstance(row.get(c), str) or not row[c]]
        if missing:
            sys.exit(f"{source}: row {i} lacks {missing}")
    return rows, source


def fingerprint(rows) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row[c] for c in COLUMNS], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:16]


# ---- the run --------------------------------------------------------------------------------------------------------
def read_records(path: Path) -> dict:
    """{(id, epoch): record}, the last line of a key winning."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["id"], r["epoch"])] = r
    return out


def ask(client, url: str, body: dict, timeout: float, retries: int) -> dict:
    """One chat completion. Retries connection errors, timeouts' connection phase, 5xx, 408 and 429; a 4xx is an
    answer (the request is wrong for this server) and is not retried."""
    import httpx

    last = None
    for attempt in range(1, retries + 2):
        t0 = time.time()
        try:
            r = client.post(url, json=body, timeout=httpx.Timeout(timeout, connect=30.0))
            latency = time.time() - t0
            if r.status_code == 200:
                d = r.json()
                choice = d["choices"][0]
                message = choice.get("message") or {}
                return {
                    "content": message.get("content") or "",
                    "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
                    "finish_reason": choice.get("finish_reason"), "usage": d.get("usage") or {},
                    "latency_s": round(latency, 3), "attempts": attempt, "error": None,
                    "sampling": r.headers.get("X-Hy4-Sampling"),
                }  # fmt: skip
            last = f"HTTP {r.status_code}: {r.text[:500]}"
            if r.status_code not in (408, 429) and r.status_code < 500:
                break
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = f"{type(e).__name__}: {e}"
            if isinstance(e, httpx.ReadTimeout):
                break  # the server is still generating: asking again would only queue behind it
        if attempt <= retries:
            # bearer:disable python_lang_weak_random
            time.sleep(min(60.0, 2.0**attempt) * random.random())
    return {"content": "", "reasoning": "", "finish_reason": None, "usage": {}, "latency_s": round(time.time() - t0, 3),
            "attempts": attempt, "error": last, "sampling": None}  # fmt: skip


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def summarize(records: dict, n_questions: int, epochs: int, config: dict, pass_ms: float, rows: int) -> dict:
    keys = [(i, e) for i in range(1, n_questions + 1) for e in range(1, epochs + 1)]
    have = [records[k] for k in keys if k in records]
    done = [r for r in have if not r.get("error")]
    errors = [r for r in have if r.get("error")]
    per_question = []
    for i in range(1, n_questions + 1):
        rs = [records[(i, e)] for e in range(1, epochs + 1) if (i, e) in records]
        if rs:
            per_question.append(sum(bool(r["correct"]) for r in rs) / len(rs))
    n = len(per_question)
    accuracy = sum(per_question) / n if n else None
    stderr = statistics.stdev(per_question) / math.sqrt(n) if n > 1 else 0.0
    prompt = [r["usage"].get("prompt_tokens") for r in done if r["usage"].get("prompt_tokens") is not None]
    completion = [r["usage"].get("completion_tokens") for r in done if r["usage"].get("completion_tokens") is not None]
    reasoning = [(r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") for r in done]
    reasoning = [x for x in reasoning if x is not None]
    passes = sum(p + c - 1 for p, c in zip(prompt, completion)) if len(prompt) == len(completion) else None

    def dist(v):
        return None if not v else {"min": min(v), "mean": round(sum(v) / len(v), 1), "p50": percentile(v, 0.5),
                                   "p90": percentile(v, 0.9), "max": max(v), "sum": sum(v)}  # fmt: skip

    summary = {
        "accuracy": accuracy, "stderr": stderr, "questions": n, "of_questions": n_questions, "epochs": epochs,
        "records": len(have), "of_records": len(keys), "complete": len(done) == len(keys),
        "correct": sum(bool(r["correct"]) for r in have), "errors": len(errors),
        "no_answer": sum(1 for r in done if r["answer"] is None),
        "finish_reasons": {k: sum(1 for r in done if r["finish_reason"] == k) for k in sorted({str(r["finish_reason"]) for r in done})},
        "answers": {k: sum(1 for r in done if r["answer"] == k) for k in "ABCD"},
        "targets": {k: sum(1 for r in have if r["target"] == k) for k in "ABCD"},
        "prompt_tokens": dist(prompt), "completion_tokens": dist(completion), "reasoning_tokens": dist(reasoning),
        "latency_s": dist([r["latency_s"] for r in done]),
        "sampling_header": sorted({str(r.get("sampling")) for r in done}),
        "config": config,
    }  # fmt: skip
    if passes is not None and completion:
        # a decode-only server: one pass per prompt token and per generated token but the first
        summary["decode_only_estimate"] = {
            "row_passes": passes, "rows": rows, "pass_ms": pass_ms,
            "seconds_if_rows_stay_full": round(passes / rows * pass_ms / 1e3, 1),
            "seconds_longest_request": round(max(p + c - 1 for p, c in zip(prompt, completion)) * pass_ms / 1e3, 1),
        }  # fmt: skip
    return summary


def discover_model(client, base: str) -> str:
    """First model id reported by GET <base>/models."""
    r = client.get(base + "/models", timeout=30)
    if r.status_code != 200:
        sys.exit(f"GET {base}/models failed: HTTP {r.status_code}: {r.text[:300]}")
    data = (r.json() or {}).get("data") or []
    if not data or not data[0].get("id"):
        sys.exit(f"GET {base}/models returned no model id: {r.text[:300]}")
    return str(data[0]["id"])


def run(args) -> int:
    template, system, extract = openbench_objects()
    rows, source = load_records(args.data)
    if args.limit:
        rows = rows[: args.limit]
    team, team_path = team_task()
    samples = []
    for i, row in enumerate(rows, 1):
        prompt, target = build_sample(row, template)
        if team is not None:
            theirs = team({c: row[c] for c in COLUMNS})
            assert (theirs.input, theirs.target) == (
                prompt,
                target,
            ), f"question {i}: this script and {team_path} disagree"
        samples.append((i, prompt, target, hashlib.sha256(row["Question"].encode("utf-8")).hexdigest()[:16]))

    import httpx

    base = args.base_url.rstrip("/")
    client = httpx.Client(
        limits=httpx.Limits(max_connections=args.concurrency + 2), headers={"Authorization": f"Bearer {args.api_key}"}
    )
    model = args.model or discover_model(client, base)
    config = {
        "protocol": "gpqa_diamond_openrouter (openbench MCQ prompt + scorer, per-question shuffle)", "dataset": source,
        "dataset_fingerprint": fingerprint(rows), "questions": len(rows), "model": model, "system_message": system,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort,
        "samples_checked_against": team_path,
    }  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        changed = {
            k: (old.get(k), v)
            for k, v in config.items()
            if old.get(k) != v and k not in ("questions", "samples_checked_against")
        }
        if changed:
            sys.exit(f"{out} holds a run with another protocol; refusing to mix them: {changed}")
    config_path.write_text(json.dumps(config, indent=1))
    records_path = out / "records.jsonl"
    records = read_records(records_path)
    todo = [
        (i, e, prompt, target, qsha)
        for e in range(1, args.epochs + 1)
        for i, prompt, target, qsha in samples
        if not ((i, e) in records and not records[(i, e)].get("error") and records[(i, e)].get("question_sha") == qsha)
    ]
    total = len(samples) * args.epochs
    print(f"{source}: {len(samples)} questions x {args.epochs} epoch(s); {total - len(todo)} on disk, {len(todo)} to ask; "
          f"model {model} at {base}, {args.concurrency} at a time", flush=True)  # fmt: skip
    lock = threading.Lock()
    t_start = time.time()
    state = {"n": 0, "correct": 0}

    def one(job):
        i, e, prompt, target, qsha = job
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if args.max_tokens:
            body["max_tokens"] = args.max_tokens
        if args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        got = ask(client, base + "/chat/completions", body, args.timeout, args.retries)
        answer = None if got["error"] else extract(got["content"])
        record = {"id": i, "epoch": e, "question_sha": qsha, "target": target, "answer": answer,
                  "correct": answer == target, **got, "prompt": prompt, "t": round(time.time(), 1)}  # fmt: skip
        with lock:
            with open(records_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records[(i, e)] = record
            state["n"] += 1
            state["correct"] += record["correct"]
            mark = (
                "ERROR " + str(got["error"])[:120]
                if got["error"]
                else f"{answer or '-'} vs {target} {'ok' if record['correct'] else 'x '}"
            )
            print(f"[{state['n']}/{len(todo)} {time.time() - t_start:6.0f}s] q{i} e{e}: {mark}  "
                  f"({got['usage'].get('prompt_tokens')} + {got['usage'].get('completion_tokens')} tokens, {got['finish_reason']}, "
                  f"{got['latency_s']:.1f} s)  running {state['correct']}/{state['n']}", flush=True)  # fmt: skip

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(one, todo))
    summary = summarize(records, len(samples), args.epochs, config, args.pass_ms, args.rows)
    summary["wall_s_this_invocation"] = round(time.time() - t_start, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    acc = summary["accuracy"]
    print(f"\naccuracy {acc * 100:.2f} % +/- {summary['stderr'] * 100:.2f} (stderr) over {summary['questions']} questions x "
          f"{args.epochs} epoch(s): {summary['correct']}/{summary['records']} correct, {summary['errors']} errors, "
          f"{summary['no_answer']} without an answer, finish reasons {summary['finish_reasons']}")  # fmt: skip
    if not summary["complete"]:
        print("the run is NOT complete (errors or missing records): rerun the same command to ask those again")
    print(f"prompt tokens {summary['prompt_tokens']}\ncompletion tokens {summary['completion_tokens']}")
    if "decode_only_estimate" in summary:
        print(f"decode-only cost of these records: {summary['decode_only_estimate']}")
    if summary["sampling_header"] not in ([], ["None"]):
        print(f"server sampling: {summary['sampling_header']} (a greedy server ignores the temperature: epochs repeat)")
    print(f"records: {records_path}\nsummary: {out / 'summary.json'}")
    return 0 if summary["complete"] else 1


def diff(a: str, b: str) -> int:
    ra, rb = read_records(Path(a) / "records.jsonl"), read_records(Path(b) / "records.jsonl")
    both = sorted(set(ra) & set(rb))
    if not both:
        sys.exit("the two runs share no (question, epoch)")
    mismatch = [
        k for k in both if ra[k].get("question_sha") != rb[k].get("question_sha") or ra[k]["target"] != rb[k]["target"]
    ]
    if mismatch:
        sys.exit(f"the two runs do not ask the same questions (first: {mismatch[0]})")
    cells = {"both correct": [], "only A correct": [], "only B correct": [], "both wrong": []}
    changed = []
    for k in both:
        x, y = ra[k], rb[k]
        name = (
            ("both correct" if y["correct"] else "only A correct")
            if x["correct"]
            else ("only B correct" if y["correct"] else "both wrong")
        )
        cells[name].append(k)
        if x["answer"] != y["answer"]:
            changed.append((k, x["answer"], y["answer"], x["target"]))
    n = len(both)
    print(
        f"A = {a}\nB = {b}\n{n} shared (question, epoch); only in A {len(set(ra) - set(rb))}, only in B {len(set(rb) - set(ra))}"
    )
    print(
        f"accuracy on the shared ones: A {sum(ra[k]['correct'] for k in both) / n * 100:.2f} %, B {sum(rb[k]['correct'] for k in both) / n * 100:.2f} %"
    )
    for name, ks in cells.items():
        print(f"  {name}: {len(ks)}")
    print(f"answers that differ: {len(changed)} ({(1 - len(changed) / n) * 100:.1f} % agree)")
    for (i, e), x, y, t in changed:
        print(f"  q{i} e{e}: A {x or '-'}  B {y or '-'}  target {t}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"), help="compare two run directories question by question")
    ap.add_argument("--base-url", help="the endpoint's /v1 URL")
    ap.add_argument("--out", help="run directory")
    ap.add_argument("--data", help="the questions as a local file (else: the Hugging Face cache, offline)")
    ap.add_argument("--model", help="model name to send (default: the endpoint's first model)")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", "none"))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="the team's task runs 10 (sampling at 0.5); a greedy server repeats itself",
    )
    ap.add_argument("--temperature", type=float, default=0.5, help="the task's 0.5")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: not sent, as the task sends none")
    ap.add_argument(
        "--reasoning-effort", default=None, help="default: not sent (the model's default); no_think turns thinking off"
    )
    ap.add_argument("--limit", type=int, default=None, help="the first N questions only")
    ap.add_argument("--timeout", type=float, default=7200.0, help="seconds one request may take")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--pass-ms", type=float, default=45.0, help="for the decode-only cost estimate in the summary")
    ap.add_argument("--rows", type=int, default=8, help="for the decode-only cost estimate in the summary")
    args = ap.parse_args(argv)
    if args.diff:
        return diff(*args.diff)
    if not args.base_url or not args.out:
        ap.error("--base-url and --out are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
