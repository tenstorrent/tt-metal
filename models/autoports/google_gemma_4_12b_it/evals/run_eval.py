#!/usr/bin/env python3
"""One-command launcher: pins the server-facing flags, writes them next to the result, runs one eval.

  run_eval.py gpqa10   --endpoint http://127.0.0.1:8000/v1
  run_eval.py gpqa198  --endpoint ... [--concurrency 16]
  run_eval.py swe-short|swe10|swe100 --endpoint ... [--concurrency 2]
  run_eval.py tau2     --endpoint ... [--concurrency 16] [--num-trials 1]
  run_eval.py aime30   --endpoint ... [--concurrency 16] [--k 4]           # AIME 2026, 30 problems x K samples
  run_eval.py mmlupro  --endpoint ... [--concurrency 16] [--n 420]         # MMLU-Pro, 30 per category (--n 0: all)
  run_eval.py mmlupro-full --endpoint ...                                   # MMLU-Pro, all 12032
  run_eval.py mmmlu    --endpoint ... [--concurrency 16] [--n 280]         # MMMLU, 20 per language
  run_eval.py lcb      --endpoint ... [--concurrency 16] [--n 100] [--k 1] # LiveCodeBench v6 25.02-25.05, Docker-graded
  run_eval.py bbeh     --endpoint ... [--concurrency 16] [--per-task 20]   # BIG-Bench Extra Hard, 20 per task (460)
  run_eval.py bbeh-mini --endpoint ...                                      # the official BBEH Mini (460)
  run_eval.py bbeh-full --endpoint ...                                      # all 4520
  run_eval.py --estimate --tok-s 25 --concurrency 16        # expected tokens and wall hours per eval
  run_eval.py --estimate --total-tok-s 290 --concurrency 16 # same, from the measured aggregate rate

Results: $EVALS_WORK/results/<UTC>_<eval>[_tag]/ with flags.json (every pin, endpoint /v1/models, tool versions,
git commit of this repo), the runner's own files, scan output, and result.json. Results from different flags are
not comparable; change a pin only with a new tag. Run with any python 3 (stdlib); runners use their own venvs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = Path(__file__).resolve().parent
EVALS = {
    "gpqa10": "GPQA-10 (tasks.json rows), thinking on, card sampling",
    "gpqa198": "GPQA Diamond, all 198, thinking on, card sampling",
    "swe-short": "SWE-bench Verified psf__requests-1142 + pydata__xarray-3993, mini-SWE-agent",
    "swe10": "SWE-10 (first 10 of SWE-100)",
    "swe100": "SWE-100",
    "tau2": "tau2-bench v1.0.1, airline+retail+telecom base splits, local user simulator",
    "aime30": "AIME 2026 I+II, 30 problems x K samples (default 4), MathArena prompt, thinking on, card sampling",
    "mmlupro": "MMLU-Pro test, seeded category-stratified subset (default 420 = 30 x 14), 0-shot official prompt",
    "mmlupro-full": "MMLU-Pro test, all 12032, 0-shot official prompt",
    "mmmlu": "MMMLU 14 languages, seeded subset stratified by language and subject (default 280 = 20 x 14), simple-evals prompt",
    "lcb": "LiveCodeBench v6 (2025-02-01..2025-05-01, 131 problems), seeded difficulty-stratified subset (default 100) "
    "x K (default 1), official lcb_runner chat prompt, graded in a Docker sandbox after generation",
    "bbeh": "BIG-Bench Extra Hard @ 80d12ca9, seeded subset of 20 per task (460), official suffix and grader, micro avg"
    " (card metric) + official harmonic mean",
    "bbeh-mini": "BIG-Bench Extra Hard, the official BBEH Mini (460 = 20 per task), official suffix and grader",
    "bbeh-full": "BIG-Bench Extra Hard, all 4520 examples of the 23 tasks, official suffix and grader",
}
# runner, results scan kind, default size flag for the single-turn evals
QA = {
    "aime30": ("aime.py", "aime", []),
    "mmlupro": ("mmlupro.py", "mmlupro", []),
    "mmlupro-full": ("mmlupro.py", "mmlupro", ["--n", "0"]),
    "mmmlu": ("mmmlu.py", "mmmlu", []),
    "lcb": ("lcb.py", "lcb", []),
    "bbeh": ("bbeh.py", "bbeh", []),
    "bbeh-mini": ("bbeh.py", "bbeh", ["--mini"]),
    "bbeh-full": ("bbeh.py", "bbeh", ["--per-task", "0"]),
}
# Expected output tokens per task (evals skill facts.md, other models; replace by this model's measurements).
TOK = {
    "gpqa10": (10, 16e3),
    "gpqa198": (198, 16e3),
    "swe-short": (2, 25e3),
    "swe10": (10, 13e3),
    "swe100": (100, 13e3),
    "tau2": (278, 25e3),
    # thinking models of this class (public reports, e.g. MathArena token counts, Qwen3/gpt-oss model cards):
    # AIME ~15-20K output tokens per sample, MMLU-Pro and MMMLU a few K (long tails on math items). This model's
    # GPQA-198 measured 12.7K mean / 11.7K median (vs 16K assumed above), so MMLU-Pro ~4K, MMMLU ~3K.
    "aime30": (120, 18e3),
    "mmlupro": (420, 4e3),
    "mmlupro-full": (12032, 4e3),
    "mmmlu": (280, 3e3),
    # LiveCodeBench v6 thinking: public reports of thinking models of this class put LCB replies at ~10-20K tokens
    # (hard problems near the top, easy ones a few K); 61 of the window's 131 problems are hard. Assume 16K mean.
    "lcb": (100, 16e3),
    # BBEH: no public token counts for this model class. Scaled from this model's measured means (MMLU-Pro 5.2K,
    # GPQA 12.7K, AIME 16.5K): BBEH items are long multi-step state tracking (counting, shuffling, arithmetic, dyck,
    # buggy tables, zebra) next to short judgement tasks (NYCC, causal, hyperbaton). Assume ~11K mean (range 8-16K).
    "bbeh": (460, 11e3),
    "bbeh-mini": (460, 11e3),
    "bbeh-full": (4520, 11e3),
}


def estimate(tok_s: float, conc: int):
    print(
        f"served {tok_s} tok/s per user x concurrency {conc} = {tok_s * conc:.0f} tok/s aggregate (ideal, decode-bound)"
    )
    for k, (n, t) in TOK.items():
        c = min(conc, n)
        hours = n * t / (tok_s * c) / 3600
        print(
            f"  {k:12s} {n:5d} tasks x ~{t / 1e3:4.1f}K out tokens = {n * t / 1e6:6.2f}M tokens -> ~{hours:5.1f} h at effective concurrency {c}"
            + ("  (+ prefill/tool time: SWE x1.3-2, tau2 x1.2-1.5)" if k.startswith(("swe", "tau2")) else "")
            + (
                "  (+ tail: the longest samples run at low concurrency at the end)"
                if k in QA or k.startswith("gpqa")
                else ""
            )
        )


def http_json(url: str, timeout=20):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {common.api_key()}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(argv=None):
    # no prefix matching: runner flags such as --n must pass through to the runner, not become --num-trials
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    ap.add_argument("eval", nargs="?", choices=list(EVALS))
    ap.add_argument("--endpoint")
    ap.add_argument("--model", default=common.SERVED_MODEL_NAME)
    ap.add_argument("--tag", default="")
    ap.add_argument("--results-root", default=str(common.WORK / "results"))
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--num-trials", type=int, default=1)
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--limit", type=int, help="smoke test: first N tasks")
    ap.add_argument("--csv", help="gpqa_diamond.csv")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--tok-s", type=float, default=25.0, help="served tok/s per user (estimate)")
    ap.add_argument(
        "--total-tok-s", type=float, help="served aggregate tok/s at --concurrency (estimate; overrides --tok-s)"
    )
    ap.add_argument("--dry-run", action="store_true", help="write flags.json and print the command only")
    a, extra = ap.parse_known_args(argv)
    if a.estimate:
        conc = a.concurrency or 16
        estimate(a.total_tok_s / conc if a.total_tok_s else a.tok_s, conc)
        return 0
    if not a.eval or not a.endpoint:
        ap.error("eval and --endpoint are required")
    base = common.endpoint_base(a.endpoint)
    try:
        models = http_json(base + "/models")
    except Exception as e:  # noqa: BLE001
        print(f"endpoint {base} not reachable: {e}", file=sys.stderr)
        return 2
    served = [m["id"] for m in models.get("data", [])]
    if a.model not in served:
        print(f"model {a.model!r} not served; endpoint serves {served}", file=sys.stderr)
        return 2
    out = Path(a.results_root) / (
        time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{a.eval}" + (f"_{a.tag}" if a.tag else "")
    )
    out.mkdir(parents=True, exist_ok=True)
    sampling = dict(common.CARD_SAMPLING)
    if a.eval.startswith("gpqa"):
        conc = a.concurrency or 16
        mt = a.max_tokens or 65536
        cmd = [
            sys.executable,
            str(HERE / "gpqa.py"),
            "--endpoint",
            base,
            "--model",
            a.model,
            "--task",
            a.eval,
            "--out",
            str(out),
            "--concurrency",
            str(conc),
            "--max-tokens",
            str(mt),
            "--thinking",
            str(a.thinking),
        ]
        if a.csv:
            cmd += ["--csv", a.csv]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
    elif a.eval in QA:
        conc = a.concurrency or 16
        mt = a.max_tokens or 65536
        cmd = [
            sys.executable,
            str(HERE / QA[a.eval][0]),
            "--endpoint",
            base,
            "--model",
            a.model,
            "--out",
            str(out),
            "--concurrency",
            str(conc),
            "--max-tokens",
            str(mt),
            "--thinking",
            str(a.thinking),
            *QA[a.eval][2],
        ]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
    elif a.eval.startswith("swe"):
        conc = a.concurrency or (2 if a.eval == "swe-short" else 8)
        mt = a.max_tokens or 32768
        cmd = [
            sys.executable,
            str(HERE / "swe_run.py"),
            "--endpoint",
            base,
            "--model",
            a.model,
            "--task",
            a.eval,
            "--out",
            str(out),
            "--workers",
            str(conc),
            "--max-tokens",
            str(mt),
            "--thinking",
            str(a.thinking),
        ]
        if a.limit:
            cmd += ["--ids", ",".join(__import__("swe_run").task_ids(a.eval, None)[: a.limit])]
    else:
        conc = a.concurrency or 16
        mt = a.max_tokens or 32768
        cmd = [
            sys.executable,
            str(HERE / "tau2_run.py"),
            "--endpoint",
            base,
            "--model",
            a.model,
            "--out",
            str(out),
            "--concurrency",
            str(conc),
            "--max-tokens",
            str(mt),
            "--num-trials",
            str(a.num_trials),
            "--thinking",
            str(a.thinking),
        ]
        if a.limit:
            cmd += ["--num-tasks", str(a.limit)]
    cmd += extra
    git = lambda *x: subprocess.run(
        ["git", "-C", str(HERE), *x], capture_output=True, text=True
    ).stdout.strip()  # noqa: E731
    flags = {
        "eval": a.eval,
        "what": EVALS[a.eval],
        "started_at": common.now_utc(),
        "endpoint": base,
        "model": a.model,
        "served_models": models,
        "sampling": sampling,
        "thinking": bool(a.thinking),
        "chat_template_kwargs": common.THINKING_ON if a.thinking else common.THINKING_OFF,
        "max_tokens": mt,
        "concurrency": conc,
        "limit": a.limit,
        "card_setup": "evals/CARD_SETUP.md",
        "command": cmd,
        "evals_git_commit": git("rev-parse", "HEAD"),
        "evals_git_dirty": bool(git("status", "--porcelain", "--", str(HERE))),
        "versions": {"python": sys.version.split()[0]},
    }
    (out / "flags.json").write_text(json.dumps(flags, indent=1))
    print(f"results: {out}\n" + " ".join(cmd), flush=True)
    if a.dry_run:
        return 0
    t0 = time.time()
    rc = subprocess.call(cmd)
    scan_rc = None
    if a.eval.startswith("gpqa"):
        scan_rc = subprocess.call([sys.executable, str(HERE / "scan.py"), str(out), "--json", str(out / "scan.json")])
    elif a.eval in QA:
        scan_rc = subprocess.call(
            [sys.executable, str(HERE / "scan.py"), str(out), "--kind", QA[a.eval][1], "--json", str(out / "scan.json")]
        )
    elif a.eval.startswith("swe"):
        scan_rc = subprocess.call(
            [
                sys.executable,
                str(HERE / "scan.py"),
                str(out / "agent"),
                "--kind",
                "swe",
                "--json",
                str(out / "scan.json"),
            ]
        )
    else:
        scan_rc = 0
        for d in ("airline", "retail", "telecom"):
            if (out / d / "sim" / "results.json").exists():
                subprocess.call(
                    [
                        sys.executable,
                        str(HERE / "scan.py"),
                        str(out / d),
                        "--kind",
                        "tau2",
                        "--json",
                        str(out / d / "scan.json"),
                    ]
                )
    res = {
        "returncode": rc,
        "scan_returncode": scan_rc,
        "wall_s": round(time.time() - t0, 1),
        "finished_at": common.now_utc(),
    }
    if a.eval in QA and (out / "result.json").exists():  # the runner's score file: add the launcher's record
        res = {**json.loads((out / "result.json").read_text()), "launcher": res}
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res.get("launcher", res)))
    return rc


if __name__ == "__main__":
    sys.exit(main())
