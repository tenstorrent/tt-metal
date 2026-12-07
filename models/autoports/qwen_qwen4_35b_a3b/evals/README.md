# Qwen4-35B-A3B evals (GPQA, SWE-bench Verified)

Code here; data and results under /home/ubuntu/bringup/evals/ (data/, results/, swe/). Harness packages: `/home/ubuntu/bringup/eval_env`
(openai-compatible client, mini-swe-agent 2.4.6, datasets); grader: `/home/ubuntu/bringup/grade_env` (swebench 4.1.0).
Reference scores and the card's setup: REFERENCE.md. Task lists: skill dir tasks.json (override with EVAL_TASKS_JSON), fixed for every run.

    source /home/ubuntu/bringup/eval_env/bin/activate
    E=/home/ubuntu/bringup/tt-metal/models/autoports/qwen_qwen4_35b_a3b/evals
    R=/home/ubuntu/bringup/evals/results
    URL=http://127.0.0.1:8000/v1 ; M=<served model name>

## GPQA (card: thinking, effort high, T1.0 top_p .95 top_k 20, 393216 max new tokens)
    python $E/gpqa_eval.py --tasks gpqa10  --base-url $URL --model $M --concurrency 10  --out $R/gpqa10_<tag>
    python $E/gpqa_eval.py --tasks gpqa198 --base-url $URL --model $M --concurrency <KV-pool-bound> --out $R/gpqa198_<tag>
    python $E/swe_scan.py --gpqa $R/gpqa198_<tag>          # cut at cap, stray tokens, foreign text, loops, no answer
Flags: --reasoning-effort, --preserve-thinking, --temperature/--top-p/--top-k/--min-p, --max-tokens, --seed, --repeats N, --resume, --limit, --extra-body JSON.
Outputs in the out dir: flags.json (all flags pinned, server max_model_len, prompt), replies.jsonl (every reply: content, reasoning, response id,
usage, finish reason, ttft_s, total_s, decode_tok_s, extracted letter and how), summary.json (accuracy + Wilson 95% overall, by level, by domain;
finish reasons; token and speed stats), scan.json. A request that errors is retried twice and then counted wrong and listed under `errors`.
Dataset: /home/ubuntu/bringup/evals/data/gpqa_diamond.csv from the public HF copy Wanfq/gpqa (sha256 of file in flags). The official Idavidrein/gpqa
(rev 83022cef) is gated and the host has no HF token in HF_HOME; the copy's 198 rows match the official Record IDs at the 10 tasks.json rows and
the level mix reproduces 52/62/82/1/1 exactly. Options are shuffled with a per-Record-ID seed (A/B/C/D balance 48/57/43/50).

## SWE-bench Verified (mini-SWE-agent, open network, step limit 250, wall 7200 s)
    $E/pull_images.sh short ; $E/pull_images.sh swe100 4      # already pulled; refuses below 300 GB free
    python $E/swe_eval.py --tasks smoke --base-url $URL --model $M --out $R/swe_smoke_<tag> --workers 1     # psf__requests-1142 first, alone
    python $E/swe_eval.py --tasks hard  --base-url $URL --model $M --out $R/swe_hard_<tag>  --workers 1     # pydata__xarray-3993
    python $E/swe_eval.py --tasks swe10  --base-url $URL --model $M --out $R/swe10_<tag>  --workers 4
    python $E/swe_eval.py --tasks swe100 --base-url $URL --model $M --out $R/swe100_<tag> --workers <KV-pool-bound>
Flags: --step-limit, --wall-time-limit, --cmd-timeout, --max-tokens (per call, default 32768), sampling flags, --steps run,grade,report (resume grading/report only).
Out dir: flags.json (pinned flags, image tags, dataset revision), override.yaml, agent/<id>/<id>.traj.json (every call with full response, usage,
finish reason), agent/preds.json, run.grade.json + logs/ (swebench grading), scan.json, audit.json, report.json (raw and audited score with Wilson 95%,
by difficulty, exit statuses, cut-at-cap count). Re-running with the same --out skips instances already in preds.json.
Fetch audit alone: `python $E/fetch_audit.py --run <dir>`; scan alone: `python $E/swe_scan.py --swe <dir>`. Solved tasks with git fetch/pull/clone, curl/wget to
GitHub, patch downloads, `git log --all`/remote refs, or `pip install <own package>` count as failures in the audited score; check audit.json hits by hand
(a flagged command may be harmless).
Docker: user is in the docker group, overlayfs; task containers use docker's single default bridge, so the ~31 user-defined-network limit (compose/Harbor,
one network per trial) does not apply. Reply log: the full replies are in each traj.json (mini keeps capped replies too); also enable the vLLM server's own
log of requests if wanted.

## Expected wall time (facts.md)
    GPQA:  T = (tasks x output tokens per task) / (served tokens/s per request x concurrent requests the KV pool holds), set by the longest answers
           198 x ~9-16K median (p90 40-50K) = ~2-3M tokens; 5-13 h on 1x4 QB2. GPQA-10: 30-60 min.
    SWE:   T = (tasks x ~13K output tokens) / (tok/s x agents) + new prefill tokens / prefill rate + tool time; prompt ~1M tokens/task (97% prefix cache).
           SWE-100 9 h to >1 day; SWE-10 1 to a few hours. Record estimate next to actual.

## Stand-in endpoint test (no device)
    python $E/mock_server.py --port 8011 --gold-patch <gold.patch for psf__requests-1142>   # CPU mock; --mode fail|fetch
Proven runs are in $R/test_gpqa10_mock, $R/test_swe_smoke_mock (resolved 1/1), $R/test_swe_fetch_mock (raw 1, audited 0).
