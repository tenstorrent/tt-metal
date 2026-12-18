# Qwen4-35B-A3B evals: GPQA (gpqa10, gpqa198) and DeepSWE (deepswe-short, deepswe113)

Runners for any OpenAI-compatible server (the vLLM server of this port, or any stand-in). They import no ttnn and do not touch
`/dev/tenstorrent`. Python: `evals/.venv` (mini-swe-agent 2.4.6, openai, pandas, huggingface_hub; nothing installed into `python_env`).

    cd models/autoports/qwen_qwen4_35b_a3b/evals
    PY=.venv/bin/python

| file | what |
|---|---|
| `gpqa_run.py` | GPQA runner: `--eval gpqa10` (the 10 questions in `tasks.json`) or `gpqa198` (GPQA Diamond, all 198) |
| `deepswe_run.py` | DeepSWE: `run` (agent + verifier), `oracle` (no model: reference patch / empty patch through the verifier), `prepull` (docker images) |
| `scan_replies.py` | after-eval scan of `replies.jsonl`: cut at cap, loops, stray tokens, foreign script, empty replies; DeepSWE command audit (git history, network fetches, /tests, /solution reads) |
| `mock_server.py` | stand-in server used to validate everything (no device, no model) |
| `tasks.json` | fixed task lists: gpqa10 (from the kit), deepswe-short (2 tasks) and deepswe113 (all 113, sorted by id) |
| `common.py` | card sampling, `/v1/models` check, request with retries, Wilson intervals |

## Setup (done once; HF login)
GPQA and DeepSWE are gated on Hugging Face. This host's login (`~/.cache/huggingface/token`, user `vladan-k`) has access to both;
`HF_HOME` points elsewhere so the runners read that token file themselves (`common.setup_env`). Datasets are cached under
`$HF_HOME=/home/vkovacevic/bringup-qwen4-p300/hf` (GPQA csv at revision 83022cef..., DeepSWE at 6d6f1344...).
Task images (113, `public.ecr.aws/d3j8x8q7/swe-bench-202605:<id>`) are pre-pulled with
`$PY deepswe_run.py prepull --eval deepswe113 --parallel 3` (idempotent; images share layers).

## Run: before each run the runners check `<base-url>/models` lists `--model` (default `Qwen/Qwen4-35B-A3B`); they exit otherwise.
Server side the evals need: thinking default (`reasoning_effort` high, `preserve_thinking`) from the chat template, a reasoning parser so
the answer is in `content` and the thinking in `reasoning`, max context large enough for 262144 new tokens (smaller is handled, see below),
and for DeepSWE `--mode tools` the tool-call parser (`--enable-auto-tool-choice --tool-call-parser <qwen4's>`). Use `--mode text` if there is none.
Turn the server's own request/response log on as the evals skill says; these runners keep their own reply log too.

### GPQA
    $PY gpqa_run.py --eval gpqa10  --base-url http://HOST:PORT/v1 --model Qwen/Qwen4-35B-A3B --out runs/gpqa10_<tag>  --concurrency 10
    $PY gpqa_run.py --eval gpqa198 --base-url http://HOST:PORT/v1 --model Qwen/Qwen4-35B-A3B --out runs/gpqa198_<tag> --concurrency 32
Resume: run the same command again (finished question/attempt pairs are skipped; `--retry-errors` redoes failed requests).
`--n-attempts N` samples each question N times (the card does not say how many it used; default 1). `--seed S` makes sampling seeded (default: unseeded, like the card).
`--concurrency` should be the batch the KV pool holds (`gpqa10`: 10 = all at once).
Sent on every request: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0,
`chat_template_kwargs {reasoning_effort: high, preserve_thinking: true}`, `max_tokens 262144` (card: reasoning up to 262,144 + final answer up to 131,072;
one `max_tokens` cannot split them). If the server answers 400 because prompt + max_tokens exceed its context, the request is resent once with the
max_tokens that fits and the record carries `clamped_max_tokens`.
Prompt: "Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' ... Think step by step before answering."
(simple-evals style; the card does not give its prompt). Choices are shuffled per question with a fixed per-question seed, so every rerun sees the same prompt.
Answer extraction reads the reply `content` only (never the thinking): the last `Answer: X` line (also `**Answer:** X`, `Answer: $\boxed{X}$`, "answer is (X)", `\boxed{X}`); none found = wrong.

Outputs in `--out`: `replies.jsonl` (one line per request: full request body, full response incl. `reasoning`, response id, finish reason, usage, seconds, gold, pred),
`results.json` (per-attempt rows without bodies), `summary.txt` (printed at the end: score with 95% Wilson interval pooled and per level and per domain, finish reasons,
unparsable count, token/second statistics), `config.<ts>.json` (every flag of each invocation: results from different flags are not comparable).

### DeepSWE
    $PY deepswe_run.py run --eval deepswe-short  --base-url http://HOST:PORT/v1 --out runs/deepswe_short_<tag> --concurrency 2
    $PY deepswe_run.py run --eval deepswe113     --base-url http://HOST:PORT/v1 --out runs/deepswe113_<tag>   --concurrency 8
    $PY deepswe_run.py run --tasks id1,id2 ...   # any subset;  --retry-infra reruns tasks that ended as infrastructure failures
Harness: mini-SWE-agent (v2.4.6; the harness DeepSWE's leaderboard used, via Pier) running on the host; every command runs with `docker exec` in the
task's image container (`--network none`, 2 cpus, 8 GB, as the tasks' `task.toml`: `allow_internet = false`). The agent loop is mini-swe-agent's
`DefaultAgent`; the model class posts to this server directly (card sampling as above, reasoning kept in the history = preserve_thinking).
Limits: wall time per task 5400 s (the tasks' own `agent timeout_sec`), 1000 model calls (wall time is the cap that bites), 600 s per shell command,
5 consecutive unparsable replies end the task, `max_tokens` 262144 with the context clamp above; a prompt beyond the server context ends the task as `ContextExceeded` (verified as it stands).
Scoring: when the agent submits (`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`) or hits a limit, the dataset's own verifier (`tests/test.sh` + `test.patch`, copied into the
container then) runs against the container's working tree (verifier timeout 1800 s); reward 1 = resolved. Score = resolved / tasks, infra failures counted as failures and listed
(the summary also gives the score without them), 95% Wilson interval.
Outputs in `--out`: `<task>/traj.json` (every message, reasoning and actions), `<task>/verifier.log`, `<task>/model.patch`, `<task>/result.json` (status pass/fail/infra,
exit status, calls, seconds), `results.jsonl`, `summary.txt`, `replies.jsonl` (every model response in full, with response id, per call).
Resume: same command again skips tasks with a result.json (infra ones only rerun with `--retry-infra`).
`--mode tools` (default) uses OpenAI tool calls (mini-swe-agent v2's default); `--mode text` asks for one ```mswea_bash_command block per reply (v1 style).

After any run: `$PY scan_replies.py runs/<dir>` (cut at cap, loops, stray tokens, foreign script, empty replies, and for DeepSWE every command touching git history, the
network, /tests or /solution; commands in passed tasks are flagged `_IN_PASSED_TASK` for the fetched-fix audit). What the scan cannot classify goes to fresh-context
subagents, one per failed task (evals skill).

## Expected wall time (evals skill facts.md; this port's rates decide)
- gpqa10: 30-60 min. gpqa198: skill says 5-13 h on a 1x4 QB2; this port targets 1x2 (p300), so expect the upper end or more. Estimate before starting:
  198 x ~14K output tokens (median 9-16K, p90 40-50K; ~3M tokens) / (measured aggregate served tokens/s at the chosen concurrency); the longest answers set the tail.
- deepswe-short (2 tasks): up to 90 min each plus verifier (1-20 min), run in parallel: about 1.5-2 h worst case. deepswe113: no figure in the skill;
  bounded by 113 x (90 min + verify) / concurrency, i.e. at most ~20 h at concurrency 8, less when tasks submit early; SWE-style tasks run 10-30K output tokens and
  0.6-4M prompt tokens summed over calls, ~97% from the prefix cache, so served speed there = prefix reuse + KV pool size (served-speed skill). Record estimate and actual.

## Known differences from the card's setup
The card states for GPQA only: thinking mode, default reasoning_effort high, sampling (T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0) and 86.9 on "GPQA"; for DeepSWE v1.1: 61.8, thinking mode,
that sampling. Everything else is not stated, so these are open:
1. GPQA harness, prompt, answer extraction, number of attempts per question, and output cap are unknown (we: simple-evals-style prompt, regex extraction, 1 attempt, 262144 cap). The card says "GPQA" without saying Diamond-198; we assume it.
2. DeepSWE agent, step/turn limit, network, max tokens and tool format are unknown. We use mini-swe-agent v2.4.6 (the leaderboard agent) with its default bash tool and our own DeepSWE prompt (adapted from its SWE-bench prompt: repo at /app,
   hidden tests, no network, submit by echo), network none (= `allow_internet=false` in the tasks), 5400 s / 1000 calls. The dataset README says leaderboard scores came from Pier running mini-swe-agent on Modal; we did not use Pier (its dependency resolution did not complete here) and run the agent on the host instead, with the commands executed in the container (same tool, same container filesystem, no network for the task).
3. Because the task containers have no network, the "fetched fix" audit of open-network setups is moot; `git log --all` style lookups in the image are still flagged by `scan_replies.py`.
4. One shell tool call per mini-swe-agent step as in v2 (parallel calls allowed); no card-specific "official built-in tools" of the Qwen cloud API.
5. `top_k`, `min_p`, `repetition_penalty`, chat-template kwargs are sent in the JSON body (vLLM extra params). If the device sampler cannot do top_k 20 the server must be widened rather than the recipe changed (evals skill); check the server log for ignored params before a long run.
6. A reply cut at `max_tokens` is scored as is (GPQA: no answer = wrong). The card's 262144/131072 split cannot be expressed as one `max_tokens`.
7. The GPQA difficulty labels are rebuilt from the dataset's validator ratings (reproduces the kit's counts 52/62/82/1 + 1 unrated); the gpqa10 labels come from `tasks.json`.
8. deepswe-short is not in the kit: chosen at setup, smoke = `anko-default-function-arguments` (go; smallest reference patch), hard = `kombu-single-active-consumer-priority` (python; 6-file reference patch; solvability by a model is NOT known).

## Validation results (2026-12-18, stand-in `mock_server.py`, no device; outputs kept in `runs/validate_*`, `runs/oracle_*`)
Run the mock: `$PY mock_server.py --port 18101 [--agent oracle|noop|bad] [--ctx-limit N] [--delay S]`, then point the runners at `http://127.0.0.1:18101/v1`.
- GPQA gpqa198 against the mock (answers by a per-question hash in 5 formats incl. a decoy earlier `Answer:` line, `reasoning` field, 47 truncated replies): the runner scored 117/198, the mock's own independent expectation is 117/198; gpqa10 5/10 = expected 5/10.
  Level counts reproduce the kit's (52/62/82/1/1); resume (rerun = 0 to run; 4 done + resume = 10), wrong `--model` refused, `--n-attempts 2 --seed 7`, context clamp (max_tokens 262144 -> 99791 under a 100000-token limit) and the reply log fields all checked.
- DeepSWE: `oracle` with the dataset's reference patch passes the real verifier in `--network none` containers on go, python (x3) and typescript images (anko, kombu, psd-tools, ink); with no patch the verifier gives fail (reward 0).
  Agent loop through the mock (scripted oracle agent applying the reference patch via base64 chunks, then submit): `deepswe-short` 2/2 resolved, `--mode tools` and `--mode text`; `bad` agent = fail; `--agent-timeout 2` -> exit `TimeExceeded` then verify;
  server down -> run refuses at the `/v1/models` check. Containers are named `qwen4p300-*`, labelled `qwen4p300-evals=1`, removed after each task (none left).
- Not validated (needs the real server): tool-call parsing of the real Qwen4 parser, `reasoning` field name round trip with the real server (the runner echoes back whichever of `reasoning` / `reasoning_content` the server returned), streaming/buffering of the server's own reply log, rust and javascript images (pulled by the full prepull; oracle on them not run yet).
