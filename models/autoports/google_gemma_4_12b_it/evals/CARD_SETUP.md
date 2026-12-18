# Card eval setup (google/gemma-4-12B-it, rev 43c9d014) and how the evals here match it

Searched 2026-12-18: the model card (README in the snapshot), the technical report (arXiv:2607.02770 v2, PDF read in
full), the HF model page and its eval-results PR, the Google launch blog, the developer guide, ai.google.dev /
gemma.ai documentation pages, deepmind.google. **The card does not publish the harness, prompts, trial counts, output
cap or the tau2 user simulator.** Everything not listed under "found" is our choice and is recorded below.

## Found (with source)

| Item | Value | Source |
|---|---|---|
| GPQA Diamond score | 78.8 (Gemma 4 12B "Unified") | card Benchmark Results table; report Table 5 |
| Tau2 score | 69.0 "average over 3" | card table; report Table 5 lists the three domains: airline 75.0, retail 77.6, telecom 54.4 -> (75.0+77.6+54.4)/3 = 69.0 exactly, so "3" is the domains |
| Thinking mode | Table 5 caption: "All models are in thinking mode unless explicitly stated" (only Gemma 3 27B is marked non-thinking). GPQA Diamond and Tau2 are not marked, so thinking was on | report Table 5 |
| How thinking is switched on | `<|think|>` at the start of the system turn; the chat template does it for `enable_thinking=true` (default false). Output: `<|channel>thought\n...<channel|>answer`. With thinking off the model still emits an empty thought block | card "Thinking Mode Configuration"; report Table 11; `chat_template.jinja` lines 186-195 |
| Sampling | temperature 1.0, top_p 0.95, top_k 64, "across all use cases" (the card does not say the benchmark table used it) | card "Best Practices"; `generation_config.json` |
| Thinking in multi-turn history | prior turns' thoughts are not sent back, except within a tool-call turn (thinking kept across tool calls) | card "Multi-Turn Conversations"; gemma.ai prompt-formatting page; template `thinking_gate` |
| Agent/tool format | native function calling, `<|tool_call>call:...<tool_call|>`; vLLM 0.32 has `gemma4` reasoning and tool parsers | report Table 11; vllm `reasoning/__init__.py`, `tool_parsers/__init__.py` |
| Card has no SWE-bench score | the table lists LiveCodeBench, Codeforces, Terminal Bench Hard (report only), Tau2 etc. but no SWE-bench | card, report |
| Eval-results PR | HF discussion #3 "Add GPQA Diamond evaluation result" by an HF staff member: no setup details, unmergeable | huggingface.co/google/gemma-4-12B-it/discussions/3 |

Not stated anywhere we could reach: GPQA harness and prompt, number of samples per question, max new tokens or thinking
budget, tau2 version, trials per task, tau2 user-simulator model, tau2 max steps, judge model. A third-party summary
(secondary) also notes the report names neither the pass metric nor the user simulator.

## What we run (pins; written to flags.json beside every result)

All runs: model `google/gemma-4-12B-it`, OpenAI chat completions, streaming off, `chat_template_kwargs
{"enable_thinking": true}`, temperature 1.0, top_p 0.95, top_k 64 (sent as extra body fields).
Server flags needed by the evals: `--reasoning-parser gemma4` (thinking returned in `reasoning`, answer in `content`),
`--enable-auto-tool-choice --tool-call-parser gemma4` (SWE and tau2 use tool calls), max model len well above the output
cap plus prompt, and the reply log on (vllm-serving skill).

| Eval | Harness | Pins chosen by us (card silent) |
|---|---|---|
| GPQA-10 / GPQA-198 | `gpqa.py`; rows of `gpqa_diamond.csv` @ revision 83022cef; choice order shuffled with seed 20261202 per record id | zero-shot prompt in the style of OpenAI simple-evals ("... last line `Answer: $LETTER` ... Think step by step"); one sample per question; max_tokens 65536; answer = last `Answer: X` in the visible answer (fallbacks `\boxed{}`, "answer is X"); no answer or capped = wrong; 95% Wilson interval, per level and domain |
| SWE short / SWE-10 / SWE-100 | mini-SWE-agent 2.4.6 (tool-calling bash agent, its swebench.yaml prompt), SWE-bench Verified @ c104f840, local images `swebench/sweb.eval.x86_64.<id>:latest`, verifier = SWE-bench harness 4.1.0 | step limit 250, wall limit 3 h per task, per-command timeout 60 s, max_tokens 32768 per call, open network (docker default bridge), thinking kept in history (`--keep-reasoning`), fetch audit (`swe_audit.py`) |
| Tau2 | tau2-bench v1.0.1 (commit fc0055dc, 2026-07-16; the 1.x line the card's July date matches; v2.0.0 changes prompts, judge and tasks), domains airline 50 + retail 114 + telecom 114 tasks (the `base` split), pass^1 per domain and their mean | agent max_tokens 32768, 1 trial, tau2 defaults: max steps 200, max errors 10, seed 300; see deviations |

SWE image tags (present locally, created 2026-08-13, after SWE-bench v4.1.0): `psf__requests-1142` ->
`swebench/sweb.eval.x86_64.psf_1776_requests-1142:latest` (id b2733e57feb4), `pydata__xarray-3993` ->
`...pydata_1776_xarray-3993:latest` (id 701fb2a4aa66). In both, `git rev-list --all ^HEAD` is empty (no commit
after the base commit, no remote, no tag beyond it), so `git log --all` cannot show the fix. Both images were pulled by
someone else on this host; we only read and run containers from them (never remove).

## What we cannot match

1. **GPQA data is gated and this host has no HF token** (`HF_HOME` has no token; `hf_hub_download` of
   `Idavidrein/gpqa` gives 401 GatedRepoError). A third-party public mirror was not used: downloading a gated
   dataset through a mirror was blocked as circumventing the gate, so the real GPQA runs wait for the owner to either
   put `gpqa_diamond.csv` (revision 83022cef...) at `$EVALS_WORK/data/gpqa_diamond.csv` (or pass `--csv`) or log in an
   HF account with access. The runner verifies the 10 record ids/rows of tasks.json against the CSV and refuses a
   mismatching file. Tooling is tested on a synthetic CSV with the same columns (`tests/fake_gpqa.py`).
   The difficulty-level mapping for the 198 (mean of the two expert ratings, rounded half up) could not be checked
   against the 52/62/82/1/1 counts without the file; the 10 task levels come from tasks.json.
2. GPQA prompt, samples per question and output cap are unknown (ours above); a different prompt moves the score by a
   few points. Capped answers are scanned; rerun capped ones at a larger cap only as a recorded fix.
3. Tau2: the card's user simulator is unknown (tau2's default is gpt-4.1; no external API key exists here and nothing
   private may leave the host), so the **user simulator is the same local model**, thinking off, temperature 0
   (tau2's default), max_tokens 2048. The NL-assertion judge (retail, 40 tasks with assertions) is the local model too
   (tau2 default gpt-4.1). A self-played user simulator is usually easier or noisier than gpt-4.1; the score is not
   strictly comparable with 69.0. Trials per task (card unknown): 1 here; v1.0.1 itself is the version the card may or
   may not have used.
4. tau2 drops the agent's thinking from the history; `tau2_run.py` re-attaches it (`reasoning_content`) for assistant
   messages after the last user message (the card's tool-call rule). Switch off with `--keep-reasoning 0`.
5. SWE: no card score exists; thinking-in-history inflates SWE contexts (set `--keep-reasoning 0` if KV runs short and
   record it).

## Commands (one each; `python3 run_eval.py ...` needs only the stdlib, runners use venvs under `$EVALS_WORK`)

Default `EVALS_WORK=/home/ttuser/bringup-gemma4-12b-p150/work/evals` (venvs core, swe, tau2; data; results; tau2 source).

```
python3 evals/run_eval.py gpqa10   --endpoint http://127.0.0.1:8000/v1 [--csv gpqa_diamond.csv]
python3 evals/run_eval.py gpqa198  --endpoint http://127.0.0.1:8000/v1 --concurrency 16
python3 evals/run_eval.py swe-short --endpoint http://127.0.0.1:8000/v1            # 2 tasks, 2 workers
python3 evals/run_eval.py swe10|swe100 --endpoint ... --concurrency 8
python3 evals/run_eval.py tau2     --endpoint ... --concurrency 16 [--num-trials 1] [--limit 3]
python3 evals/run_eval.py --estimate --tok-s 25 --concurrency 16
bash evals/tests/run_mock_tests.sh        # whole tooling against a mock server, ~1.5 min, needs Docker + the 2 SWE images
```
Results: `$EVALS_WORK/results/<UTC>_<eval>[_tag]/` with `flags.json` (all pins), runner files, `scan.json`
(`scan.py`: capped answers, garbled or foreign text, repetition loops, stray special tokens), `result.json`.
GPQA: `replies.jsonl` (full replies, response ids, token counts, finish reasons; resumable), `summary.json`.
SWE: `agent/*.traj.json`, `agent/preds.json`, `verify/verify.json`, `audit.json` (raw and audited solves).
Tau2: `<domain>/sim/results.json`, `summary.json`.

## Time and token expectations (estimate; replace with this model's measurements from the short evals)

Decode-bound estimate = tasks x output tokens / (served tok/s per user x concurrency); `run_eval.py --estimate`.
Output tokens per task are the evals-skill numbers from other models (GPQA median 9-16K, p90 40-50K; SWE median 13K,
p90 33K over ~45 calls; tau2 not in the skill: assumed ~25K per task, 20-40 agent calls with thinking).

| Eval | Tasks | Output tokens | 25 tok/s x 16 users | 40 tok/s x 16 |
|---|---|---|---|---|
| GPQA-10 | 10 | ~0.2M | 0.2-0.5 h (longest answer sets it: 50K tokens = 33 min at 25 tok/s) | same |
| GPQA-198 | 198 | ~3.2M (2-4M) | 2.2 h ideal, 3-6 h expected (tail of long answers, concurrency < 16 at the end) | 1.4 h ideal |
| SWE short | 2 | ~0.05M + ~2M prompt (mostly cached) | 1-3 h (the hard task has ~100+ calls) | 1-2 h |
| SWE-100 | 100 | ~1.3M + ~100M prompt tokens | 6-14 h at 8-16 workers; set by prefix reuse and prefill | 5-10 h |
| Tau2 (278 tasks, 1 trial) | 278 | ~7M (4-12M) + user simulator ~2M short replies | ~5 h ideal, 7-12 h expected | 3-8 h |

## Tau2 feasibility

Feasible here. Setup took under an hour of agent time: own venv (`venvs/tau2`, tau2 1.0.1 editable from
`src/tau2-bench` at the v1.0.1 tag, litellm 1.82.6), no API keys needed because agent, user simulator and the retail
judge all point at the local endpoint. Verified end to end against the mock server (all three domains, tool calls,
the judge, scoring, reasoning re-attachment). Cost: 278 tasks per trial (50 + 114 + 114), 1 trial; every simulation
makes 20-40 agent calls (growing prompts of 5-15K tokens, mostly prefix-cache hits) and about as many short user
simulator calls on the same server, so the KV pool has to hold ~16 agent sessions plus the simulator's. Budget:
7-12 h at 25-40 tok/s per user and 16 concurrent simulations fits a 10-15 h long-eval window; a second trial per task
does not. Risks: the self-played user simulator (above), thinking length inflating tokens per task, and the
per-request fixed seed tau2 sends (the server must accept `seed`).
