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

1. GPQA data is gated; it was fetched later with the host's HF login to `$EVALS_WORK/data/gpqa_diamond.csv`
   (revision 83022cef, 198 rows). The 10 record ids/rows of tasks.json match it, and the levels reproduce the
   published 52 easy / 62 hard undergraduate / 82 hard graduate / 1 post-graduate / 1 unrated, and all 10 tasks.json
   labels, with: level = mean of the two expert ratings (labels carry a text suffix), with .5 ties going to the odd
   level (1.5 -> easy, 2.5 and 3.5 -> hard graduate). Domains 93/86/19. Tooling is also tested on a synthetic CSV
   (`tests/fake_gpqa.py`).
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
python3 evals/run_eval.py aime30   --endpoint http://127.0.0.1:8000/v1           # 30 x K=4 samples [--k 4]
python3 evals/run_eval.py mmlupro  --endpoint http://127.0.0.1:8000/v1           # 420 items [--n 420], --n 0 or mmlupro-full: 12032
python3 evals/run_eval.py mmmlu    --endpoint http://127.0.0.1:8000/v1           # 280 items [--n 280]
python3 evals/run_eval.py --estimate --tok-s 25 --concurrency 16
python3 evals/run_eval.py --estimate --total-tok-s 290 --concurrency 16
bash evals/tests/run_mock_tests.sh        # whole tooling against a mock server, ~1.5 min, needs Docker + the 2 SWE images
bash evals/tests/run_qa_mock_tests.sh     # AIME / MMLU-Pro / MMMLU / BBEH only (no Docker), ~20 s; run_mock_tests.sh calls it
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

## AIME 2026, MMLU-Pro, MMMLU (added 2026-12-19)

Three evals with a score on the card, single-turn, scored without a judge. Runners `aime.py`, `mmlupro.py`,
`mmmlu.py` share `qa_runner.py` (gpqa.py's request loop and retries, `replies.jsonl` with full content, reasoning,
prompt, usage and finish reason, resumable; `result.json` with score, 95% interval, n, wall time, token stats, finish
reasons, capped and unparsed counts). `scan.py --kind aime|mmlupro|mmmlu` reads their replies. Data is fetched and
checked by `prep_data.py` (run it with a pyarrow venv, `-I`); every data dir has `SOURCE.json` (URL, revision,
sha256 per file, checks).

| Data | Source, revision | Checks |
|---|---|---|
| `data/aime_2026_d61f4868/aime_2026.jsonl` | huggingface.co/datasets/MathArena/aime_2026 @ d61f486805306e6e6b5913504c07763a99e1b112 (last modified 2026-10-19), ungated | 30 problems, idx 1-15 AIME I, 16-30 AIME II, answers int 0-999 |
| `data/mmlu_pro_b189ec76/{test,validation}.jsonl` | huggingface.co/datasets/TIGER-Lab/MMLU-Pro @ b189ec765aa7ed75c8acfea42df31fdae71f97be (2026-05-02), ungated | test 12032 rows, 14 categories, 3-10 options (9981 have 10); validation 70 (5 CoT examples per category) |
| `data/mmmlu_325a01dc/test/mmlu_<LANG>.csv` | huggingface.co/datasets/openai/MMMLU @ 325a01dc3e173cac1578df94120499aaca2e2504 (2024-10-16), ungated | 14 languages x 14042 rows x 57 subjects, rows index-aligned across languages; SW-KE / YO-NG label 2 subjects as `college_mathematics_test.csv_sw-KE.csv` etc. (normalised to the MMLU name) |

**What the card and the report say (all three).** Card "Benchmark Results" and report Table 5, Gemma 4 12B: "MMLU
Pro 77.2%", "AIME 2026 no tools 77.5%", "MMMLU 83.4%". Report Table 5 caption: "All models are in thinking mode
unless explicitly stated" (none of the three is marked otherwise). Report section 4.2 cites MMLU-Pro (Wang et al.,
2024b) and nothing else on these evals. Card "Best Practices": "Use the following standardized sampling
configuration across all use cases: temperature=1.0, top_p=0.95, top_k=64". The report (arXiv:2607.02770 v2, full
text in `$EVALS_WORK/card/report.txt`), the card and a web search (2026-12-19: ai.google.dev model card, deepmind.google
Gemma 4 page) give **no prompt, samples per item, output cap, answer extraction, few-shot count, subset or language
list** for any of the three. One inference: every AIME 2026 entry in the table (89.2, 88.3, 77.5, 42.5, 37.5, 20.8) is
a multiple of 1/120 (77.5 = 93/120), and none fits 30 or 60 trials, so the card averaged a multiple of 4 samples per
problem, as MathArena does (4 runs). Everything else below is our choice.

Pins shared by all three (as GPQA): chat completions, one user message, no system prompt, `chat_template_kwargs
{"enable_thinking": true}`, temperature 1.0, top_p 0.95, top_k 64, max_tokens 65536, streaming off, concurrency 16.
The answer is read from the visible answer only (`content`; a raw thought channel that never closed counts as no answer);
no answer, a capped reply or an out-of-range answer counts as wrong.

### AIME 2026 (`aime30`, card 77.5)

| | Card | Ours | Reference harness (MathArena) |
|---|---|---|---|
| Problems | "AIME 2026", 30 assumed | all 30 (I + II) | same 30 |
| Tools | "no tools" | none | none |
| Prompt | not published | MathArena's: `Put your final answer within \boxed{}.\nThe answer is an integer between 0 and 999 inclusive.\n\n{problem}` (`configs/competitions/aime/aime_2026.yaml`, joined as in `runner.py`, commit d98156fa) | same |
| Samples | multiple of 4 per problem (inferred above) | K = 4 (`--k`) | 4 |
| Sampling | card's general advice | temperature 1.0, top_p 0.95, top_k 64 | per model provider |
| Cap | not published | 65536 output tokens | per model |
| Extraction | not published | last `\boxed{}`/`\fbox{}` (nested braces; `\text{}`, `{,}`, `^\circ`, `x = N` handled; a non-integer box is wrong), else last "answer is N" / "Answer: N", else the last integer on the last line | MathArena parser (boxed, more LaTeX normalisation) |
| Score | % | mean over 120 replies; 95% CI cluster-robust by problem (mean +- 1.96 SE, SE from per-problem sums); also pass@4, maj@4 (tie: first answer seen), per-run accuracy, AIME I / II | mean over runs |

Differences: prompt, cap and extraction may differ from Google's; the dataset revision (2026-10-19) postdates the card
(the problems are fixed, only LaTeX could differ). With 30 problems the interval is wide (about +-10 points), so only a
gap of more than ~10 points from 77.5 says anything.

### MMLU-Pro (`mmlupro`, `mmlupro-full`, card 77.2)

| | Card | Ours | Official (TIGER-AI-Lab/MMLU-Pro `evaluate_from_api.py` @ f418b116) |
|---|---|---|---|
| Items | not published (the benchmark is the 12032-row test split) | 420 = 30 per category x 14, seeded (20261219) per category; `--n 0` / `mmlupro-full`: all 12032 | all 12032 |
| Prompt | not published | official format, **0-shot**: `The following are multiple choice questions (with answers) about {category}. Think step by step and then output the answer in the format of "The answer is (X)" at the end.\n\nQuestion: ...\nOptions: A. ...\nJ. ...\nAnswer: Let's think step by step.\n\n` (`--shots 5` adds the official 5 CoT examples from validation) | same, 5-shot CoT |
| Sampling | card's general advice | card | temperature 0, max_tokens 4000 |
| Extraction | not published | last `answer is (X)`, then last `Answer: X`, `\boxed{X}`, a bare letter on the last line; letters past the item's options are no answer | first `answer is \(?([A-J])\)?`, then `.*[aA]nswer:\s*([A-J])`, then the last stand-alone A-J anywhere, then a **random letter** |
| No answer | | wrong | random guess (adds about 1/10 of the unparsed share) |
| Score | % | mean over items (micro-average) with Wilson CI; per category; and the per-category accuracies weighted by the full test set's category sizes (`weighted_to_full_test_set`, the estimate of the full-set micro-average) | micro-average over 12032 |

Differences: 0-shot instead of the official 5-shot (thinking models are usually run 0-shot; 5 shots add a few thousand
prompt tokens per item); the official harness is greedy with a 4000-token cap, which would cut thinking; the subset has
equal items per category, so its plain mean is a macro-like average: compare `weighted_to_full_test_set` with 77.2 as
well (math, physics, chemistry, law and engineering are 49% of the full set). Revision b189ec76 includes the 2026-01-18
fix of leading spaces in options; the card may have used an earlier revision. Interval at n = 420: about +-4 points.

### MMMLU (`mmmlu`, card 83.4)

| | Card | Ours | Reference (openai/simple-evals `mmlu_eval.py` + `common.py` @ 652c89d0, the code the MMMLU README points to) |
|---|---|---|---|
| Items | not published (14 languages x 14042) | 280 = 20 per language; subjects dealt out from a seeded permutation of the 57 so each language gets 20 different subjects and each subject appears 4-5 times; question drawn with a seed per (language, subject); each language's own translation | all rows per language (or `num_examples` drawn with `random.Random(0)`) |
| Languages | not published | the 14 of MMMLU (AR-XY BN-BD DE-DE ES-LA FR-FR HI-IN ID-ID IT-IT JA-JP KO-KR PT-BR SW-KE YO-NG ZH-CN), no English | per language |
| Prompt | not published | simple-evals `QUERY_TEMPLATE_MULTICHOICE` (English instruction, `Answer: $LETTER`, `A) ...`), translated question and options | same |
| Sampling | card's general advice | card | sampler default |
| Extraction | not published | simple-evals `normalize_response`, its 42 multilingual "Answer:" patterns and the Arabic / Bengali / full-width letter mapping, **last** match in the reply; ours also accepts `(B)` and rejects a letter that starts a word (`Antwort: Die ...` is not D); then gpqa.py's patterns | first pattern in list order that matches, first occurrence |
| Score | % | mean over items (= mean over languages, equal allocation), Wilson CI, per language | per-language means |

Differences: subset (interval about +-4.5 points at n = 280, about +-17 per language at 20), last-match extraction and
the two stricter / looser letter rules above; the card's language set and averaging are unknown (if it averaged over
languages it matches ours).

### Expected cost (decode-bound, 290 tok/s aggregate at 16 concurrent; `run_eval.py --estimate --total-tok-s 290`)

| Eval | Requests | Output tokens per request (estimate) | Tokens | Ideal | Expected wall |
|---|---|---|---|---|---|
| aime30 (K = 4) | 120 | ~18K (thinking models 15-20K on AIME; caps possible) | ~2.2M | 2.1 h | 2.5-3 h (the last long samples run at low concurrency) |
| mmlupro (420) | 420 | ~4K (this model's GPQA mean is 12.7K; MMLU-Pro items are shorter) | ~1.7M | 1.6 h | 1.7-2 h |
| mmmlu (280) | 280 | ~3K | ~0.8M | 0.8 h | 0.8-1 h |
| mmlupro-full | 12032 | ~4K | ~48M | 46 h | not planned |

Replace the per-request estimates with the measured `completion_tokens` from the first run.

## LiveCodeBench v6 (`lcb`, card 72.0, added 2026-12-19)

Runner `lcb.py` (generation through `qa_runner.py`; `replies.jsonl` as the other single-turn evals, with the
extracted code in `pred` and `correct: null`), grader `lcb_grade.py` + `lcb_sandbox.py` (a separate pass over
`replies.jsonl`, one Docker container per reply; `grades.jsonl`, resumable), `scan.py --kind lcb`.

**What the card and the report say.** Card "Benchmark Results", Gemma 4 12B Unified column: "| LiveCodeBench v6 |
80.0% | 77.1% | 72.0% | 52.0% | 44.0% | 29.1% |". Report (arXiv:2607.02770 v2) Table 5: "LiveCodeBench v6 80.0 77.1
72.0 52.0 44.0 29.1", caption "Performance comparison of Gemma 3 27B and Gemma 4 models on diverse benchmarks. All
models are in thinking mode unless explicitly stated." The report's only other mention is the citation "N. Jain, A. Gu,
W.-D. Li, F. Yan, T. Zhang, S. Wang, A. Solar-Lezama, K. Sen, and I. Stoica. Livecodebench: Holistic and contamination
free evaluation of large language models for code. In International Conference on Learning Representations, volume
2025, pages 58791–58831, 2025." Section 4.2 ("Static benchmarks") describes Table 5 without setup details. The report
gives the pre-training data "cutoff date of January 2025". Card "Best Practices": "Use the following standardized
sampling configuration across all use cases: temperature=1.0, top_p=0.95, top_k=64". **Not stated anywhere (card,
report full text, web search 2026-12-19, deepmind.google Gemma 4 page): the problem window or release, the number of
problems, samples per problem, the metric (pass@1 assumed: LCB's standard), prompt, output cap, test timeout or
harness.**

**Window (our choice).** "v6" names the LCB release `release_v6` (problems May 2023 - April 2025, 1055 problems,
`test.jsonl`..`test6.jsonl`). Model cards that report "LiveCodeBench v6" for thinking models use a recent window of it
so the problems postdate training; the most common label is "LiveCodeBench v6 (25.02-25.05)" (e.g. the
Qwen3-235B-A22B-Thinking-2507 card, which also states an 81,920-token output length for coding tasks). We use that
window: contest_date in [2025-02-01, 2025-05-01] (the official `--start_date/--end_date` filter, inclusive, end at
00:00), **131 problems: 31 easy / 39 medium / 61 hard; 82 AtCoder (stdin) / 49 LeetCode (functional); 5198 tests**.
It starts after the report's January 2025 data cutoff. Another convention (Kimi K2 card: "LiveCodeBench v6 (Aug 24 -
May 25)") is available with `--start-date 2024-08-01` (tests for every problem dated from 2024-08-01 are decoded).

| Data | Source, revision | Checks |
|---|---|---|
| `data/lcb_code_generation_lite_0fe84c39/` (`test*.jsonl` as downloaded; `index.jsonl`; `tests/<question_id>.json`) | huggingface.co/datasets/livecodebench/code_generation_lite @ 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 (2025-06-05 "fix typos", the head; `release_v6` was added 2025-04-21 in 819a13a5, and the six jsonl files and `code_generation_lite.py` are byte-identical there per the HF API: only README changed since), ungated | sha256 of all six jsonl equal the HF LFS sha256; `code_generation_lite.py` (read as text, never run) maps `release_v6` to the six files; 1055 rows (400/111/101/101/167/175), 1055 unique ids; every problem's public + private tests decode (private: base64 -> zlib -> a pickle holding one str, checked against a str-only opcode allowlist and loaded with globals refused, then JSON: 28254 tests); one test type per problem; functional iff starter code and `func_name`; window 131 = 31/39/61 |
| `data/lcb_runner_ref_28fef95e/` | github.com/LiveCodeBench/LiveCodeBench @ 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 (2025-07-16): `testing_util.py`, `compute_code_generation_metrics.py`, `pass_k_utils.py`, `prompts/code_generation.py`, `extraction_utils.py`, `lm_styles.py`, `benchmarks/code_generation.py`, `runner/parser.py` (text only, the reference for our port) | |

| | Card | Ours | Official lcb_runner @ 28fef95e |
|---|---|---|---|
| Problems | "v6", window not published | release_v6, 2025-02-01..2025-05-01 (131); default run: **100, stratified by difficulty in proportion to the window (24 easy / 30 medium / 46 hard), seeded (20261219) per difficulty**; `--n 0`: all 131 | `--release_version`, `--start_date/--end_date` |
| Samples | not published | K = 1 (`--k`); pass@1 = mean over problem x sample replies | `--n 10` default; pass@1 = mean over problems of correct/n |
| Prompt | not published | `LMStyle.OpenAIChat`: system `SYSTEM_MESSAGE_GENERIC` ("You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."), user `### Question:\n{content}\n\n### Format: {stdin or starter-code instruction}\n```python\n{starter code or # YOUR CODE HERE}\n```\n\n### Answer: (use the provided format with backticks)\n\n` | same for OpenAI-style chat models (Gemini styles put the system text in the user turn) |
| Thinking, sampling | thinking on; card's general advice | thinking on (`enable_thinking`), temperature 1.0, top_p 0.95, top_k 64 | temperature 0.2, top_p 0.95 defaults |
| Cap | not published | 65536 output tokens | `--max_tokens 2000` default (set per model for reasoning models) |
| Stop | not published | none | `--stop ###` default (would cut a thinking model) |
| Code extraction | not published | official `extract_code` on the visible answer (thinking excluded): text between the last two lines containing ```; none = fail; a capped reply has no answer = fail | same on the model output |
| Tests | not published | all public + private tests, public first | same (`get_evaluation_sample`) |
| Execution | not published | ported `testing_util.run_test` + `check_correctness` (`lcb_sandbox.py`): official import header, stdin mock with `sys.stdin.buffer`, `__main__` unwrapping into `wrapped_function`, SIGALRM 6 s per test, early exit at the first failure, `reliability_guard`, `sys.set_int_max_str_digits(50000)`, global timeout (6+1) x tests + 5 s (all tests -1) | same, in a local `multiprocessing` process |
| Comparison | | stdin: output and expected `.strip()`, split on `\n`, each line `.strip()`; same line count; per line exact, else every whitespace token as `Decimal` and lists equal (exact, no tolerance). Functional: `Solution().{fn}(*[json.loads(line) for line in input])` with a tuple result turned into a list, `== json.loads(expected)` | same |
| Sandbox | | each reply in its own container: `python:3.11-slim@sha256:d53230ba...` (Python 3.11.18; numpy 2.2.6 mounted read-only, as the official environment has numpy), `--network none --read-only --tmpfs /work --memory 4g --memory-swap 4g --cpus 1 --pids-limit 64 --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges`, script mounted read-only; host kill at the global timeout + 60 s; at most 4 containers, each started only while MemAvailable >= 40 GB + 4 GB | no container (the README warns to sandbox) |
| Score | % | pass@1 with a 95% CI clustered by problem (as AIME), per difficulty, per platform / test type, plus `weighted_to_window` (per-difficulty pass@1 x the window's difficulty shares) | pass@1, per difficulty |

Differences, in order of likely effect: (1) the window is our assumption (scores on other windows differ by several
points; older windows are easier but more contaminated); (2) a 100-problem subset with K = 1 has a 95% interval of
about +-9 points (all 131 x K = 1: about +-8; more samples shrink only the within-problem part); (3) the card's
prompt, cap and timeout are unknown: Google may have used its own harness; (4) the per-test limit is the official
6 s wall time on one CPU of this host inside a container (a slower host turns borderline solutions into TLE); (5) the
container has numpy but no other third-party packages (as the official environment); (6) memory is limited to 4 GB
per program (official: no limit); a program that needs more fails here.

Commands:

    $EVALS_WORK/venvs/swe/bin/python -I evals/prep_data.py --only lcb        # once: fetch, verify, decode (~1 min + 4.5 GB download)
    python3 evals/run_eval.py lcb --endpoint http://127.0.0.1:8000/v1        # generation (100 x K=1) then grading
    python3 evals/lcb.py --grade-only --out $EVALS_WORK/results/<run>         # (re)grade replies.jsonl, no server
    python3 evals/run_eval.py lcb --endpoint ... --no-grade                   # free the server sooner; grade later as above
    bash evals/tests/run_lcb_mock_tests.sh                                    # unit + sandbox + mock end-to-end tests

Expected cost: 100 requests x ~16K output tokens (an estimate from public reports: thinking models of this class
write ~10-20K tokens per LCB v6 problem, hard ones the most; 46 of the 100 are hard) = ~1.6M tokens = 1.5 h ideal at
290 tok/s aggregate, **about 2 h wall** with the tail (one 60K-token reply alone takes ~1 h at 16 concurrent). Grading
afterwards: ~1 s per container plus test time, 4 at a time: a few minutes for 100 replies. `--n 0` (131): ~2.6 h.
Replace the token estimate with the measured `completion_tokens` after the first run.

## BIG-Bench Extra Hard (`bbeh`, `bbeh-mini`, `bbeh-full`, card 53.0, added 2026-12-20)

Runner `bbeh.py` (through `qa_runner.py`: `replies.jsonl`, `result.json`, resumable), `scan.py --kind bbeh`,
unit tests `tests/test_bbeh.py`, mock end-to-end in `tests/run_qa_mock_tests.sh`.

**What the card and the report say.** Card "Benchmark Results", Gemma 4 12B Unified column: "| BigBench Extra Hard |
74.4% | 64.8% | 53.0% | 33.1% | 21.9% | 19.3% |". Report (arXiv:2607.02770 v2) Table 5 row: "Big Bench Extra Hard
micro avg 74.4 64.8 53.0 33.1 21.9 19.3", caption "Performance comparison of Gemma 3 27B and Gemma 4 models on diverse
benchmarks. All models are in thinking mode unless explicitly stated." The report cites "M. Kazemi, B. Fatemi, H.
Bansal, J. Palowitch, ... D. Jindal, P. Chen, et al. Big-bench extra hard. arXiv preprint arXiv:2502.19187, 2025." and
gives no other setup. **Not stated: full set or subset, prompt, samples, output cap, grader.**

**Metric: micro average.** The BBEH paper (arXiv:2502.19187 v2, 6 May 2025, Section 4) makes the harmonic mean its
primary metric: "we employ the (adjusted) harmonic mean as our primary evaluation metric for BBEH" with footnote "To
deal with zero values, we add a value of 1 to all accuracy numbers", and "For BBEH Mini, due to the small number of
examples per task, we adopt micro average"; Table 4 gives "The micro average performance of various models on BBEH".
The card's 53.0 is the micro average: (1) the report's row label says "micro avg"; (2) its Gemma 3 27B entry, 19.3, is
near the BBEH leaderboard's Gemma3 27b micro average (18.8 full set, 17.4 Mini) and far from its harmonic mean (4.9).
Whether Google ran all 4520 examples or BBEH Mini is not stated (the 19.3 vs 18.8 / 17.4 does not settle it).

**Data.** `$EVALS_WORK/data/bbeh_80d12ca9/` from github.com/google-deepmind/bbeh @
80d12ca916b7158f22293fcf3144f4d3d854d4be (2025-05-06, head of main: "Adds leaderboard and data for BBEH Mini, 2- Adds
notes about the duplicates that were found"), raw files from raw.githubusercontent.com, each file's git blob sha1
checked against the commit's tree (GitHub API); sha256 of every file in `SOURCE.json` (`prep_data.py --only bbeh`).
23 task directories, **4520 examples (200 per task, disambiguation_qa 120)**, BBEH Mini 460 (20 per task, each mapped to
its full-set example). The paper (arxiv.org/pdf/2502.19187, v2, sha256 9738f4c1...) and its text are in
`paper_2502.19187v2/` there. `bbeh/evaluate.py` is kept as text (parsed by the unit test, never run). Known data faults, kept
as in the official set and scores: linguini has 7 examples with the same input and 7 different targets ("We have found
that there are 7 duplicate (and problematic) examples in our set, due to issues in post-processing the original
dataset."), spatial_reasoning one duplicate; 11 linguini targets end in '.', which the official grader can never match
(it strips a final '.' from the prediction only): 1 of them is in the default 460.

| | Card | Ours | Official (paper + `bbeh/evaluate.py`) |
|---|---|---|---|
| Examples | not stated | **seeded 20 per task (460)**, `random.Random(sha256(seed:task))` per task, seed 20261219 (`--per-task N`; `bbeh-full` / `--per-task 0`: 4520; `bbeh-mini` / `--mini`: the official Mini 460) | 4520 (BBEH) or 460 (Mini) |
| Prompt | not stated | example `input` + blank line + the paper's suffix verbatim, one user turn, no system turn | Appendix C: "For all of our problems, we added the following suffix to the text of the question ...": "Think step by step, and when you provide the final answer, please use the prefix "The answer is:" without any modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)"." Separator not stated |
| Thinking, sampling | Table 5: thinking on; card "Best Practices": temperature 1.0, top_p 0.95, top_k 64 "across all use cases" | thinking on (`enable_thinking`), temperature 1.0, top_p 0.95, top_k 64 | API defaults of each model |
| Cap | not stated | 65536 output tokens; capped = wrong | not stated |
| Samples | not stated | 1 per example | 1 |
| Extraction and matching | not stated | verbatim port of `evaluate.py` (`extract_answer`, `strip_latex`, `fuzzy_match`, `preprocess_sample`, `preprocess_reference`; the unit test checks each function's syntax tree equals the official file's and runs its 8 examples) on the visible answer (the server's reasoning parser removes thinking; a thought channel that never closed = wrong) | `evaluate_correctness(model output, target)` |
| Score | "micro avg" % | micro average over replies with a Wilson 95% CI (the card comparison), the same weighted to the full set's task sizes (`micro_weighted_to_full_set`, what the full-set micro average would be), per-task accuracy and CI, the official harmonic mean `23 / sum 1/(acc% + 1)` with a percentile bootstrap 95% CI (2000 resamples within tasks); diagnostics: replies without any official prefix, capped per task, a lenient re-grade (case-insensitive prefix, markdown stripped) showing format-only losses | harmonic mean (BBEH), micro average (Table 4, Mini) |

The official grader, as written (pinned by unit tests): prefixes "The answer is:", "The final answer is ", "The final
answer is: ", "The answer is " are tried in that order, each found one splits what is left and keeps the last part; with
no prefix the whole answer's first line is compared; case-sensitive prefixes; lower-casing, ', ' -> ',', '**' removed,
first line, one trailing '.' removed; `$...$`, `boxed{}`, `text{}`, `texttt{}` unwrapped only when they end the answer;
match if equal, '(x)' vs 'x', equal as floats, equal without single quotes, one side in [ ], or a trailing '?'. The
paper's prose ("removing single or double quotes or brackets from the beginning and end") is looser than the code; we
follow the code. A reply in markdown such as "**The answer is:** (A)" fails it (a leading space survives); the lenient
diagnostic counts these.

Differences, in order of likely effect: (1) a 460-example subset: the micro average's 95% interval is about +-4.6
points (all 4520: about +-1.5); (2) the card's prompt, cap, extraction and whether it used BBEH Mini or all 4520 are
unknown (Google may have used its own grader; a stricter or looser extraction moves scores by the format-loss share,
which `lenient_diagnostic` measures); (3) equal per-task counts weight disambiguation_qa 1/23 instead of 120/4520
(`micro_weighted_to_full_set` corrects it; the difference is a few tenths of a point); (4) the question-suffix
separator (blank line) is ours; (5) the harmonic mean from 20 per task is noisy and biased low (a task at 0/20 pins
it), so compare it with the paper's numbers only for a full run.

Commands:

    $EVALS_WORK/venvs/swe/bin/python -I evals/prep_data.py --only bbeh       # once: fetch, verify (git blob sha1), convert (~10 s)
    python3 evals/run_eval.py bbeh --endpoint http://127.0.0.1:8000/v1       # 460 (20 per task) [--per-task N] [--concurrency 16]
    python3 evals/run_eval.py bbeh-mini --endpoint ...                        # the official BBEH Mini (460)
    python3 evals/bbeh.py --mini --mini-per-task 6 --endpoint ... --out DIR  # first 6 of each task of the Mini (138)
    python3 evals/run_eval.py bbeh-full --endpoint ...                        # all 4520 (~2 days; not planned)
    bash evals/tests/run_qa_mock_tests.sh                                     # includes BBEH unit + mock end-to-end

Expected cost: no public per-reply token counts for BBEH with a thinking model of this class. Scaled from this
model's measured means (MMLU-Pro 5.2K, GPQA 12.7K, AIME 16.5K tokens per reply): BBEH mixes long state tracking
(object counting, shuffled objects, multistep arithmetic, dyck, buggy tables, zebra puzzles; prompts up to ~4K tokens)
with short judgement tasks (NYCC, causal understanding, hyperbaton); assume **~11K mean (8-16K)**. 460 x 11K = ~5.1M
tokens = **4.8 h ideal at 290 tok/s aggregate (3.5-7 h), about 5-5.5 h wall** with the tail. `--per-task 10` (230):
about half. Replace the estimate with the measured `completion_tokens` (the running mean after the first ~50 replies
is a good guide; `result.json` `completion_tokens`).

Measured (release 9e3b32d36df, 12-20): **mean 19.6K tokens per reply** (median 18.5K, p90 35.3K, 7 of 138 capped at
65,536), ~270 tok/s aggregate at 16 running: the full Mini is ~9.5-10 h, not 5. The run was cut to the first 6 of
each task (`--mini-per-task 6`, 138 replies, 2.4 h + the first 1.2 h of the full run, whose replies it reused).

## MRCR 8-needle up to 128K (`mrcr.py`, card "MRCR v2 8 needle 128k (average)" 43.4, added 2026-12-20)

**What the card says.** Card "Benchmark Results", Long Context, Gemma 4 12B Unified: "| MRCR v2 8 needle 128k
(average) | 66.4% | 44.1% | 43.4% | 25.4% | 19.1% | 13.5% |". No setup is given. MRCR v2 is Google's own
multi-round co-reference set (Michelangelo, arXiv:2409.12640), not public.

**Ours.** The public counterpart openai/mrcr @ f4c69fae (HF dataset, MIT; its README: "inspired by the MRCR eval first
introduced by Gemini"): a long multi-turn conversation in which the same ask appears 8 times; the last user turn asks
to "Prepend <hash> to the i-th (1 indexed) <ask>". Files 8needle/8needle_{0,1}.parquet, saved in
`$EVALS_WORK/data/mrcr_f4c69fae/`. Bins as the dataset defines them, by o200k tokens of prompt + answer: [4096, 8192],
(8192, 16384], (16384, 32768], (32768, 65536], (65536, 131072] (our count gives 106 / 96 / 98 / 100 / 100 rows; the
README's own counter adds per-message overhead). "128k (average)" is read as the mean over these five bins with equal
weight, as Google reports MRCR averages up to a length. Grader: the README's `grade` verbatim (the reply must start
with the hash, else 0; then difflib SequenceMatcher ratio); `lenient_lstrip` strips leading whitespace first (a
diagnostic, not the score). The conversation is sent as its own chat messages; thinking on, card sampling,
max_tokens 32768 (the answer is one copied piece, 0.5–3K tokens), 10 samples per bin, seeded.

Differences: (1) data set (openai/mrcr vs Google's MRCR v2: different haystacks, needle generator and probably
scoring details), so the comparison is approximate; (2) 10 per bin (50) instead of 100 per bin; (3) Gemma tokens per
sample differ from the o200k count that defines the bins (the largest sample fits our 262,144 context).

    python3 evals/mrcr.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--per-bin 10] [--concurrency 16]
    python3 -m pytest -q --noconftest -c /dev/null evals/tests/test_mrcr.py
