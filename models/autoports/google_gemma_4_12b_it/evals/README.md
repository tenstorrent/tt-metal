# Evals for google/gemma-4-12B-it (served through vLLM, OpenAI-compatible)

Everything runs on CPU against an endpoint (`http://host:port/v1`); nothing imports ttnn. Data, venvs, logs and results live
under `/home/ttuser/bringup-gemma4-12b-p300/evals/` (venv: openai/mini-swe-agent/swebench 4.1.0; tau2venv + tau2-bench clone,
commit baea2cf). Task lists: the skill's `tasks.json` (fixed, reused for every recheck).

```
./run_eval.sh <eval> <base_url> <model_name> [runner args]
 gpqa10 | gpqa198            GPQA Diamond (10 recommended rows / all 198)   args: --concurrency 16 --max-tokens 32768 --thinking on|off
 swe-smoke | swe-short       psf__requests-1142 alone / that + pydata__xarray-3993   args: --workers --step-limit --cmd-timeout
 swe10 | swe100              first 10 / all of the SWE-100 list (optional; SWE-100 not required)
 tau2-pilot | tau2           3 tasks per domain / full base split (50 airline, 114 retail, 114 telecom)  args: --trials --concurrency --domains --num-tasks
 mmlupro-smoke | mmlupro     MMLU-Pro, 10 / 800 stratified questions (fixed task list)   args: --n --seed --concurrency 16 --max-tokens 32768 --thinking
 aime26-smoke | aime26       AIME 2026, 3 problems x 1 / 30 problems x 4 samples         args: --samples 4 --limit --concurrency 16 --max-tokens 32768
 mrcr-smoke | mrcr           openai/mrcr 8-needle, 2 / all 102 samples of the (64K,128K] Gemma-token bin   args: --bin 64k-128k|upto128k --n --concurrency 2
 bbeh-smoke | bbeh           BIG-Bench Extra Hard, 1 per task (23) / BBEH Mini (460)   args: --subset mini|full --tasks --limit-per-task --concurrency 16
```
MMLU-Pro, AIME, MRCR, MMMLU and BBEH also take `--out <tag> --resume` (keeps the replies already in `<tag>.replies.jsonl`, reruns errors only)
and write the GPQA reply layout, so `scan.py mmlupro|aime26|mrcr <replies.jsonl>` flags caps, empty answers, loops (MRCR: `no-hash`).
Each run writes a JSON next to its replies in `evals/results/` with score, 95% CI (Wilson for GPQA/SWE), wall time, tokens, the
full setup (sampling, thinking, caps, endpoint, dataset revision), per-level/domain breakdown; `logs/` has the console log.
Replies: GPQA `*.replies.jsonl` (content, reasoning, finish reason, token counts, response id); SWE per-task `.traj.json`;
tau2 `tau2-bench/data/simulations/<name>/results.json`. The server-side reply log must also be turned on (evals skill).
`mock_server.py [port] [gpqa|agent|mmlupro|aime|mrcr|bbeh]` is a CPU mock endpoint used for the dry runs (mmlupro/aime/mrcr modes print the
sampling + `chat_template_kwargs` each request really carries and make every 5th reply a capped non-answer; MMLU-Pro, AIME and MRCR were
dry-run against it, full sets included; GPQA, SWE and tau2 were dry-run against it too,
SWE including real Docker container + the swebench harness; the swebench harness was also checked with gold patch -> resolved).

## Setup chosen vs the card
| | chosen | card |
|---|---|---|
| sampling | temperature 1.0, top_p 0.95, top_k 64 (all evals, agent and user simulator) | same (Best practices section) |
| thinking | ON for GPQA, SWE agent and tau2 agent: `chat_template_kwargs={"enable_thinking": true}` (puts `<\|think\|>` at the start of the system turn; server needs a reasoning parser so reasoning is split from content; the extractor also strips `...<channel\|>` if not) | table does not say; tech report (arXiv:2607.02770) Table 5 caption: all models run in thinking mode unless stated. Tau2 per-domain in the report: airline 75.0, retail 77.6, telecom 54.4 (mean 69.0 = card; "average over 3" is over domains, not trials) |
| GPQA prompt | 0-shot CoT, "Answer: X" last line, choices shuffled with seed 1000+row, extraction = last `Answer: X` after the thinking block | not stated |
| GPQA cap | max_tokens 32768 (the accuracy_long context; prompt ~220) | not stated |
| SWE | mini-SWE-agent 2.4.6, text-based bash blocks (`swebench_backticks.yaml`, no server tool parser needed), step limit 250, 60 s/command, 16384 max tokens per call, open network, `swebench/sweb.eval.x86_64.*:latest` images, Verified rev c104f84; scored by swebench 4.1.0 harness; fetched-fix audit (git fetch/pull/clone, curl/wget github, pip install of the task package) reported as `resolved_audited` next to `resolved_raw` | no SWE score on the card: report without comparison |
| tau2 | tau2-bench `base` split, domains airline/retail/telecom, 1 trial, max_steps 200, agent thinking on; **user simulator = the served model itself, thinking off**; communicate-info scored by substring match (`--communicate-scorer substring`, tau2's original scorer; the current default is a gpt-5.5 semantic judge); retail NL assertions and the env-interface LLM = the served model, t=0, thinking off (`tau2_site/sitecustomize.py`: tau2's defaults gpt-5.4-mini / gpt-4.1 need an external key); infrastructure errors count as 0 and are reported | simulator, trials, thinking not stated |

Since fef5265782d the tau2 runner sends the agent's thinking of the current step's tool-call turns back (`--preserve-thinking on`, default), as the card asks; earlier tau2 runs dropped it.

Known differences: tau2 user simulator is Gemma-12B (no external API key in the environment: no OPENAI/ANTHROPIC key set), which
likely changes scores vs a stronger simulator (tau2's default is gpt-4.1); the thinking of previous turns is not echoed back to
the model in tau2/mini-SWE-agent history (the card says the same for non-tool turns, but asks to preserve thinking across tool-call
turns; litellm does not pass `reasoning_content` back) so tau2 tool-call turns lose their thinking. GPQA prompt/choice order differs
from whatever Google used. GPQA-10 (+-25-30 pts) cannot be compared with the card; GPQA-198 (+-6) can.

## MMLU-Pro, AIME 2026, MRCR: setup vs the card (column "Gemma 4 12B Unified")
All three: t=1.0, top_p 0.95, top_k 64, thinking ON (`enable_thinking: true`, the tech report's default), one user turn (MRCR: the
dataset's multi-turn conversation as sent), answer read from the content with the thinking block split off.
| | chosen | card | known differences |
|---|---|---|---|
| MMLU-Pro (`mmlupro.py`) | TIGER-Lab/MMLU-Pro test, rev b189ec765aa7 (2026-05-02); 800 of 12032 questions, stratified by the 14 categories proportional to size (largest remainder), seed 2026, ids in `evals/data/mmlupro/tasks_n800_seed2026.json` (smoke: `tasks_n10_seed2026.json`); 0-shot CoT, options `A) ..` with each question's own letters (83% have 10 options, the rest 3-9), last line `Answer: $LETTER`; max_tokens 32768; per-category score + Wilson CI | 77.2% | subset: Wilson CI ~+-2.9 pts at 77% (full set `--n 12032`, ~15x the time); Google's prompt/shots unknown (TIGER-Lab's own harness is 5-shot "The answer is (X)"); dataset revision Google used unknown |
| AIME 2026 (`aime26.py`) | MathArena/aime_2026 rev d61f48680530 (30 problems, 1-15 = AIME I, 16-30 = AIME II); problem + "Please reason step by step, and put your final answer within \boxed{}. The answer is an integer between 0 and 999 inclusive."; 4 samples per problem; score = mean over 120 samples (avg pass@1); Wilson over samples (too narrow: samples of one problem are correlated) and a problem-level cluster bootstrap CI (~+-10-15 pts); per-problem solve rates, histogram, pass@4; cap hits and capped non-answers counted (capped = wrong) | 77.5% ("no tools") | samples per problem and output cap Google used unknown (a 32K cap may cut long solutions that a larger cap would finish); dataset transcription is MathArena's |
| MRCR (`mrcr.py`) | openai/mrcr rev f4c69fae7cf8 (incl. the 2025-12-05 ground-truth fix), 8-needle files; samples binned by **Gemma tokens** (local tokenizer, chat template + answer, `evals/data/mrcr/tokens_8needle.json`) on the dataset's bin edges; default `--bin 64k-128k` = (64K,128K] = 102 samples (prompts 65.6K-130K, mean 94K tokens); `--bin upto128k` = all 492 samples of 4K-128K, reports the mean over samples and the mean of the per-bin means; grade = the dataset card's code (hash prefix else 0, then difflib SequenceMatcher ratio) on the whitespace-stripped reply (`score_raw` without strip); max_tokens 32768; CI normal approx + bootstrap; concurrency 2 | 43.4% ("MRCR v2 8 needle 128k (average)") | **different data**: Google's MRCR v2 is internal; openai/mrcr has GPT-4o-written haystacks, "return the i-th <format> about <topic>" with a required hash prefix, bins by o200k tokens (Gemma tokenizer: ~4.5 chars/token, about the same); Google's "128k (average)" is, as far as we know (Gemini 2.5 report convention, 128k average vs 1M pointwise), an average over context lengths up to 128K, which `--bin upto128k` mirrors; the default bin is only the hardest (64K,128K] slice and should score lower. Thinking not stated for MRCR on the card (ON here, per the tech report default). Treat any MRCR comparison as indicative only |

## BBEH (`bbeh.py`): setup vs the card ("BBEH" 53.0, column "Gemma 4 12B Unified")
| | chosen | card |
|---|---|---|
| data | github.com/google-deepmind/bbeh at commit `80d12ca916b7158f22293fcf3144f4d3d854d4be` (2025-05-06, "Adds leaderboard and data for BBEH Mini"), cloned to `evals/data/bbeh/repo`. Default `--subset mini` = the repo's own BBEH Mini (`bbeh/mini/data.json`, 460 = 20 per task x 23 tasks; it has no task field, so each row is matched to its task by input text, `evals/data/bbeh/tasks_mini.json`). `--subset full` = `bbeh/benchmark_tasks/*/task.json` (4520: 200 per task, DisambiguationQA 120); the repo notes 7 duplicate Linguini and 1 duplicate Spatial Reasoning rows, kept as released | subset not stated |
| prompt | the question + `\n\n` + the paper's suffix (arXiv:2502.19187 appendix "Suffix", verbatim): *Think step by step, and when you provide the final answer, please use the prefix "The answer is:" ... For example, "The answer is: (a)".* 0-shot, one user turn (the repo has no prompt code; the separator is ours) | not stated |
| grading | `bbeh/evaluate.py` of the pinned commit ported verbatim (`evaluate_correctness`: split on the last of "The answer is:", "The final answer is ", "The final answer is: ", "The answer is "; strip `$`, `\boxed{}`, `\text{}`, `\texttt{}`, trailing `.`; lower-case, `, `->`,`, drop `**`, first line; fuzzy match `(a)`~`a`, numeric equality, quotes, brackets, trailing `?`) on the content after the thinking block. `bbeh.py --selftest` runs the repo's 8 examples + 161 hand-written replies (6-8 per task) | Google's grader unknown |
| metrics | `score` = micro accuracy over samples + Wilson CI (the paper's metric for BBEH Mini); `harmonic_mean` = 23 / sum(1/(acc%+1)) over tasks (paper's headline for full BBEH; formula checked against the paper's Table 2: random 2.4, Gemma3 12B 4.5, o3-mini 44.8); `per_task_mean`; both with a within-task stratified bootstrap CI; per-task accuracy, Wilson CI, caps, no-prefix count, tokens | 53.0, metric not stated |
| sampling | t=1.0, top_p 0.95, top_k 64, thinking ON, max_tokens 32768, concurrency 16 | thinking on per tech report default |

Which number to compare with the card: unknown, so both are reported. 53.0 is most likely **micro accuracy on full BBEH**: the leaderboard (`repo/leaderboard.md`) lists Gemma3 12B at 4.5 harmonic / 16.3 micro (full) / 14.3 micro (mini), and the Gemma 3 report quoted BBEH in that micro sense as far as we know (not re-checked here); a harmonic of 53 would put a 12B model above o3-mini (high) at 44.8. So compare `score` (micro, mini) with 53.0, noting mini != full (mini micro differs from full micro by -3.8..+3.1 pts across the leaderboard rows) and the Wilson CI is ~+-4.5 pts at 460 rows. `--subset full` (~10x the time) gives the like-for-like number. The harmonic mean on mini (20 rows per task) is dominated by the weakest tasks and noisy; report it only with its CI.

Tokens: the paper gives no token counts for thinking models (only Gemini 2.0 Flash output lengths, Figure 4, ~7x BBH; it notes models running out of output tokens, e.g. Gemini 2.0 Flash on 25% of Shuffled Objects). Prompts are short (mean ~3.8K chars, max 16K = ~1K / ~4K tokens). Assumed mean ~10K output tokens per reply (GPQA measured 12.9K), with some 32K caps on Shuffled Objects, Multistep Arithmetic, Object Counting/Properties, Zebra => 460 x 10K = 4.6M tokens / ~600 tok/s = **~2-2.5 h incl. the tail** (range 1.5-4 h at 6-16K mean). bbeh-smoke (23 rows): tail-bound, ~15 min. Replace with the measured `tokens_mean`.

### Time estimates for these (aggregate ~600 tok/s at 16 concurrent = ~37 tok/s per request; MRCR prefill ~35 s per 128K prompt, decode ~40 tok/s per request)
- mmlupro (800): thinking length unmeasured on MMLU-Pro; assumed mean ~4K tokens (STEM 6-8K, law/history/psychology 1.5-3K; GPQA measured 12.9K mean) => 3.2M tokens / 600 = **~1.5 h** (range 1.1-2.5 h at 3-7K mean). mmlupro-smoke: tail-bound, ~5-15 min.
- aime26 (30 x 4 = 120): assumed mean ~18K tokens (hard math, some 32K caps) => 2.2M / 600 = ~1 h + tail (a 32K reply alone takes ~15 min at 37 tok/s) => **~1.2-1.5 h** (range 0.8-2 h). `--samples 8` doubles it.
- mrcr (102 samples, mean prompt 94K): prefill ~26-35 s each, ~50 min of prefill in total; output = ~500-token answer + thinking (assumed ~1.5K) => ~50 s decode each. At concurrency 2 the prefill of one request and decode of the other overlap only partly: ~50-80 s per sample => **~1.5-2.5 h** (up to ~4 h if thinking runs ~8K). Each request holds up to 130K + 32K tokens of KV; 2 of them fit the ~4x128K pool.
- mrcr `--bin upto128k` (492 samples, 18.6M prompt tokens): ~1-1.5 h prefill + ~1M output tokens; at `--concurrency 4` (most prompts are short) **~3-5 h**.
Replace these with the measured tokens/reply from the smoke runs (`tokens_mean` in the result JSON).

## Time estimates (assumed 30 tok/s per user, 8-16 concurrent users => ~240-480 tok/s aggregate; measure and replace)
- GPQA-10: ~10 answers x median ~12K tokens (p90 ~45K) at 10 concurrent: the longest answer sets it, ~45K/30 = ~25 min (max ~50 min at the 32K cap+).
- GPQA-198: ~198 x ~14K = ~2.8M output tokens / ~360 tok/s = ~2.2 h at 12 users (longest tail adds ~25 min); 5-13 h per skill facts if slower.
- SWE short (2 tasks): the easy task ~40 calls, the hard one ~55-100 calls with 50K+ contexts: ~1-3 h, bounded by prefix reuse.
- tau2 (guess to be replaced by the 3-task pilot, no published token counts exist): per task ~20 agent calls (telecom ~40) with thinking ~1K tokens each
  + user simulator ~100 tokens per turn => ~20-25K output tokens/task; prompts 5-15K tokens re-sent each call (prefix cache).
  1 trial = 278 tasks x ~22K = ~6M output tokens: ~6M/360 = ~4.6 h at 12 users (range 3-9 h incl. prefill and long tails). 2 trials ~9-10 h,
  4 trials ~19 h. **Recommendation: run 1 trial of all 3 domains (fits a 10-15 h window); add a second trial only if the pilot measures < ~15K tokens/task.**
  Concurrency 12 needs KV for 12 conversations of up to ~30K tokens. The 3 domains can be run as separate invocations (`--domains`) in any order; `--auto-resume` is on.
  Telecom is the hard domain (card 54.4); run it first if time is short, it is also the longest.

## Open points
- Check the served chat endpoint returns `reasoning_content` split (reasoning parser) and that `chat_template_kwargs` is accepted; the GPQA runner works either way.
- If the server's max top_k is below 64, serve at the bound and record it (vllm-serving skill); the runners pass top_k=64 via `extra_body`.
- The tau2 pilot (`./run_eval.sh tau2-pilot ...`) should be run once served to get real tokens/task before committing the 10 h window.
