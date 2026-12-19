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
```
Each run writes a JSON next to its replies in `evals/results/` with score, 95% CI (Wilson for GPQA/SWE), wall time, tokens, the
full setup (sampling, thinking, caps, endpoint, dataset revision), per-level/domain breakdown; `logs/` has the console log.
Replies: GPQA `*.replies.jsonl` (content, reasoning, finish reason, token counts, response id); SWE per-task `.traj.json`;
tau2 `tau2-bench/data/simulations/<name>/results.json`. The server-side reply log must also be turned on (evals skill).
`mock_server.py [port] [gpqa|agent]` is a CPU mock endpoint used for the dry runs (all three runners were dry-run against it,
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
