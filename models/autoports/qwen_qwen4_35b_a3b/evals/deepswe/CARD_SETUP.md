# Card setup for the Qwen4-35B-A3B evals, and the closest setup we run

Researched 2026-12-04. Copies of every source are under `work/evals/sources/` (card README, score.png, PR #47,
DeepSWE repo, leaderboard trial index `lb/trials.json`, `research/`).

## Where the scores come from
- Card chart: https://huggingface.co/Qwen/Qwen4-35B-A3B (README at snapshot 849378c8; image
  https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png). Panels: "DeepSWE v1.1 / Software
  Engineering" 61.8 and "GPQA / Graduate-Level Reasoning" 86.9. The chart has footnotes only for Terminal Bench,
  FrontierCode-AA, AA-Briefcase, AutomationBench (Artificial Analysis), APEX-Agents (Mercor), Work360 and
  ChartoGraphy. **No footnote, setting or harness is given for GPQA or DeepSWE.**
- The "Evaluation results" entries on the HF page (`.eval_results/gpqa.yaml` 86.9 "GPQA Diamond.",
  `.eval_results/deep-swe.yaml` 61.8 "DeepSWE v1.1.") are from an automated community PR,
  https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/47 (nielsr, open, not merged), read off the chart.
  `verified: false` (API: https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B?expand[]=evalResults).
- **The GPQA asterisk** is the Hub's marker for an unverified community result. It means the entry comes from an open
  PR and was not run in HF Jobs. Qwen did not mark the score with an asterisk. Docs: https://huggingface.co/docs/hub/eval-results.
  The Qwen3.8-27B and Qwen3.8-Flash-Next pages mark their entries the same way.
- No Qwen4 technical report exists. The Qwen4-Max blog (https://qwen.ai/blog?id=qwen4-max) renders in JavaScript, so
  its footnotes could not be read. A secondary source (https://llm-stats.com/blog/research/qwen4-max-launch) says
  "Alibaba's launch scores are at xhigh", but that refers to Qwen4-Max. Artificial Analysis
  (https://artificialanalysis.ai/models/qwen4-35b-a3b) shows no GPQA for this model and gives "Default effort | high".

## Card-level settings (apply to both evals unless stated)
| Setting | Card value | Source |
|---|---|---|
| Thinking | on by default; `reasoning_effort` xhigh/high/low/off, **default high**; `preserve_thinking` **on by default** | card "Thinking Control" |
| Effort used for the chart | **not stated** (Qwen4-Max launch scores reportedly at xhigh; Qwen3.8 cards default to xhigh) | see above |
| Sampling (thinking) | T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0, repetition_penalty=1.0 | card "Best Practices"; generation_config.json (T 1.0, top_k 20, top_p 0.95) |
| Output length | "Reasoning Content: 262,144 tokens; Final Response: 131,072 tokens" (where a framework separates them) | card "Adequate Output Length" |
| Context | 1,048,576 native | card |

## GPQA Diamond (card 86.9)
| Item | Card | Source | We run |
|---|---|---|---|
| Task set | GPQA Diamond, 198 questions | PR #47 notes "GPQA Diamond."; chart's Qwen3.8 GPQA values equal their cards' "GPQA Diamond" rows | gpqa198 = all 198, `Idavidrein/gpqa` gpqa_diamond.csv @ 83022cef; gpqa10 = kit tasks.json list |
| Harness / prompt format | not stated | — | OpenAI simple-evals zero-shot CoT prompt ("...last line ... 'Answer: $LETTER' ... Think step by step"), choices shuffled with a fixed seed per (question, repeat); answer = last `Answer: X` in the final answer, fallback `\boxed{X}` |
| Samples / repeats | not stated (Qwen often reports avg@k; Qwen3.8-27B's in-house SWE score is avg@3) | Qwen3.8-27B card | 1 sample per question (`--repeats N` available; with N>1 the score is the mean over repeats and the interval is question-level) |
| Thinking / effort | default high; effort for the chart not stated | card | `reasoning_effort=high`, `preserve_thinking=true` via `chat_template_kwargs` (`--reasoning-effort xhigh` available) |
| Sampling | T=1.0, top_p 0.95, top_k 20, min_p 0, presence 0, rep 1.0 | card | same, sent per request (top_k, min_p, repetition_penalty as vLLM extra params) |
| Max new tokens | 262,144 reasoning + 131,072 final (separate budgets) | card | `max_tokens=131072` (one budget covering thinking and answer). The launcher clamps it to the server's max_model_len minus 1,024 and records the clamp in flags.json |
| Network / tools | none | — | none |

## DeepSWE v1.1 (card 61.8)
| Item | Card / benchmark | Source | We run |
|---|---|---|---|
| Task set | DeepSWE v1.1, 113 tasks | chart title; PR #47 notes | all 113 at github.com/datacurve-ai/deep-swe @ 0b9fabbb (2026-08-26). This commit is v1.1 (commit 8cae598, 2026-06-14: images `*-v1.1`, separate verifier) plus the `[[verifier.collect]]` hook (2026-08-06) and the agent timeout raised 5400→10800 s. The repo has no v1.1 tag. The HF dataset `datacurve/deep-swe` (sha 6d6f1344, 2026-06-02) is still v1.0 (images without -v1.1, timeout 5400), so we do not use it |
| Harness | Leaderboard: "All models run on mini-swe-agent for consistency"; "All leaderboard scores were produced with Pier running mini-swe-agent on Modal". Qwen's own harness for this chart: **not stated**. For DeepSWE 1.1, Qwen3.8-27B used Claude Code; Qwen3.8-Flash-Next used Claude Code and mini-SWE-agent and reported the better of the two | https://deepswe.datacurve.ai/ ; repo README ; https://huggingface.co/Qwen/Qwen3.8-27B, https://huggingface.co/Qwen/Qwen3.8-Flash-Next | Pier 0.3.1 (README requires >0.3.0 for v1.1) + mini-swe-agent 2.4.6 (installed in each task image by Pier; pinned `--mswea-version`), `mini.yaml` defaults, bash tool via tool calls (chat completions, litellm `hosted_vllm/`) |
| Versions on the leaderboard | not stated. The paper pins mini-swe-agent commit adfe2023 for its May 2026 runs | arXiv 2607.07946 §setup | see above |
| Step limit / cost limit | none: "we set no step or cost cap" (paper). Pier default cost_limit=0. mini.yaml step_limit 0 | paper; pier/agents/installed/mini_swe_agent.py | step_limit 0, cost_limit 0, wall_time_limit 0 |
| Wall time | Harbor agent timeout 10,800 s per task (task.toml since 2026-08-26). The paper used 9,000 s; v1.1 at release used 5,400 s. Verifier 1,800 s, collect hook 300 s | task.toml; paper | task.toml values (10,800 / 1,800 / 300). **See difference 4**: with slow serving the time cap binds where it did not on the leaderboard |
| Per-call max tokens | not stated. mini-swe-agent sends none | — | none sent, so the server allows max_model_len − prompt per call |
| Context | Qwen3.8 DeepSWE runs used a 256K context window. Running out of context ends the rollout as a fail (paper). qwen3.8-max[xhigh] trials peak at a median 161K and p90 233K tokens of context | Qwen3.8 cards; paper; leaderboard trial index | the server's max_model_len. **Needs ≥ 256K** for comparable results |
| Thinking | Leaderboard: "We tested most models at their highest reasoning effort"; its only Qwen row is qwen3.8-max[xhigh]. Card default is high | https://deepswe.datacurve.ai/blog/deepswe | `reasoning_effort=high` (card default), `preserve_thinking=true`: earlier turns' reasoning goes back to the server (checked: litellm turns vLLM's `reasoning` field into `reasoning_content` on resend, which the chat template renders) |
| Sampling | Qwen3.8 DeepSWE runs: temp 1.0, top_p 0.95 | Qwen3.8 cards | T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, rep 1.0 |
| Network | every task sets `network_mode = "no-network"` for the agent and the verifier. Pier reaches the model API through a per-trial egress proxy that allows only the API host | task.toml; README "What is Pier" | same. Task containers sit on an internal network. squid allows only the LLM host (checked: `curl https://github.com` from the agent gets "CONNECT tunnel failed, response 403") |
| Grading | separate pristine verifier container; the agent's commits are collected as a patch; binary reward = all fail-to-pass and pass-to-pass tests pass | README | same (Pier default). Checked with the oracle and with mock agents |
| Repeats | paper: ~4 rollouts per task, pass@1 = mean of per-task pass fractions. Leaderboard: ~4 per task per config (452 trials / 113 tasks) | paper; trial index | 1 rollout (`--attempts 4` available) |
| Per-command timeout in the task | mini-swe-agent LocalEnvironment default, 30 s per command (mini.yaml sets none) | minisweagent/environments/local.py | same (default) |

## Remaining differences (closest setup vs card)
1. **Effort.** We run `high`, the card's stated default. The effort behind the chart is not stated; Qwen4-Max
   launch scores and the DeepSWE leaderboard use the highest effort (xhigh). If gpqa198 or deepswe-full fall
   short of the card, rerun at `--reasoning-effort xhigh` before reading the gap as a port defect.
2. **GPQA prompt, extraction and repeats** are not stated. We use the simple-evals prompt and 1 sample. With 198
   questions the 95% interval is about ±5 points, and Qwen may report an average over several samples.
3. **GPQA output budget.** We use one 131,072-token budget (or whatever the server's context allows) instead of
   separate 262,144 reasoning + 131,072 answer budgets. An answer that reaches our cap is almost always a loop
   (facts.md). If the cap is lower than the card's, rerun the capped answers at a larger cap.
4. **DeepSWE wall clock vs serving speed.** The 10,800 s agent timeout is wall time. On the leaderboard it almost
   never bound: 1 of 449 qwen3.8-max trials and 48 of 31,462 overall reached it (median qwen3.8-max trial 2,424 s,
   ~90K output tokens). At our per-user decode rate it will bind on many tasks (estimate.py: 45 of 113 at
   10 tok/s/user). That lowers the score for a reason that has nothing to do with the port. Closest equivalent
   setup: scale the timeout with `--agent-timeout-multiplier ≈ 40 / (our tok/s per user)`; qwen3.8-max ran about
   40 tok/s effective, including tool time. Report the score at 1.0 and at the scaled timeout, and record both.
5. **Harness and versions.** Pier 0.3.1 and mini-swe-agent 2.4.6, run on local Docker instead of Modal. The
   leaderboard's own Pier and mini-swe-agent versions are not published. Qwen may have used Claude Code for its
   own number, as it did for Qwen3.8-27B.
6. **Context.** Card runs had 256K or more. A server max_model_len under ~240K ends some rollouts early (fail).
7. **Repeats.** 1 rollout per task instead of ~4. With 113 tasks the 95% interval is about ±9 points.
8. **Proxy plumbing** (pier_ext.py). squid also admits our server port (8000; 80/443 are taken on this host) and
   its read timeout is 120 min instead of 15, so long non-streamed thinking calls are not cut. The model-call
   timeout is 3,600 s (litellm's default would be 600 s). Nothing else in the network policy changes.
9. **Task set commit.** The 10,800 s timeout commit came after v1.1 was released. The card is dated 2026-12, so it
   most likely ran with these task files, but this is not stated.
