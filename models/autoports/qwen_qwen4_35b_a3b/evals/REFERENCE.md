# Reference scores and setups (Qwen4-35B-A3B)

Checked 2026-12-04. Checkpoint README: /home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920/README.md
(sha 849378c8, identical to the live HF repo). Image fetched to /home/ubuntu/bringup/evals/ref_img/score.png (5400x3600).

## GPQA (Diamond)
- Score: **86.9** (Qwen4-35B-A3B bar, "GPQA - Graduate-Level Reasoning" panel of score.png). Same panel: Qwen3.8-Flash-Next 91.7,
  Qwen3.8-27B 89.2, Inkling2 Mini 86.9. Source: HF model card "Benchmark Results" image
  https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png (the card does not say "Diamond" or Pass@1/avg@N; run_spec.json
  treats it as GPQA-198).
- Setup stated by the card: NONE for GPQA specifically. Footnotes under the image cover only Terminal Bench / FrontierCode / AA-Briefcase /
  AutomationBench (cited from Artificial Analysis), APEX-Agents (Mercor), Work360 (internal), ChartoGraphy (min_pixels). Not found in the HF blog
  (huggingface.co/blog/qwen4), the QwenLM/Qwen4 GitHub page, the qwen.ai blog (page empty to fetch), Unsloth docs, or kingy.ai write-up.
- What the card does recommend (README "Best Practices" and "API Usage"): thinking mode default, `reasoning_effort="high"` (levels xhigh/high/low/off),
  `preserve_thinking` on by default; sampling temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0;
  max output 262,144 tokens for reasoning + 131,072 for the final response (within the 1,048,576 context).
- Our run: those settings, max_tokens = 393,216 (clamped to the server's max_model_len), single-turn prompt in simple-evals multiple-choice style
  (the card gives no prompt; this is a difference), one sample per question (card's N unknown).

## SWE-bench Verified
- Score: **NOT PUBLISHED.** score.png has no SWE-bench Verified panel. Software-engineering panels in the card: DeepSWE v1.1 61.8 (Qwen3.8-Flash-Next 58.7,
  Qwen3.8-27B 42.2, Inkling2 Mini 48.2), NL2Repo 51.7, Terminal Bench 4.1 21.2 (AA), FrontierCode-AA 2.0 16.1 (AA). None is SWE-bench Verified; a
  third-party piece (secondary, unverified) says Qwen published no SWE-bench-style numbers for Qwen4. Searched: model card text and image, HF model-index
  (null; repo has an "eval-results" tag but no eval-results file listed), HF blog, QwenLM/Qwen4 GitHub README, unsloth.ai/docs/models/qwen4, kingy.ai.
- So there is no card SWE-bench Verified reference; SWE-100 results cannot be judged against the card. Options for the caller: (a) use DeepSWE v1.1 61.8
  only as a loose "is the model in the right league for agentic coding" signal (different benchmark, different harness: not comparable); (b) treat
  SWE-100 as an absolute port-quality measurement and compare against the CPU/fp32 reference or an earlier TT run; (c) the previous generation card
  (Qwen3.5-35B-A3B) was reported ~69-72 on Verified in other setups (secondary sources) -- context only.
- Setup used by us (nothing stated by the card): mini-SWE-agent 2.4.6 with its official `swebench.yaml` (bash tool calls), step limit 250, 60 s per command,
  agent wall-time limit 7200 s per task (flag), open network (docker default bridge), instance images `swebench/sweb.eval.x86_64.<id>:latest` pushed
  2026-08-13 (after SWE-bench v4.1.0; verified via Docker Hub tag metadata), dataset princeton-nlp/SWE-bench_Verified rev c104f840, graded with swebench 4.1.0.
  Thinking high + preserve_thinking, sampling as above, max 32768 tokens per model call (card: up to 262144+131072; raise with --max-tokens if the
  server context allows). mini-SWE-agent resends the assistant `reasoning_content` of earlier turns (litellm message dump), which is what preserve_thinking asks for.
