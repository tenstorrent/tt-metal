# Reference scores: GPQA Diamond and SWE-bench Verified (searched 2026-12-18 UTC)

Model: mistralai/NemoChonk-Nano-95B-A7B-Preview ("Mistral 5 Nano Preview"), revision 734979ee6f2e51b194a223139ce58b00f7a6dde2.

## Result: the maker published neither number

- The model card (README.md at the pinned revision, read in full) has three tables: Artificial Analysis (AA) Intelligence
  Index v5.0.2, AA Coding Agent Index v2.1, AA Cyber Index v1. None contains GPQA Diamond or SWE-bench Verified.
  No eval-results metadata, appendix images or technical report are linked from the card (it links only the
  Mistral vLLM fork README).
- AA's public model page for the model returned HTTP 404 on 2026-12-18 (https://artificialanalysis.ai/models/mistral-5-nano);
  third-party trackers (OrcaRouter, aireleasetracker, cellcog) say AA had no public per-benchmark row yet and treat all
  numbers as vendor-reported. A web search of Mistral's announcement coverage (officechai, pasqualepillitteri.it,
  agihunt) found no GPQA/SWE-bench Verified figure either.
- So `reference_scores.gpqa198` and `reference_scores.swe100` stay "no maker/AA number"; the closest comparables follow.

## Closest comparables (use with the stated caveats)

| Benchmark | Score | Source | Setup | Trust |
|---|---|---|---|---|
| GPQA Diamond (198), reasoning effort max | 91.9 (95% Wilson +-3.8) | https://github.com/ErwanLorteau/mistral-5-nano-benchmarks/blob/main/README.md | independent individual run via OpenRouter (provider: Mistral), launch day; AA prompt format ("Answer: X" last line, AA regex with boxed fallback); choices shuffled with a fixed seed; max output 131,072 tokens (high, max) / 65,536 (low); no temperature set ("model doesn't accept one", provider defaults); n samples not stated; responses unpublished | unreviewed single-author repo, not Mistral; but the only per-effort GPQA found, and the prompt format is AA's |
| GPQA Diamond, effort high | 90.9 (+-4.0) | same | same | same |
| GPQA Diamond, effort low | 83.8 (+-5.1) | same | 65,536 cap | same |
| GPQA Diamond | 75.3 | claimed by a search-result summary of an OrcaRouter blog post (https://www.orcarouter.ai/blog/mistral-5-nano-vs-gemma-4-12b); the page itself returned no text when fetched | unspecified; AA has no public row | NOT verified, conflicts with the above by 16 points; do not use |
| SWE-bench Verified | none found | - | - | - |
| Terminal-Bench 4.1 | 32.8 (Intelligence Index setup) / 25.8 (Coding Agent Index, Mistral Vibe) | model card (also in run_spec.json) | AA, reasoning effort max | maker-published |
| SWE-Atlas-QnA-AA | 48.4 | model card | AA, max, Mistral Vibe | maker-published |

Other AA-run context on the card (not GPQA/SWE): HLE-Diamond 24.6, FrontierCode 2.0-AA 28.2 (Intelligence Index) /
19.2 (Coding Agent Index), Intelligence Index 35.7.

## What this means for our evals

- GPQA-198 target: roughly 90 (+-4 for our own 198-question interval of about +-4 to 6). The 91.9/90.9 figures are
  the only number with a stated setup; compare ours at effort max with the same prompt format and a 131,072-token
  cap, and say in REPORT.md that the reference is third-party. A score within the intervals of both numbers
  is consistent; a score far below 90 is a possible defect first (accuracy skill).
- SWE-100: there is no reference for mini-SWE-agent on this model. Report the raw and audited score with its
  interval and the setup, and do not call a gap a defect without checking long-context accuracy (accuracy skill:
  far below what a model of this class resolves, SWE-10 first). Typical comparison classes: the AA Coding Agent
  Index SWE-Atlas-QnA 48.4 and Terminal-Bench 25.8 show agentic ability, not SWE-bench Verified.
- Differences between our setup and the card's AA setup (all recorded in each run's config.json):
  harness/prompt for GPQA (AA's, same as the third-party run); thinking mode (reasoning_effort max sent as a
  top-level request field, vLLM `--reasoning-parser mistral` separates reasoning); sampling temperature=1.0 top_p=1.0
  min_p=0.005 (card's recommendation; AA's own sampling is not stated); sampling `top_k` unset; MTP speculative
  decoding of the reference server is not used on ours (does not change the distribution); repeats (AA reports means
  over several repeats for some evals; we run one pass).

## Agentic and other card benchmarks: AA's setup (methodology page read 2026-12-19)
Source: https://artificialanalysis.ai/methodology/intelligence-benchmarking. Our runs and their differences are in
AGENTIC_EVALS_PLAN.md.
| card number | AA setup |
|---|---|
| Terminal-Bench 4.1 32.8 (Intelligence Index) | mini-swe-agent, default interactive config and prompts, native bash tool, no compaction; 500 steps max; 66 tasks; 3 repeats, pass@1; task timeouts and resources from the task definitions; separate verifier container; sandbox e2b |
| Terminal-Bench 4.1 25.8 (Coding Agent Index) | Mistral Vibe harness (card); no further detail published. **Not measurable here**: in-container agents cannot reach the host (firewall, tk-evals-block) |
| Terminal-Bench-Science 0.1 18.1 | mini-swe-agent defaults, including the 30 s command timeout; 1,000 steps max; 70 tasks; 3 repeats, pass@1 |
| HLE-Diamond 24.6 | 1,000 questions (`cais/hle-diamond`); no tools; official HLE system prompt; judge GPT-5.6 Luna (medium); 1 repeat |
| AA-Omniscience v1.1 19.7 / 82.4 | 6,000-question private set (public subset of 600); judge GPT-5.6 Luna (medium); 1 repeat |
| CritPt v2 Hard 40.0 | private list of 40 of the 70 CritPt problems; Stirrup harness, sandbox without internet, 50 turns; 5 repeats; authors' grading server |
Reasoning models: temperature 0.6 "unless the lab recommends another" (the card recommends 1.0); failed API calls are
retried up to 30 times.
