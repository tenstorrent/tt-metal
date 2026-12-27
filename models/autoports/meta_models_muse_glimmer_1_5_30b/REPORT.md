**Status:** current item: none, the run is finished; build b15 is the release build | started: 2026-12-27T19:05Z | next: none, every gate is met on b15 | decode DRAM utilization (batch 1, 32K): 0.985 (14.33 ms, HiFi3)

# Muse-Glimmer-1.5-30B on QB2 (1×4 Blackhole)
## Gates
All measured on build b15 (534fa47e450) with the settings it ships with. The commits after it change documents, reference tools and test tools only. The branch as it stands (3b084403141) was served once more at the end of the run, 2026-12-27T19:06Z: API tests 22/22, determinism probe passed, 128/128 as below, first tokens at 2K, 8K and 32K 0.263, 1.06 and 4.48 s (0.265, 1.10 and 4.58 before).

| gate | needed | measured | | commit |
|---|---|---|---|---|
| API parameter tests | 22/22, no waivers | 22/22, in both runs | **met** | 534fa47e450, 3b084403141 |
| Decode DRAM utilization, batch 1, context 32768 | at least 50 % | 98.5 % (14.33 ms per step) | **met** | 534fa47e450, measured offline |
| Served 128/128, 1 user: tokens/s | at least 21.1 | 140 over 80 requests (two runs of 40: 157 ± 14 and 126 ± 7) | **met** | 534fa47e450; second run 3b084403141, the same served code |
| Served 128/128, 1 user: first token | at most 94 ms | 27.2 ms (25.9 to 32.7); second run 26.7 | **met** | the same two |
| DeepSWE v1.1, 20 tasks | at least 11 | 15, the same after the audit | **met** | 534fa47e450 |
| Terminal-Bench 2.1, 10 tasks | at least 3 | 9, the same after the audit | **met** | 534fa47e450 |

## Words used below
- **build**: one commit served and checked as a whole (b1 to b15). **soak**: 315 requests (conversations growing to 139K tokens, short requests, teams with a common beginning) sent to the server with speculation and to one without; every reply must have the same token ids (serve/soak.py). **determinism probe**: concurrent requests with staggered arrivals, compared with the same requests alone, with a cold cache and with a repeated seed; 14 comparisons (serve/probe.py). **stand-in**: the real vLLM server and adapter with a simulated device, on the CPU.
- **speculation**: a small model, the drafter, proposes the next tokens (drafts); one decode step then computes ("verifies") all of them at once and keeps those the plain sampler would have drawn. A **cycle** is one round of both; tokens per cycle = accepted drafts + 1. The text is the plain text.
- **row**: one token position computed in a step. Plain decoding needs one per user; a request with drafts takes several. A **lane** is the decode program compiled for a fixed number of rows (1, 4, 8, 16 or 32).
- **chunk**: the piece of a prompt computed at once (512 tokens; 128 or 256 for short ends). **KV**: the stored keys and values of the context, in blocks of 128 tokens.

## Served builds
| build | commit | API tests | GPQA-10 | SWE-bench Pro short | 128/128, 1 user | note |
|---|---|---|---|---|---|---|
| b1 | 629671f6e64 | 22/22 | see its scan | not run | - | the pass of `presence_penalty` on `repeat_trap` hung on one near-tie, see below |
| b2 | 1827db0b410 | **21/22** | 8/10 [49.0, 94.3] | 2/2 raw, not valid (harness fault) | 70.2 tok/s, first token 45 ms | |
| b3 | 79feb21b193 | **22/22** | 9/10 [59.6, 98.2] | 2/2 [34.2, 100], audited; no request flagged | 70.3 tok/s, first token 31 ms | ring prefill, attention at HiFi3; determinism probe passed; wrong with several users beyond ~60 blocks per core, see Defects |
| b4 | a4aa43b23a0 | not run | not run | not run | 100.1 tok/s, first token 48 ms | speculation on by default; **determinism probe failed** (2 of 9 batched requests differ from solo), stopped after the mixed load; not kept |
| b5 | 5c29791abac | not run | not run | not run | **60.3 tok/s**, first token 40 ms | determinism probe passed, but mostly in the new 8-row lane, whose drafts are almost all wrong (1.02 tokens per cycle; the 16-row lane 3.2 to 6.1); texts right; not kept |
| b6 | cdaa2eaae23 | **22/22** | not run yet | not run yet | **113.1 tok/s**, first token 38.9 ms (28.7 to 45.4) | 16-row speculation lane only; determinism probe passed, 14 of 14, with 4.7 tokens per cycle and request; mixed load: 15 users 21.6 tok/s each with one 32K arrival, 12 users 8.7 with four at once, worst 5 s 5.6 |
| b7 | 91acb4cd8a9 | **22/22** | 9/10 [59.6, 98.2]; one flag read: a Russian phrase the model quotes on purpose | 2/2 [34.2, 100], audited; no request flagged | **123.2 tok/s, first token 30.2 ms** (28.5 to 31.3) | both speculation lanes; determinism probe passed; cold first token 0.26 / 1.08 / 4.63 s at 2K / 8K / 32K; mixed load as b6 (worst 5 s 5.6 tok/s); SWE tasks in 11 min |
| b8 | d8c63fe5ca2 | **22/22** | 8/10 [49.0, 94.3]; no request flagged | 2/2 [34.2, 100], audited; no request flagged | **135 ± 10 tok/s, first token 26.5 ms** (25.7 to 27.6), 40 requests; on natural text 158 ± 12 tok/s, 26.8 ms | prefill: 2-tile score sections, shorter exp, KV chains (all bit-equal); logit_bias and min_p served beside speculation, checked live (serve/host_params.py); determinism probe passed, 14 of 14; cold first token 0.26 / 1.05 / 4.45 s at 2K / 8K / 32K; mixed load: 15 users 22.0 tok/s each with one 32K arrival (first token 4.95 s), 12 users 8.95 with four at once (5.0 to 19.9 s), worst 5 s 5.6 |
| b9 | 85c7ccb2847 | **22/22** | 9/10 [59.6, 98.2]; no request flagged | 2/2 [34.2, 100], audited; no request flagged | **140 ± 9 tok/s, first token 27.5 ms** (26.0 to 29.9), 40 requests; on natural text 156 ± 12, 27.3 ms | KV blocks spread over the DRAM banks; a request's length limit matched by row; determinism probe passed, 14 of 14; logit_bias and min_p checked live; cold first token 0.26 / 1.06 / 4.51 s at 2K / 8K / 32K; mixed load as b8 (21.7 and 8.8 tok/s, worst 5 s 5.6); **16 users at 32K on the used server 47.0 tok/s each, 36.5 before** |
| b10 | 01da36d90d3 | **22/22** | 9/10 [59.6, 98.2]; no request flagged | 2/2 [34.2, 100], audited; no request flagged | **135 ± 8 tok/s, first token 26.8 ms** (25.3 to 28.2), 40 requests; on natural text 177 ± 16, 27.3 ms | speculation for up to 16 users; determinism probe passed, 14 of 14; logit_bias and min_p checked live; cold first token 0.26 / 1.07 / 4.55 s at 2K / 8K / 32K; mixed load: 15 users 27.3 tok/s each with one 32K arrival (first token 5.3 s), 12 users 12.6 with four at once (5.3 to 21.5 s), worst 5 s **6.8** (5.6 before) |
| b11 | 4574b6c4316 | **22/22** | 9/10 [59.6, 98.2] | 2/2 [34.2, 100], audited | **118 ± 8 tok/s, first token 29.9 ms** (26.2 to 38.5), 40 requests; on natural text 156 ± 13, 29.1 ms | the three storage and prefix defects fixed, a shorter 32-row cycle; determinism probe passed; **soak: 315 of 315 replies equal to plain decoding** (serve/soak.py); cold first token 0.27 / 1.10 / 4.64 s at 2K / 8K / 32K; mixed load: 15 users 28.0 tok/s each with one 32K arrival (first token 5.4 s), 12 users 12.5 with four at once (5.4 to 21.6 s), worst 5 s 5.8. A review used the host's CPU from 00:12 to 00:33Z, during the speed runs. Not kept: a request can end the server |
| b12 | 25b93d664c8 | not run | not run | not run | **138 ± 8 tok/s, first token 27.0 ms** (25.7 to 29.3), 40 requests | the second review's findings fixed; determinism probe passed; logit_bias and min_p checked live; **the soak did not finish**: the server hung up an idle connection just as the client sent its next request on it (see Setup faults); stopped there, b13 follows |
| b13 | 07fe9bc682f | not run | not run | not run | not run | short prompts share a prefill chunk; board tests only, replaced by b14 before it was served |
| b14 | 6ba61a64948 | **22/22** | 9/10 [59.6, 98.2]; no request flagged | 2/2 [34.2, 100], audited; no request flagged | **123 ± 7 tok/s, first token 27.8 ms** (25.9 to 30.8), 40 requests; on natural text 156 ± 10, 27.5 ms | a request's rows as one attention tile, the window's start; determinism probe passed, 14 of 14; **soak: 315 of 315 replies equal to plain decoding**; logit_bias and min_p checked live; cold first token 0.27 / 1.09 / 4.61 s at 2K / 8K / 32K; mixed load: 15 users 29.9 tok/s each with one 32K arrival (first token 5.3 s), 12 users 12.7 with four at once (5.4 to 21.5 s), worst 5 s 5.4 |
| **b15** | 534fa47e450 | **22/22** | 8/10 [49.0, 94.3]; no request flagged | 2/2 [34.2, 100], audited; no request flagged | **157 ± 14 tok/s, first token 27.2 ms** (25.9 to 32.7), 40 requests; on natural text 176 ± 14, 27.6 ms | **the build to ship.** The products with K and V in prefill at HiFi2 (a 1M prompt, two runs: 453 and 458 s; 513 and 518 on b14); decode as in b14; the parser logs what it leaves out, launch.sh keeps the last log. Determinism probe passed, 14 of 14; **soak: 315 of 315 replies equal to plain decoding**; logit_bias and min_p checked live; cold first token 0.26 / 1.10 / 4.58 s at 2K / 8K / 32K; mixed load: 15 users 29.1 tok/s each with one 32K arrival (first token 5.3 s), 12 users 12.5 with four at once (5.3 to 21.2 s), worst 5 s 5.4. The second GPQA miss, gpqa-091, was also missed on b2 and b8, with the same answer |

The 128/128 rates of b2 to b7 are means of 5 requests. With speculation (b4 on) one request runs at 77 to 587 tok/s, depending on how predictable its reply is, so 5 requests cannot tell 113 from 135: b7 and b8 have the same decode
code. From b8 on: 40 requests, ± the standard error. The first token does not have this problem.

For the record, build b3 (b15's values are in its row above): 1 user, nothing cached: first token at 2048 / 8192 / 32768 tokens in 256 ms / 1.06 s / 4.69 s. Mixed load, 32768-token prompts arriving:
one at a time beside 15 users: 20.5 tokens/s per running user, worst 5 s 5.6, longest gap 0.70 s, first token of the arrivals 5.3 s; four at
once beside 12 users: 8.5, worst 5 s 5.4, first token 5.3 to 21.3 s. The target, no user below 5 tokens/s, is met by every build whose mixed load was run.

**API test that failed on b2:** `test_penalties[presence_penalty-1.2-repeat_trap]`, "no effect: every seed's output is identical". The reply
is one sentence repeated ("The cat sat on the mat."). On b1 3 of 5 seeds left it, all at character 2935, the other 2 did not.
The reply sits on a knife edge: at position 543 fp32 prefers " cat" by 1.44 logits, the device took " mat" for every seed; on the CPU,
full-precision weights with only the matmul activations rounded to bf16 move that same difference to +6.52, the formats we serve (bfp8
weights and KV) to +4.20, and at the other such place, position 634, from -1.33 to +4.12: the simulation picks the words the device picked
(reference/reply_set.py). KL over the whole reply: device 0.0080, simulation of our formats 0.0087, of bf16 activations alone 0.0083. So neither the sampler nor a kernel is at fault,
and whether any seed leaves the loop is decided by rounding. The parameter itself works: the other two presence tests pass on both builds.
Class: the test asks more than the API promises on this text. It still counts as failed for b2, and is measured again on the final build.

**Speculation with the real drafter** (tests/test_spec_text.py, 88fdd7517cd: 10 GPQA prompts, 1000 tokens each, temperature 1.0, through the adapter):
1 / 2 / 4 users 5.13 / 4.31 / 3.21 tokens per step (after the first 300 tokens 4.34 / 3.83 / 3.03; the fp32 drafter on other replies 4.07 / 3.53 / 2.78),
21.9 / 21.6 / 21.6 ms per step, so 4.28 / 5.02 / 6.73 ms per token and user against 14.2 / ~15 / ~15 of plain decoding.

**5 to 8 users (8c24fca0156, after b8):** 8 groups of 2 rows with one draft each. Expected 85 tokens/s per user against 65 plain, from the acceptance; measured on the same prompts 1.82 tokens per cycle of 19.8 ms, 10.9 ms per token: 92 tokens/s per user. Bit-equal
to plain decoding (DESIGN.md). Estimated 1 h, took 0.4 h. It was switched off within the hour, before any build served it: with 8 long requests the drafter put more KV blocks on a core than it has room for (found by reading the code; the 8-user case of tests/test_spec_deep.py hung the boards, 16:05Z).
Build b10 has it, with a placement that bounds the blocks and room for 8 groups (a579d478a1f, DRAFT.md; every context checked on the host, tests/test_draft_blocks.py).

**5 to 16 users on 32 rows (build b10):** a second 16-row half in the same program: 16 groups of 2 rows for 9 to 16 users, 8 groups of 4 for 5 to 8. Bound before building: 25 to 29 ms per cycle at 4K; measured 28.0 / 31.0 / 43.5 / 156.8 ms at
4K / 32K / 131K / 1M for 16 groups, 27.2 / 28.6 / 35.6 / 97.8 for 8 (tests/test_lanes.py). Same bits as one-row steps up to 1M (test_verify.py 32). Expected 15.3 / 16.9 / 23.9 ms per token for 16 users at 1.82 tokens per cycle, against 16.3 / 19.8 / 31
plain. Estimated 3 to 6 h, took about 2. The same work found 0.3 ms per plain 16-row step: the norms' root waits for the last row's sums only (4d9c6cd4160, same bits).

## Long evals
Wall time: first request to last reply; the rates are over the same time. How the setups differ from the card's is below the table.

| eval | build | result [95 %] | gate | card | wall time | output tokens/s, all users | steps sampled on the host |
|---|---|---|---|---|---|---|---|
| DeepSWE v1.1, 20 tasks | **b15** | **15/20 = 75.0 %** [53.1, 88.8], the same after the audit | at least 11: **met** | 74.1 % (113 tasks, 4 attempts each) | 0.91 h | 330 with 4 agents, tool time included | 0 of 128124 |
| Terminal-Bench 2.1, 10 tasks | **b15** | **9/10 = 90.0 %** [59.6, 98.2], the same after the audit | at least 3: **met** | none | 0.56 h | 124 with 4 agents, tool time included; the last task alone for 17 min | 0 of 46995 |
| GPQA Diamond, all 198 | **b15** | **178/198 = 89.9 %** [84.9, 93.4] | report only | none | 0.45 h | 948 with 16 users | 0 of 64448 |
| AA-Omniscience v1.1, 300 public questions | **b15** | **index -1.7** [-9.3, 6.0]; correct 21.7 % [17.4, 26.7], hallucination rate 29.8 % [24.3, 35.9] | report only | -5.9 (full private set, other grader) | 0.34 h, grading included | 873 with 16 users | 0 of 50055 |
| DeepSWE v1.1, 20 tasks | b14 | **17/20 = 85.0 %** [64.0, 94.8], the same after the audit | at least 11: **met** | 74.1 % (113 tasks, 4 attempts each) | 0.94 h | 337 with 4 agents, tool time included | 0 of 132038 |
| Terminal-Bench 2.1, 10 tasks | b14 | **9/10 = 90.0 %** [59.6, 98.2], the same after the audit | at least 3: **met** | none | 0.40 h | 180 with 4 agents, tool time included | 0 of 49977 |
| GPQA Diamond, all 198 | b14 | **181/198 = 91.4 %** [86.7, 94.6] | report only | none | 0.53 h | 868 with 16 users | 0 of 77021 |
| AA-Omniscience v1.1, 300 public questions | b14 | **index -3.3** [-11.0, 4.3]; correct 21.7 % [17.4, 26.7], hallucination rate 31.9 % [26.3, 38.1] | report only | -5.9 (full private set, other grader) | 0.31 h, grading included | 859 with 16 users | 0 of 45263 |
| DeepSWE v1.1, 20 tasks | b10 | **15/20 = 75.0 %** [53.1, 88.8], the same after the audit | at least 11: **met** | 74.1 % (113 tasks, 4 attempts each) | 1.02 h | 296 with 4 agents, tool time included | 0 of 135238 |
| Terminal-Bench 2.1, 10 tasks | b10 | **9/10 = 90.0 %** [59.6, 98.2], the same after the audit | at least 3: **met** | none | 0.41 h | 180 with 4 agents, tool time included | 0 of 46160 |
| AA-Omniscience v1.1, 300 public questions | b10 | **index -6.0** [-13.7, 1.7]; correct 20.0 % [15.9, 24.9], hallucination rate 32.5 % [26.9, 38.7] | report only | -5.9 (full private set, other grader) | 0.39 h, grading included | 775 with 16 users | 0 of 50999 |
| DeepSWE v1.1, 20 tasks | b7 | **15/20 = 75.0 %** [53.1, 88.8], the same after the audit | at least 11: **met** | 74.1 % (113 tasks, 4 attempts each) | 1.01 h (estimated 4.6 h at 20 tok/s) | 297 with 4 agents, tool time included | 0 of 133548 |
| Terminal-Bench 2.1, 10 tasks | b7 | **9/10 = 90.0 %** [59.6, 98.2], the same after the audit | at least 3: **met** | none | 0.48 h (estimated 1.7 h) | 171 with 4 agents, tool time included | 0 of 54494 |
| GPQA Diamond, all 198 | b7 | **179/198 = 90.4 %** [85.5, 93.8] | report only | none | 0.64 h | 709 with 16 users | 0 of 120555 |
| AA-Omniscience v1.1, 300 public questions | b7 | **index -3.0** [-10.7, 4.7]; correct 21.7 % [17.4, 26.7], hallucination rate 31.5 % [25.9, 37.7] | report only | -5.9 (full private set, other grader) | 0.41 h, grading included | 707 with 16 users | 0 of 79639 |

**Differences from the card's setups** (evals/EVALS.md; the same for every build). All evals: the card's sampling and reasoning effort (1.0 / 0.95 / 64, xhigh), the reasoning of earlier turns sent back.
- DeepSWE: 20 of 113 tasks (drawn by language, seeded), one attempt each where the card averages four; run by Harbor, not Pier; mini-swe-agent 2.4.6, where Meta names only "v2"; 65,536 output tokens per call, Meta's cap is not published.
- Terminal-Bench has no card score; the setup follows Artificial Analysis: 10 of 89 tasks, once and not three times; local Docker, not E2B; 65,536 output tokens per call where they set no limit.
- GPQA has no card score: Artificial Analysis' prompt, one attempt, 120,000 output tokens.
- Omniscience: the 300 public questions, not the private set; **graded by the served model itself**, not by GPT-5.6 Luna, so the index does not compare directly with the card's -5.9.

b15: DeepSWE 1683 requests, none flagged, every reply a complete tool call; Go 4/6, TypeScript 5/6, Python 5/6, Rust 1/1, JavaScript 0/1; no agent timeout, harness error or preemption. Failed: scc-bounded-memory-spilling, psd-tools-blend-range-api, pebble-durability-wait-apis, kea-atomic-signal-selectors,
testem-per-launcher-reports, each failed by an earlier build too. Largest context 280,183 tokens (median 148,746), 98.9 % of the prompt tokens from the prefix cache; 3.1 tokens per cycle and user. The audit stopped at dasel-html-document-format: it asked for the versions of `golang.org/x/net`, then wrote its reader with the standard library; clean.
Terminal-Bench: 215 requests; failed: raman-fitting, as on every build; the audit stopped at mteb-retrieve and sam-cell-seg, both read and clean, for the reasons given under b7; 3.1 tokens per cycle and user.
GPQA: Biology 15/19, Chemistry 81/93, Physics 82/86; no capped reply. Against b14, 6 questions were right only there and 3 only here (p = 0.51). gpqa-079, capped on b7 and b14, was answered, and rightly; its broken characters stand within runs of `???`, as on b7 (below). The other flags: a DNA sequence, Russian words, the symbol `<|w|>`. 1.8 tokens per cycle and user.
Omniscience: no preemption; two replies without an answer, both counted as not correct, both compared with fp32 on the served tokens (reference/odd_omni_b15.py) and **both the model's own**. omni-289 lists invented case names and repeats the list of about 80 up to the 120,000-token cap: over the first 9,000 tokens
the served ones are draws from fp32's distribution (z -0.6), and from token 3,500 on the next token of the list is the only one in fp32's top_p set at every position. omni-002 ended inside a sentence, behind `"An`: fp32 gives `<|eot|>` 1.2 % there (ten tokens above it, together under 79 %, so inside its top_p set), and the 2,687 tokens before are ordinary draws (z +0.6). The "garbled" flags are foreign words quoted on purpose; 22 replies were graded correct without the gold answer in them, and one was graded incorrect with it (omni-139: "Short sale against the box" for "Sale against the box"); the score stands as graded. 1.9 tokens per cycle and user.

b14: DeepSWE 1678 requests; Go 5/6, TypeScript 5/6, Python 6/6, Rust 1/1, JavaScript 0/1; no agent timeout, harness error or preemption; no solve reaches for upstream code. Failed: scc-bounded-memory-spilling,
arktype-json-schema-refs-dependencies, testem-per-launcher-reports. Largest context 334,015 tokens (median 150,495), 98.9 % of the prompt tokens of the tasks from the prefix cache; 3.2 tokens per cycle and user. One reply (wasmi-trap-coredumps, solved,
prompt 268,479 tokens) ran to the 65,536-token cap: about 730 tokens of reasoning, one sentence, then a `bash` call that never ended, which the tool parser leaves out. **It is a loop of the model's own.** The prompt, rebuilt (same SHA-256, same token count) and continued on b14 (evals/replay_capped.py): 33 of 400
continuations (8.3 % [5.9, 11.4]) end in the same way: the agent tests a function with "many locals", and where the model writes the list by hand (`(local i32 i32 i32 ...`, 34 of 400) instead of in a loop of the program, it never stops (33 of 34; 32 of 32 when started inside the list). fp32, on three of these replies behind the last 3,342 tokens
of the conversation: from the 50th token of the list on, the next ` i32` is the only token in its nucleus (top_p 0.95) at every one of some 1,350 positions per reply, p 0.988 or more. The same prompt with its prefix cached and computed again gives the same tokens. No reply of the b7 and b10 evals looks like this.
Terminal-Bench 3.3 tokens per cycle and user; failed: raman-fitting, as on b7 and b10; no agent timeout, harness error or preemption. The audit stopped at mteb-retrieve and sam-cell-seg, both read and clean, for the reasons given under b7.
GPQA: Biology 15/19, Chemistry 84/93, Physics 82/86; 1.85 tokens per cycle and user at up to 16 users; no preemption. gpqa-079 reached the 120,000-token cap without an answer, as on b7. Two "garbled" flags: a DNA sequence and Russian words the model recalls on purpose.
Omniscience: no reply contained the gold answer without being graded correct, 23 were graded correct without it (disagreements.jsonl); no preemption, loop or capped reply; the nine "garbled" flags are foreign words quoted on purpose. One of the 300 gradings (omni-061) is missing and counts as not correct: the
grader's reasoning ended in the middle of a word. Compared with fp32 on the same tokens: it gives `<|eot|>` 19.6 % there (rank 2), and the 685 tokens before are draws from its distribution (z +0.6; 2 just outside its top_p set). The model's own.
Tool calls the client never saw, counted with the tokenizer over all 7,600 replies kept: the one above, and three in Terminal-Bench (b7: 2607 and 336 tokens, b10: 538), where the reply ended normally with its sentence before the call. The parser, like vLLM's own, takes
only calls closed by `</atem:invoke>`; the raw text of these three was not kept, so whether the model left them open is not proven. The agent asked again each time.

b10: DeepSWE 1636 requests, none flagged; Go 5/6, TypeScript 4/6, Python 4/6, Rust 1/1, JavaScript 1/1; largest context 325,193 tokens (median 135,784), 98.9 % of 185.9 M prompt tokens from the prefix cache. Terminal-Bench 207 requests; failed:
raman-fitting, as on b7. No agent timeout, harness error or preemption in any of the three. The audit stopped at three solves, all read and clean: dasel-html-document-format sent one header request to the Go module proxy, a name its container
cannot resolve; mteb-retrieve and sam-cell-seg as on b7. One Omniscience reply (omni-294) repeats `"???"` up to the 120,000-token cap, as omni-227 did on b7; the loop is the model's own: over
the 6234 tokens compared the served ones are draws from fp32's distribution (z -0.7; the control omni-226 +0.3), and fp32 goes on with the loop itself (surprise 0.000 per token over the last 1734); all other flags are foreign words the model recalls on purpose.

DeepSWE on b7: 1669 requests, no garbled reply, loop, cut-off or special token; no agent timeout, no harness error, no preemption; 98.9 % of 188.8 M prompt tokens from the prefix cache; the largest
context was 323,862 tokens (median 146,142). Speculation gave 3.0 tokens per cycle and user, with up to 4 users. The scan's one flag, "server down 5 s", is one
connection that failed within 5 ms while the server answered others, probably an idle connection closed as it was reused; the retry succeeded. By language: Go 5/6, TypeScript 5/6, Python 4/6, Rust 1/1, JavaScript 0/1.

Terminal-Bench on b7: 244 requests, no agent timeout, no harness error; 3.1 tokens per cycle and user. Failed: raman-fitting. The audit stopped at two solves, both read and clean: in mteb-retrieve "terminal-bench" is the
search phrase the task gives; sam-cell-seg tells the agent to use the MobileSAM repository it cloned. The scan's one "garbled" flag is a Chinese prompt of the embedding model that the agent quotes.

GPQA on b7: Biology 15/19, Chemistry 82/93, Physics 82/86. Two answers reached the 120,000-token cap without an answer (gpqa-079, gpqa-147; both counted as wrong; neither repeats itself). No preemption.
Omniscience on b7: graded by the served model itself, where AA uses GPT-5.6 Luna (medium), and on the 300 public questions, not the private set: the two indices are not directly comparable. The normalised match found no
reply with the gold answer that the grader had marked wrong; 25 were marked correct without it (disagreements.jsonl). No preemption.
Flags: most "garbled" ones are Russian, Chinese or Japanese phrases the model recalls on purpose. Three were compared with fp32 (reference/odd_replies.py, 7 replies, 36851 served tokens, up to 7600 positions each):
omni-227 repeats `"???"` up to the cap, omni-263 has a stray `<|message|>` in its reasoning, and `???` stands in most replies. All are the model's own. The served tokens are draws from fp32's distribution under the eval's
sampling: (surprise - fp32's entropy) / its deviation is between -1.0 and +1.5 per reply, two controls +0.2 and +0.4; 0.08 % of the tokens are just outside fp32's top_p set, in the control without `???` as well (2 of 3088). fp32
itself goes on with the loop of omni-227 (surprise 0.000 per token over its last 1349 tokens), gives the stray `<|message|>` 1.5 % (rank 11), and expects 37 +- 3 `???` in the last 800 positions of each reply where 31 were
served. Not compared: the broken characters in gpqa-079, half an emoji within the same `"???"` habit, 47,000 tokens into the reply.

## Served speed (build b15, `serve/bench.py`, natural text, card sampling, nothing cached)
24 requests per point; tokens/s are harmonic means over the requests, after the first token. All requests of a point arrive together, so the first token includes waiting for the others' prompts. The sweep ran after the API tests,
GPQA-10 and the SWE tasks on the same server; the second run had a fresh server to itself. **Steps sampled on the host in that second sweep: 0 of 9,090** (the server's own counter). First tokens of the second run are within 1.4 % of the first's from 4096 tokens on.

| tokens in | users | tokens/s per user | second run | the same on b14 | tokens/s in total | first token, mean s | longest s |
|---|---|---|---|---|---|---|---|
| 128 | 1 | 158.9 | 165.5 | 188.3 | 159 | 0.03 | 0.03 |
| 128 | 2 | 142.9 | 163.9 | 141.5 | 306 | 0.05 | 0.15 |
| 128 | 4 | 137.9 | 121.7 | 136.7 | 599 | 0.13 | 0.18 |
| 128 | 8 | 114.1 | 108.1 | 104.9 | 995 | 0.20 | 0.24 |
| 128 | 16 | 76.5 | 69.9 | 74.4 | 1239 | 0.35 | 0.38 |
| 4096 | 1 | 203.1 | 170.2 | 201.7 | 203 | 0.51 | 0.52 |
| 4096 | 2 | 182.1 | 184.1 | 190.2 | 408 | 0.82 | 1.13 |
| 4096 | 4 | 136.1 | 134.8 | 145.7 | 569 | 1.45 | 2.38 |
| 4096 | 8 | 111.5 | 112.3 | 112.4 | 957 | 2.69 | 4.96 |
| 4096 | 16 | 73.6 | 72.3 | 73.6 | 1192 | 5.23 | 10.03 |
| 32768 | 1 | 161.5 | 190.4 | 169.0 | 162 | 4.51 | 4.58 |
| 32768 | 2 | 174.2 | 161.7 | 178.5 | 374 | 7.13 | 9.79 |
| 32768 | 4 | 135.0 | 136.9 | 132.0 | 568 | 12.38 | 20.22 |
| 32768 | 8 | 98.1 | 103.6 | 98.1 | 847 | 23.01 | 41.82 |
| 32768 | 16 | 51.1 | 63.0 | 56.3 | 824 | 44.76 | 85.67 |
| 131072 | 1 | 148.4 (16 requests, 4 runs: 182, 149, 171, 112) | | 200.2 (201, 285, 153, 203) | 148 | 22.3 | 22.5 |
| 131072 | 2 | 198.6 (16 requests, 4 runs: 200, 175, 202, 223) | | 195.7 (273, 169, 175, 195) | 433 | 34.7 | 47.7 |
| 131072 | 4 | 114.9 (16 requests, 4 runs: 107, 147, 92, 129) | | 118.4 (172, 112, 106, 104) | 483 | 59.8 | 98.6 |
| 131072 | 7 | 82.4 (28 requests, 4 runs: 71, 93, 84, 85) | | 72.2 (105, 67, 63, 67) | 609 | 98.4 | 179.6 |
| 1047552 | 1 | 296 (1 request) | | 275 (1) | 296 | 464 | 464 |

131072 tokens: 7 users is what 1M tokens of shared KV holds with replies of up to 12,000 tokens. The rate is taken over the second or two in which all users decode their first 128 tokens, so with 4 to 7 requests per run the text decides: the runs of one build differ by up to 1.9 times.
Tokens per user and cycle, over all replies of the four runs: 3.46 [3.30, 3.65] on b15, 3.33 [3.02, 3.63] on b14 (18,000 and 20,000 cycles), so the builds do not differ; 148 tokens/s at 1 user against 200 on b14 is the draw of the replies. The first token is the wait for the prompts before it: 22.3 s for one prompt on b15, 23.2 on b14.

At 1 and 2 users the values move from run to run, because how predictable the replies are decides: by up to 18 % between the two runs of b15, by far more at 131072 with 4 requests per run. The largest difference is at 16 users and 32768 tokens, 51 and 63. At 16 users the first moments after the last prompt count too; in steady decoding 16 users got 64.7 tokens/s each on b10 at 4K (a cycle of 28.0 ms, 1.81
tokens) and 56.5 at 32K (31.3 ms, 1.77 tokens); plain decoding would give 61 and 50. On b8, 8 and 16 users at 32K also suffered from KV blocks gathered on one bank (next section).

**128 in / 128 out, 1 user, warm:** first token 27.2 ms on b15 (25.9 to 32.7; 27.8 on b14), floor 27 ms (one read of the weights for the prompt, 13.2 ms, and one decode step, 13.8 ms): at the floor, because the first token is drawn from the prefill
itself. 157 +- 14 tokens/s with speculation on b15 and 126 +- 7 in a second run of the same code at the end, together 140; first token 26.7 ms there (123 +- 7 on b14, 135 to 140 +- 9 on b8 to b10: decode is the same code on b14 and b15, the unseeded replies differ, and how well the drafts fit them decides); on natural text 176 +- 14, then 200 +- 16. The plain decode floor is 72 (13.9 ms per token). Tier by tt-inference-server's convention: ceiling step = 26.7 G parameters x 2 bytes / (4 x 560 GB/s) = 23.8 ms, so 42 tokens/s
and 47.6 ms to the first token; measured 3.7 and 3.0 x the first in the two runs, 0.57 x the second: **COMPLETE** (needs 0.5 x and 2 x), and above the ceilings themselves. Without speculation the build before it (b3) gave 70.3, 1.7 x.

**First token at 1 user, cold, b15:** floor = the prompt's FPU floor at 1350 MHz and one decode step.

| tokens in | first token, s | floor, s | share |
|---|---|---|---|
| 2048 | 0.2647 | 0.1084 | 41 % |
| 8192 | 1.096 | 0.3999 | 36 % |
| 32768 | 4.577 | 1.632 | 36 % |
| 131072 | 22.26 | 7.616 | 34 % |
| 1047552 | 464.3 | 144.8 | 31 % |

The floors are those of b15: the products with K and V at HiFi2. At HiFi3 (b14) they were 1.70 s at 32768, 8.44 at 131072 and 193.4 at 1047552, so the share falls although the first token comes sooner: at 1M 464 s on b15, 521 s on b14.

**Short prompts share a prefill chunk (3fb34a3e534, build b13).** A chunk of 512 tokens takes 60 ms and one of 128 takes 24, and the generator ran one prompt per chunk. Now the ends of up to 4 prompts run in one chunk (tt/packing.py) and
their logits in one head of 4 rows. Expected 59 ms for 4 prompts of 128 tokens; measured from call to first tokens, through the generator:

| prompts of 128 tokens | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| one by one, ms (b15) | 25.0 | 51.3 | 76.5 | 103.1 | 204.0 | 404.7 |
| sharing chunks, ms (b15) | 24.4 | 36.4 | 59.1 | 63.9 | 122.2 | 254.3 |

Same bits (tests/test_prefill_pack.py): 12 random calls of 3 to 16 rows, some behind blocks that another row of the same call writes: first tokens, logits, and the K, V of every written position in all layers, the drafter's too. Estimated 1.5 to 2 h, took 0.5 h.

## Defects found and fixed in the model
- **Up to 127 tokens too many in the sliding window at positions 2048 to 2174** (every decode build b1 to b13, with and without speculation; found 2026-12-27 04:03Z when a new kernel that cuts the window by position gave other bits there and nowhere else; fixed in 94f69271dce).
  A sliding-window layer attends to the last 2048 tokens. The kernel cut the window's first block only if it was not block 0, so at these positions tokens that had left the window still counted. Prefill was right. HF and the fp32 reference: `kv_idx > q_idx - 2048`. Effect, 381 positions
  of four texts against fp32 (tests/test_served_accuracy.py 0.5 mid): KL mean 0.00201 before, 0.00206 after, paired difference +0.00005 +- 0.00033, top-1 99.74 % both: not measurable. The logits of these positions and the K, V they store do change, so the texts of builds before and after differ.
  Now all lanes give the same bits there (tests/test_verify.py 16, 41 cases; tests/test_one_token.py from 2035 and 2040, wrong before).
- **Requests that ended the server** (found 2026-12-27 by a second review that drove the whole vLLM server over the stand-in; every one shown there on b11, fixed for b12):
  - a request that comes to the last positions of its context under speculation: a proposal could be left that no cycle had room to check, and an assertion stopped the engine. Such a step now runs plain in the one-row lane (f19de98601f, tests/test_one_token.py);
  - a greedy request with `min_tokens` after some others: its step moves to the host sampler, and the verify step got logits where it needed ids (f19de98601f);
  - `n` > 1 with a seed near 2^63: the second choice's seed did not fit; seed -2 gave the second choice none (plugin 64e7ba4). `logprob_token_ids` ended in a 500; it is refused with a 400 now (plugin 0d0fea4).
- **Structured output was ignored without a word, forced tool calls were not enforced** (every build b1 to b11; same review, fixed in 2cf5a9fa499). `response_format`, `structured_outputs`, `tool_choice` "required" or a named tool now hold for the whole reply, with thinking on or off, or
  the request gets a 400. The same rewrite of serve/muse_parsers.py makes a stream add up to the complete reply however it is cut (cut tool calls leaked into the text, quoted tool tags cut an answer short). On 2442 recorded replies of the evals the old and the new parser give the same message.
  tests/test_constrained_serving.py: 92 of 92 on the stand-in, 4 of 92 before.
- **A message sent as several text parts got a newline between them** that the model's template does not write (every build b1 to b11, fixed with `--chat-template-content-format openai`). Compared with the stock template on the stand-in, token for token: strings and single parts were
  equal before and after, two parts and a system message of parts are equal now.
- **The reply log stopped for good at the first write error** (fixed in 94bb2be4772): it retries, holds at most 64 MB, and says how many replies it dropped.
- **A prompt could be computed over a shared prefix that was not written yet** (every build b1 to b10, with and without speculation; found 2026-12-26 22:16Z by a review of the code, fixed in d520eb6281f). A prefill call can hold the rest of prompt A and a
  new prompt C with the same beginning. vLLM hashes A's blocks when it schedules them, so C gets a prefix hit on blocks that A writes in this very call, and the plugin puts new requests first: C read them before they were written. C's
  reply, and the blocks of it that stay in the prefix cache, were computed from what the blocks held before, possibly another request's K, V. It needs two requests with a common beginning of more than a chunk (4096 tokens) that start close together while others decode:
  agents with one system prompt. Shown with the whole vLLM server over the checking stand-in: serve/soak.py (teams of 4 with a common prompt) stops on it without the fix and gives 315 of 315 equal replies with it. Not looked for in the recorded evals. Rows now run by their starts, so the writer comes first.
- **A new request could go on in a dead one's text** (b4 to b10, same review, d520eb6281f). It needed the same explicit seed and sampling, the same blocks, length and first token, a request that ended within two tokens, and a different text only in the last partial block. A
  prefill now ends the streams whose blocks it writes. The same change stops a dead request's last cycle from hiding a new prompt from the drafter (drafts only; 35 of 40 trials on the host).
- **K, V stored in the wrong block at multiples of 8192 tokens from 16384 on, under speculation** (since 34d0fe80ae8: every build b4 to b10; found 2026-12-26 21:50Z by reading the kernel after a NaN in new code; fixed in a5e089cf685). In the 13
  full-attention layers up to 4 rows of a request share their blocks once the request's first row is past 8192 tokens. When such a group of rows crossed a multiple of 8192, the rows before it were stored through the page-table entry 64 blocks
  further on. Where that entry is 0 (the null block) the K, V of a few generated tokens were missing. The speculator's table was not cleared behind a request's blocks, so where the rows had held a request at least about 8192 tokens longer,
  the entry was an old block id: then **K, V of another request, or of a cached prefix, were overwritten**: shown on the boards with the kernel of b10 (tests/test_spec_kv.py: in 3 of 3 rounds one
  block of the earlier, longer request changed, in all 13 layers). The table is now also cleared (6f83c9e08f9). Whether a served text of b4 to b10 went wrong this way is not known. Shown on the boards by tests/test_verify.py on
  a2a5c99304a (kernel of b10): the token after 32767, 65535, 131071, 262143 and 524287 is wrong, all other cases right. The test had missed it because its one-row steps had just stored the right values in the same place; it now stores
  wrong ones first. The long evals of b7 and b10 ran with this defect: they stand as measured, but the scores that count are those of the build with the fix.
- **A race in the drafter, every build with speculation up to b9** (texts right; found 2026-12-26 17:13Z by comparing repeated runs, fixed in 29e4e29915b). The collector told the first group of cores that a gather was complete before the second group had been sent
  the same buffer; a stream with nothing to compute could overwrite its slice in between. The drafter's stored K, V of two layers were then slightly wrong for one cycle, about once in 1000 cycles, and a few drafts differed. 2 odd runs of 60
  before the fix, 0 of 250 (10250 cycles) after it, and every text in all runs equal to plain decoding (tests/test_draft_repeat.py). The decode program's collector has the same loop; by reading, it is not exposed.
- **A request could get another request's length limit** (every build with speculation, b4 to b8; found 2026-12-26 15:43Z by a host test, fixed in 2f9fa030a7a). The speculator looked up a request by position and last token only. Two
  requests at the same position with the same token (say, the same prompt sent twice at once with different `max_tokens`) could swap limits, and the longer one could get a token 0 inside its text. Not seen in a served
  check: the probe's and the evals' requests that run side by side differ or have equal limits. Now matched by the batch row the answer was given for; `test_twins_keep_their_own_limits` fails without the fix.
- **Decode up to 23 % slower on a server that has run for a while** (every build up to b8; found by the b8 sweep, fixed in 05c67389a19). A KV block's DRAM bank is its number mod 8. vLLM hands freed blocks out in order, so users that decode
  side by side get every 8th or 16th block, all on one bank. The adapter now renames blocks one to one within each group of 8 by a hash. `tests/test_kv_banks.py`, ms per step at 32K:

  | rows | blocks in order | every 8th block, before | every 8th block, now | random blocks, before / now |
  |---|---|---|---|---|
  | 1 | 14.31 | 16.20 | 14.33 | 14.36 / 14.34 |
  | 8 | 17.04 | 21.07 | 16.90 | 17.11 / 17.04 |
  | 16 | 20.10 | 24.64 | 20.30 | 20.62 / 20.55 |

- **Wrong logits at long contexts with several users, in every build up to b3** (found 2026-12-26 04:48Z, fixed in 917078ee5f4). An SDPA core waited for a
  user's last KV block by comparing 16-bit counters, which fails once its reads are more than 60 blocks behind. On the old kernel
  (tests/test_deep.py, 752b095d255) 16 users at 4K and 32K were right; at 131K all 16 rows were wrong and changed from run to run, and with 4 users
  4 of 16 rows at 300K and all at 700K. None of the earlier checks held several users that deep; the gated evals would have. After the fix the lanes of
  1, 4 and 16 rows give the same bits in all seven cases, up to 1M tokens. The test is part of the check set for every build.
- **Wrong text with speculation and 4 users far into their contexts, build b4** (found by the served probe 2026-12-26 05:57Z; b4 was not kept). The attention
  multiplied exp(score) by a 0/1 mask, and inf * 0 is NaN. Shown: on the same 8 seeds (tests/spec_kv_diff.py) 7 of 24 trials went wrong with the
  multiplied mask and 0 of 16 with zeros written instead; the stored K, V before the first wrong row were right. Inferred from the code, not observed
  directly: the infinite score comes from a masked row that one core reads while the core of the group's last row is writing it back. Earlier
  checks missed it: test_speculator stays below 4096 tokens and test_verify runs every case once. tests/test_spec_deep.py is now in the check set.
- **Wrong drafts in the 8-row speculation lane, build b5** (texts right, 60 tok/s instead of 113; found when served 2026-12-26 09:30Z, fixed in 4bd46b12519). The
  drafter packed its keys as 32-row tiles although only 8 rows were written; the rest held what the last decode step had left in the math unit's registers, and
  exp(score) overflowed. Shown: decode alone turned 7 of 7 right drafts into 0, and only the unwritten halves of two key tiles differed. Now 5.15 tokens per
  cycle on a 9000-token prompt (1.09 before; the 16-row lane 6.88). test_lanes checked only the texts, which speculation keeps right whatever the drafts are;
  it now fails when a lane accepts too little. The drafter's mask, too, is an assignment and no longer a product (2887f782b88, a safeguard).
- **18 ms late first token after a reply cut off by `max_tokens`** (b5 and b6 in part; fixed in 736fe28504d and d60b4b51e38): vLLM submits one more step before it has the
  last token, and a whole cycle ran for its unwanted answer. Traced in the server: 29 ms without, 45 ms with such a cycle.
- Reads were counted as landed without waiting for the read command buffer, against the rule in tt-metal's dataflow_api.h (decode streams, prefill weights,
  KV reads, fabric). No failure was traced to it (2 of 8 trials above still failed with only this fixed); corrected in ecc99491f32.
- A request group whose last rows are idle did not store its new K, V in block 0 (positions below 128). Not reachable from the server; fixed in 34d0fe80ae8.

## Faults found in the setup
- **Requests lost on idle connections** (found in b12's soak, 2026-12-27 02:31Z, fixed in 03143f4a127). vLLM closes a connection after 5 s without a request; a client that sends its next one at that moment gets a disconnect. On the stand-in 4 of 300 requests sent about 5 s after the last one were lost; with 75 s (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`, serve/launch.sh) 0 of 400. b11's soak and the evals of b7 and b10 did not meet it.
- **Servers took their decode and drafter kernels from the main checkout, not from their snapshot** (found 2026-12-27 01:50Z, fixed in 548b62ac21c). `tt/decode.py` and `tt/draft.py` named kernels by a relative path, which tt-metal looks up in the working folder and then
  in the installed checkout. Tests start in the snapshot and got its kernels; servers start in their run folder. Found because b10, served once more after b11 was merged, ran its host code with b11's drafter kernels and hung in the warm-up (tt-triage: a row owner waiting for a flag nobody sends).
  Checked for each of the 23 server runs before it: the commit the main checkout stood at when the server started had the same decode and drafter kernels as the served commit. So the served results above stand. An edit not yet committed at that moment would not show in this check.
- **No board reset after that hang** (fixed in 548b62ac21c): the stopped server ended with code 1, which the job runner took for a failed test. The next job hung in its set-up and was ended by the watchdog.
- Harbor's network sidecar replayed a connection's earlier requests when a reply took over 15 s, so agents continued from an old,
  shorter history (26 of 130 requests of b2's SWE-bench Pro short). It would have hit all of DeepSWE. Fixed and shown fixed on a slow
  mock server (evals/EVALS.md). That b2 result is void and is measured again on the next build.
- A host-side check of a subagent imported ttnn for about 30 s (2026-12-26 03:01:30Z) while b2 served the API tests. No error in the server log.
- A subagent's `pkill` by pattern was denied and not retried.

## Accuracy of the first builds at long positions (2026-12-26, commit 7276fcdc7cd; replaced by the tables below, b15's is "Up to 525K")
Prefill by multicast in 4096-token chunks, since replaced, then teacher-forced decode.

| positions | scored | KL mean | KL p95 | top-1 |
|---|---|---|---|---|
| 8853-9557 | 703 | 0.0008 | 0.0043 | 99.29% |
| 17069-17706 | 636 | 0.0012 | 0.0046 | 98.58% |
| 32768-33508 | 741 | 0.0025 | 0.0123 | 98.11% |
| all | 2080 | 0.0015 | 0.0066 | 98.65% |

## Decode: ms per step (DRAM utilization), traced, without the sampler (2026-12-27, 534fa47e450 = build b15; the same decode code as b14, whose times agree within 0.3 %)
Floor: bytes each chip must read per step / 512 GB/s: weights 7.088 GB = 13.84 ms, plus 34816 B per user, layer and 128 tokens of context (39 of 52 layers: 2048 tokens at most). tests/test_decode_model.py time 1 4 8 16.

| rows | 128 | 4096 | 32768 | 131072 | 1048512 |
|---|---|---|---|---|---|
| 1 | 14.06 (0.985) | 14.13 (0.985) | **14.33 (0.985)** | 15.01 (0.985) | 21.74 (0.972) |
| 4 | 14.19 (0.977) | 14.46 (0.978) | 15.28 (0.977) | 18.87 (0.935) | 44.73 (0.961) |
| 8 | 14.86 (0.933) | 15.44 (0.935) | 17.01 (0.942) | 22.66 (0.946) | 80.07 (0.901) |
| 16 | 15.91 (0.874) | 16.40 (0.916) | 19.68 (0.924) | 30.85 (0.942) | 150.5 (0.867) |
| floor, 1 / 16 rows | 13.85 / 13.90 | 13.92 / 15.02 | 14.12 / 18.19 | 14.80 / 29.05 | 21.13 / 130.4 |

The rows share KV blocks where the pool is smaller than rows x context; the bytes read per step are those of separate requests. The sampler adds 0.1-0.4 ms (tests/test_generator_decode.py).

**The gap by part, 32768, measured on b14 (6ba61a64948), whose decode code b15 keeps** (time stamps in the kernels, MUSE_MARKS and MUSE_STALL): it adds up to the whole gap.

| ms per step: time / floor | 1 row | 16 rows |
|---|---|---|
| 39 sliding-window layers | 10.07 / 9.91 (258 us each / 254) | 11.49 / 10.58 (295 us each / 271) |
| 13 full-attention layers | 3.51 / 3.51 (270 / 270) | 7.31 / 6.91 (562 / 531) |
| head and the start of a step | 0.74 / 0.70 | 0.88 / 0.70 |
| step | 14.32 / 14.12 | 19.68 / 18.19 |
| time the weight streams stand still, without the time the KV reads need | 0.04 | 1.2 |

The same at 131072:

| ms per step: time / floor | 1 row | 16 rows |
|---|---|---|
| 39 sliding-window layers | 10.04 / 9.91 (258 us each / 254) | 11.48 / 10.57 (294 / 271) |
| 13 full-attention layers | 4.19 / 4.19 (322 / 322) | 18.38 / 17.77 (1414 / 1367) |
| head and the start of a step | 0.77 / 0.70 | 0.99 / 0.71 |
| step | 15.00 / 14.80 | 30.85 / 29.05 |

The same at 4096 and at 1048512 (b15's decode code, 2026-12-27):

| ms per step: time / floor | 4096, 1 row | 4096, 16 rows | 1048512, 1 row | 1048512, 16 rows |
|---|---|---|---|---|
| 39 sliding-window layers | 10.04 / 9.91 (257 us each) | 11.48 / 10.57 (294) | 10.00 / 9.91 (256) | 11.50 / 10.57 (295) |
| 13 full-attention layers | 3.33 / 3.31 (256) | 4.06 / 3.74 (312) | 10.96 / 10.52 (843) | 136.8 / 119.2 (10,520) |
| head and the start of a step | 0.77 / 0.70 | 0.84 / 0.71 | 0.76 / 0.70 | about 2 / 0.71 |
| step | 14.14 / 13.92 | 16.38 / 15.02 | 21.72 / 21.13 | 150.4 / 130.4 |

The layer times are stamps of one step and the step times means over many; at 1048512 and 16 rows two runs differ by 0.8 % in the full-attention layers, so the remainder there is uncertain by about 1 ms. Of the 20 ms gap at 1048512 and 16 rows, 17.6 are in the full-attention layers, where the KV reads bind.

At 1 row the weight streams never wait: what is left is DRAM at 510 instead of 512 GB/s and 5 us at the start. At 16 rows they wait 23 us per layer for ring space, because the stages of a layer that need no weights are longer than what the ring (755 KB per core) has read ahead.

The stages of one sliding-window layer (layer 24, at 32768, b14's decode code, which is b15's), us; the averages over all 39 are 258 and 295. They run one after another; the weights of a stage are read ahead into the ring, so a stage can take less than its DRAM time. "Matmul": its tile products at the measured rate of the kernel (34 and 36 cycles per tile of 8 and 16 rows, HiFi3).

| stage | 1 row | 16 rows | own floor, DRAM | matmul, 1 / 16 rows |
|---|---|---|---|---|
| activations gathered to the 26 stream cores | 2.8 | 11.6 | - | - |
| q, k, v, gate | 14.1 | 11.2; runs while they arrive | 31.8 | 15.9 / 16.8 |
| attention: heads, norms, RoPE, KV blocks, sums, back to the streams | 21.8 | 32.8 | 2.3 / 18.5 (KV, read ahead) | - |
| o | 6.7 | 7.1 | 14.1 | 6.5 / 6.9 |
| all-reduce over 4 chips | 8.4 | 43.6 (the KV reads for the next layers use the NoC meanwhile) | - | - |
| norm and residual | 14.7 | 21.6 | - | - |
| gathered | 2.8 | 11.9 | - | - |
| gate, up | 86.8, waits for its weights | 56.4, a third of it on helper cores | 137.9 | 63.6 / 44 |
| gathered | 27.8, most of it waiting for the last core's weights | 14.9 | - | - |
| down | 36.4, waits for its weights | 44.5 | 68.9 | 31.8 / 33.7 |
| all-reduce | 4.0 | 12.7 | - | - |
| norm and residual | 29.7 | 23.0 | - | - |
| layer | 256.3 | 291.3 | 254 / 271 with KV | |

At 1M, 16 rows, the KV comes at 441 GB/s where a probe of the same reads gets 502; cause unknown (DESIGN.md).

Teacher-forced decode from position 0 against fp32, 14 short texts, 5409 positions: KL mean 0.0022, p95 0.0055, top-1 98.93%; positions 0-511
0.0021 / 0.0053 / 98.90%, 512-2047 0.0026 / 0.0065 / 99.06%.

## Prefill: seconds and FPU utilization (traced, alone on the device, no head; 2026-12-27, bb29b50b7c5 = build b15's code)
Floor at 1350 MHz: the attention's weights HiFi3, its products with K and V and the feed-forward HiFi2 (`python tt/prefill_floor.py`). Since b7 (4.38 s at 32768, 22.4 at 131072) the global attention went from 2991 to 2343 cycles per block and row, bit-equal: two score tiles per section, an exp of 9.4 cycles per vector instead of 13.5, and KV
blocks passed on in chains. 

| tokens | seconds | FPU floor, s | FPU utilization | at the measured clock |
|---|---|---|---|---|
| 128 | 0.0234 (median of 5, fastest 0.0225) | 0.0058; the DRAM floor binds: 0.0132 | 25 % (56 % of the DRAM floor) | not sampled |
| 4096 | 0.51 | 0.191 | 38 % | 50 % (1014 to 1026 MHz) |
| 32768 | 4.31 to 4.32 | 1.62 | 38 % | 50 to 51 % (1000 MHz) |
| 131072 | 20.9 to 21.0 | 7.60 | 36 % | 48 % (1017 MHz) |
| 1048576 | 453 and 458, twice in a row (464 through the server) | 145.1 | 32 % | 42 % (1034 MHz) |

Until b14 the products with K and V ran at HiFi3: 4.28 to 4.29 s, 21.5 s, 513 and 518 s, with floors of 1.68, 8.42 and 193.7 s (39, 39 and 38 %). HiFi2 lowers the floor by a quarter at 1M and the time by 11.7 %, so the utilization falls while prefill gets faster: the chips are held by their power, not by the matmul cycles.
In turns on one day, 32768 tokens took 1.8 % less and 131072 tokens 2.3 % less; the board's temperature moves these times by up to 6 %. Accuracy with both: PREFILL.md.

**The clock:** every chip runs at its power limit (114 to 125 W measured near the start of a prompt, limit 125 W), which holds it at 963 to 1022 MHz instead of 1350. A prompt of 1M tokens
was no different at HiFi3: over its 513 s the four chips settled at 1048, 985, 1025 and 893 MHz (samples 124 to 143 W), and the slowest set the pace. The 391 s reported here before were an
estimate at 1233 MHz behind a KV cache of zeros. Multiplying zeros takes less power: the same chunk at the end of a 1M prompt takes 316 and 321 ms (155, 158 J) behind zeros and 414 and 426 ms (206, 211 J) behind real keys and values, measured in turns (tests/test_prefill_power.py). Only less energy per chunk helps. Board settings were not changed. Tried and closed: cores that wait by polling cost 1.6 W of the 125 (tests/probe_poll_power.py), so quieter waits gain nothing; reading the weights once per 512
tokens instead of 256 costs more energy (31.9 against 30.4 J per chunk).

The gap by part on b15's code: time / the part's own FPU floor, seconds at 1350 MHz, from the time stamps of a 4-layer program (3 sliding, 1 global) at six starts, times 13 ("-": no matmuls, should be hidden):

| part | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|
| global attention | 0.006 / 0.001 | 0.25 / 0.094 | 3.72 / 1.50 | 232 / 96.3 |
| sliding attention | 0.014 / 0.003 | 0.150 / 0.034 | 0.72 / 0.141 | 6.03 / 1.14 |
| q, k, v, gate columns | 0.040 / 0.032 | 0.32 / 0.26 | 1.25 / 1.03 | 9.98 / 8.25 |
| scatter to the attention cores | 0.014 / - | 0.093 / - | 0.32 / - | 3.32 / - |
| o | 0.027 / 0.014 | 0.22 / 0.115 | 0.93 / 0.46 | 7.49 / 3.67 |
| gate, up | 0.109 / 0.093 | 0.87 / 0.74 | 3.45 / 2.98 | 27.8 / 23.8 |
| down | 0.087 / 0.047 | 0.70 / 0.37 | 2.82 / 1.49 | 22.5 / 11.9 |
| norms, all-reduce waits | 0.041 / - | 0.32 / - | 1.22 / - | 9.92 / - |
| sum at 1350 MHz | 0.34 / 0.191 | 2.91 / 1.62 | 14.4 / 7.60 | 319 / 145 |
| sum at the measured clock | 0.45 | 3.93 | 19.1 | 417 |
| measured, whole program | 0.51 | 4.32 | 20.9 | 456 |

The part floors add up to the prompt's floor. The largest gap at 131072 and above is the global attention: its products with K and V are 40 % of its cycles, the rest is the exp, the row sums and moving tiles. Not explained: at the measured clock the sums stay 8 to 12 % below the measured totals; a layer of the full program takes
longer than one of the 4-layer program.
128 tokens, ms, time (FPU / DRAM floor): norms and all-reduce waits 6.1; gate, up 5.9 (2.9 / 7.2); down 4.6 (1.5 / 3.6); q, k, v, gate columns 1.2 (1.0 / 1.7); o 0.9 (0.45 / 0.7); attention and scatter 0.8; sum 19.5 at 1350 MHz of 23.4 measured; the other 4 are the start of the program and the clock, not split. A part can take less than its DRAM
floor because its weights are read ahead into the L1 rings while the part before still runs (by design; the overlap was not measured). Details and ideas not built: PREFILL.md.

## Speculative decoding: decision (2026-12-26 04:03Z)
Acceptance of the DFlash-2 drafter in fp32 on ten GPQA replies of b2, target sampled at the card's settings, steps after the first 300 reply
tokens (tokens per cycle = accepted + 1, 95% interval over the questions): 2.78 [2.52, 3.06] at K = 3, 3.53 [3.00, 4.23] at 7, 4.07 [3.20, 5.53] at 15.
Expected cycle 22-23 ms (verify of 16 rows 19.5 measured, drafter 2.65 from its design), so about 5.5 ms per token at 1 user against 14.2, 6.4 at
2 users against 15, 8 at 4. Build: yes. The text of a request does not change: a draft is kept only if it is the token the plain sampler draws.

**Snapshots were not sealed** (found 2026-12-26 04:52Z). Device jobs run from a snapshot of a commit, but kernels that include their headers as
"models/autoports/...hpp" took them from the working tree, so until 2af886df0f5 a job could mix a commit's kernels with later headers. Fixed in
tools/snapshot.sh for headers; servers still took the kernels themselves from the main checkout until 548b62ac21c (Faults found in the setup). The tables of the shipped build (b15) come from sealed snapshots; tables of older builds name their commit.

## Decisions of build b5
- **8-row attention tiles on** (sdpa8): 16 users 18.89 / 22.50 / 35.06 / 175.3 -> 16.59 / 20.10 / 31.26 / 151.0 ms per step at 4K / 32K / 131K / 1M; 1 user
  unchanged up to 131K, 23.2 -> 21.7 at 1M. Accuracy at 32K (one text, 2080 positions): KL mean 0.00135 -> 0.00145, p95 0.00551 -> 0.00597, top-1
  99.09 -> 99.09 %. The paired interval of the KL mean excludes 0, but three changes that only reorder sums move it by +0.00007 to +0.00019, so
  this test cannot resolve less than about 0.0002, and a loss of that size cannot be ruled out. Short texts (5443 positions): 0.00258 -> 0.00240,
  p95 0.00552 -> 0.00573, top-1 98.92 -> 98.97 %. The 32K bounds in DESIGN.md are the worst values of those three reorderings; they were written
  after the measurement and are wider than the old code's own numbers.
- **Second speculation lane of 8 rows: on** (off in b6 only, see Defects): a cycle takes 17.8 / 17.9 / 20.0 / 36.0 ms at 4K / 32K / 131K / 1M against 20.1 / 20.6 / 25.0 / 56.0 with 16
  rows; the speculator takes the lane that promised more tokens per ms by the last cycles. Texts equal plain decoding in 15 of 15 runs with random changes.
- **First token with speculation:** 128 tokens take 24 ms on the device with and without it. vLLM submits the first decode step before it sends the
  first token, and the adapter waited there for a whole cycle (about 22 ms); now it waits where the answer is read. This needs plugin commit 3022e08 (a model
  may mark a pending answer `host_answered`; no effect for other models). Since b6 no cycle runs on after a reply cut off by
  `max_tokens` (plugin commit 477313a: a model may ask where each request ends).

## Accuracy at short positions, build b15 (served path, 2026-12-27)
tests/test_served_accuracy.py: a part of each text prefilled, the rest decoded teacher-forced through the generator; against fp32. The code is b15's (commit 7d633fd0e2a adds documents only). Bounds for short texts: 0.00258 / 0.00552 / 98.92.

**Up to 2K** (`0.6 short`, 14 texts, 2790 positions): **KL mean 0.00238, p95 0.00399, top-1 99.10 %**, within the bounds (b14: 0.00209 / 0.00392 / 99.25). One position of agent_jinja has KL 2.1 (2.0 on b14) and makes 0.00074 of the mean.

**2K to 4K** (`0.5 mid`). "Formats alone": the fp32 model on the CPU with bfp8 weights and KV and bf16 matmul activations, at the same positions (reference/QUANT.md).

| text | n | KL mean | KL p95 | top-1 % | 94f69271dce, before b14 | formats alone, KL mean |
|---|---|---|---|---|---|---|
| chain_a, reasoning and code | 1386 | 0.0016 | 0.0043 | 99.06 | 0.0015 / 0.0041 / 98.85 | 0.0017 |
| chain_b, reasoning and code | 1386 | 0.0009 | 0.0032 | 99.06 | 0.0010 / 0.0034 / 98.70 | not computed |
| chain_agent, agentic | 437 | 0.0106; 0.0024 without position 2544 | 0.0016 | 99.08 | 0.0098 / 0.0019 / 98.86 | 0.0007 |
| golden_long, raw source code pasted by the user: a stress text, no bound (decided 2026-12-26) | 1504 | 0.066 | 0.256 | 96.28 | 0.076 / 0.389 / 95.15 | 0.048 |

- golden_long leaves the bounds once its beginning is out of the window: past 2560 the device has KL 0.176, bfp8 weights alone 0.157, bfp8 weights and KV 0.104, and bf16 rounding of the matmul inputs with full-precision weights already 0.027. This text magnifies any rounding; the device is
  above the formats alone but of their size. Following fp32 here would take weights finer than bfp8; bf16 would double the bytes each step reads.
- Position 2544 of chain_agent (KL 3.4; the text's largest value on b15 is 3.5): the end-of-turn token of a tool output. What follows it is written by the harness, never sampled, and fp32 has no clear prediction there either (its best token has 11 %).

## Accuracy up to 131K tokens (served path, build b5, 5c29791abac)
tests/test_long_accuracy.py long128k: one agent text; every stretch prefilled in chunks of 4096 tokens, then decoded teacher-forced; against fp32.

| positions | n | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| 8.9K-9.6K | 703 | 0.00065 | 0.00388 | 99.57 |
| 17.1K-17.7K | 636 | 0.00148 | 0.00500 | 98.58 |
| 32.0K-32.7K | 635 | 0.00154 | 0.00716 | 98.11 |
| 65.1K-65.8K | 724 | 0.00098 | 0.00456 | 99.59 |
| 100.9K-101.5K | 636 | 0.00230 | 0.01092 | 98.90 |
| 131.1K-131.8K | 741 | 0.00165 | 0.00688 | 99.06 |
| all | 4075 | 0.00142 | 0.00601 | 98.99 |

The attention before the 8-row tiles (f17f9e0fad7), same text and prefill: KL mean 0.00147, p95 0.00589, top-1 99.07 % over all 4075. The means are
level; the p95 of the new code is higher in all six ranges (3 to 22 %). That is not evidence of a loss: the old code with its partial sums added in
another order is higher than itself in five of the six ranges (0.00591 over all), and the new tiles with the exact exp also in five (0.00593). The old code's result
lies on the low side of chance here. An exp ten times more exact at the same cost (quartic, 14 instructions) was built and not taken: level at 131K and 32K,
but the worst of five versions on the short texts (KL mean 0.00302, p95 0.00611). These texts do not separate the exps; tables in DESIGN.md.

## Accuracy up to 262K tokens (served path, build b9)
tests/test_long_accuracy.py long512k/part262k: the text above extended to 262144 tokens, prefill in chunks of 4096 tokens, then teacher-forced decode. The stretch at 263K is three questions with answers the model wrote elsewhere, set in at that depth.

| positions | n | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| 8.9K-101.5K, five stretches (same values as above) | 3334 | 0.00136 | | 98.98 |
| 262.9K-263.8K | 937 | 0.00064 | 0.00280 | 99.36 |
| all | 4271 | 0.00120 | 0.00503 | 99.06 |

Within the 32K bounds (0.00154 / 0.00615 / 98.94). The longest context DeepSWE reached was 334K (b14).

**Up to 395K** (03143f4a127, long512k/part393k; the six stretches above give the same values to the last digit; b14's device code gives all seven again, 2026-12-27):

| positions | n | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| 394.5K-395.1K, agent text | 615 | 0.00153 | 0.00697 | 98.05 |
| all seven stretches | 4886 | 0.00125 | 0.00530 | 98.94 |

All stretches together are within the bounds. The new one alone is not, in p95 and top-1; nor is the 32K stretch of the same kind of text (0.00154 / 0.00716 / 98.11), with 360K fewer tokens before it. With 12 and 12 misses in about 620
tokens each, that points to the text rather than to the depth; the next stretch, 130K deeper, confirms it.

**Up to 525K, build b15** (534fa47e450, products with K and V at HiFi2 in prefill; long512k, 2026-12-27; prefill in chunks of 4096 tokens, then teacher-forced decode):

| positions | n | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| 8.9K-9.6K | 703 | 0.00071 | 0.00389 | 99.72 |
| 17.1K-17.7K | 636 | 0.00104 | 0.00425 | 98.90 |
| 32.0K-32.7K | 635 | 0.00165 | 0.00720 | 97.95 |
| 65.1K-65.8K | 724 | 0.00063 | 0.00321 | 99.72 |
| 100.9K-101.5K | 636 | 0.00212 | 0.01093 | 98.74 |
| 262.9K-263.8K | 937 | 0.00070 | 0.00322 | 99.15 |
| 394.5K-395.1K | 615 | 0.00183 | 0.01096 | 98.37 |
| **524.3K-525.0K** | 748 | **0.00134** | **0.00557** | **99.06** |
| all | 5634 | 0.00121 | 0.00562 | 98.99 |

All stretches together and the deepest one by itself are within the bounds (0.00154 / 0.00615 / 98.94), so the error does not grow with depth. **Three stretches of 615 to 636 tokens are outside them by themselves**, at 32.0K, 100.9K and 394.5K. The same three were outside in p95 and top-1
with HiFi3 products too (b5 and b9, tables above; 98.90 % at 100.9K), and token by token b15 and b14 do not differ significantly at any of the first seven stretches (PREFILL.md). The bounds were set on 2080 positions, three stretches together; a stretch of 600 tokens has 7 to 13 misses in it, so its own text weighs heavily. It is not that
fp32 itself is less certain there: their KL is about twice that of equally uncertain positions elsewhere. **The storage formats cause it.** The 32K text (33,510 tokens) run whole on the CPU with weights, K and V rounded to bfp8 and nothing of the device (reference/quant.py, `--set long32k`), KL mean / p95:

| positions | n | formats alone, CPU | the device, b15 |
|---|---|---|---|
| 8.9K-9.6K | 703 | 0.00044 / 0.00251 | 0.00071 / 0.00388 |
| 17.1K-17.7K | 636 | 0.00145 / 0.00524 | 0.00104 / 0.00433 |
| 32.8K-33.5K, the harder one | 741 | 0.00187 / 0.00812 | 0.00215 / 0.01017 |
| all | 2080 | 0.00126 / 0.00526, top-1 99.13 | 0.00132 / 0.00554, top-1 99.28 |

So the port adds 5 % to what bfp8 costs, and the harder stretch is outside the bounds with the formats alone. Most of it comes from the context's K, V having been computed with rounded weights: with an fp32 context that is only stored in bfp8 the same 741 positions give 0.00079 / 0.00313 (reference/tail_formats.py). b15 on the texts of 32K and 131K: 0.00132 / 0.00554 / 99.28 (2080 positions) and 0.00123 / 0.00596 / 99.04 (4075).
**Better rounding of the weights was tried and not taken** (error feedback, GPTQ; same bfp8 size and speed; reference/QUANT.md). On the boards it lowers the KL mean from 0.00238 to 0.00180 on the short texts and from 0.00120 to 0.00103 on the text up to 525K, both beyond chance, and nowhere raises it beyond chance.
But the 32K text is not better (0.00132 to 0.00140), top-1 does not improve (99.10 to 99.25, 98.18 to 97.94, 99.28 to 99.09 and 98.99 to 99.08 on the four sets), the harder stretches stay outside the bounds and the deepest one, 524.3K, moves just outside them (0.00157 / 0.00656). The rule set before the runs was a lower error on every set, and
every installation would first need 1 h 45 min of rounding. The three stretches therefore stay a known limit of bfp8 weights: bf16 weights would double the bytes and the time of every step.
Beyond 525K there is no fp32 reference: the last 131K tokens took about 12 h on this CPU, and 1M would take more than the whole run. What was checked there instead:

**Recall through the server up to 1M tokens** (serve/recall_long.py, b15, 2026-12-27; card sampling, thinking on): documentation and sources of this repository, nothing repeated, with 24 facts of one form (`the storage code of the indigo saddle is 1311625`) between 1 % and 99.9 % of the depth; one question per fact, four about items that are not in the text.

| prompt | facts found | absent items recognised | wrong answers |
|---|---|---|---|
| 518,770 tokens | 24 of 24 | 3 of 4 | 0 |
| 1,033,244 tokens | 24 of 24 | 1 of 4 | 0 |
| 1,033,237 tokens, other facts | 24 of 24 | 3 of 4 | 0 |

The five without an answer reached the test's own limit of 2,500 tokens while the model went through the files one by one; their text was read: no loop, the other notes recalled rightly. This shows that the whole context is read at 1M tokens; it does not measure KL there.

## Changes outside the model folder
tt-metal: none by this run. `git diff bringup-base` also shows 43 deleted files of `models/demos/muse_glimmer_30b*`: they come from the setup commit 13cbb50ad31, not from this run.

vllm-tt-plugin, after its base 431a5cb621b1; each new behaviour is off by default and turned on by this model's `model_capabilities` or its own answer object, the two bug fixes apply always:

| commit | what | effect here |
|---|---|---|
| 3022e08 | a pending ordinary decode may say `host_answered`: the plugin does not block on it when submitting | the first token no longer waits for the first speculation cycle, about 22 ms |
| 477313a | `spec_last_positions`: the model is told where each request ends | no cycle runs on after `max_tokens`: up to 18 ms less before the next request's first token |
| 64e7ba4 | the seeds of `n` > 1 choices stay inside int64 and never take the value that means "no seed" | `n` > 1 with any seed works; a bug fix, for every model |
| 0d0fea4 | `logprob_token_ids` is refused where the model has no block contract for it | a 400 in place of an error inside the server; a bug fix, for every model |
| d00476f | `spec_serves_logit_bias_min_p`: such requests are accepted while speculation is on and decoded without drafts, sampled on the host | API feature kept; on the CPU stand-in 71 completions equal those of a launch without speculation. In the builds since b8, checked there on the boards (serve/host_params.py). While such a request runs, nobody in its steps speculates |

The plugin's AGENTS.md (section 6) asks for a person's approval of every new model capability. The run's rules allow such switches here; before a pull request to the plugin the two new keys
(`spec_last_positions`, `spec_serves_logit_bias_min_p`) still need that approval.

## Settings the server ships with
| setting | value | why |
|---|---|---|
| precision | weights and KV bfp8; matmuls HiFi3 in decode and for prefill's q, k, v, gate and o; HiFi2 in prefill's feed-forward and in its products with K and V; sums fp32 | within the accuracy bounds; HiFi2 in decode doubles the KL and saves about 1 % |
| users / context | 16 users, up to 1048576 tokens per request, 1048576 tokens of KV shared by all | the limits in run_spec.json; accuracy against fp32 is measured to 525K (0.00134 KL mean in the last stretch; up to 1M all 48 facts set into two prompts were found) |
| idle connections | stay open for 75 s | vLLM's 5 s lose requests of clients that reuse a connection (Faults found in the setup) |
| speculation | on: DFlash-2 drafter, for up to 16 users; the text is the plain text token for token | 1.8 to 3 times the tokens/s of plain decoding |
| sampling | on the device, top_k up to 64 (the card's 1.0 / 0.95 / 64) | no step of the sweep or of the evals was sampled on the host |
| thinking | on, at the card's `xhigh`; only a request can turn it off | the default prompt is unchanged token for token |
| prefix cache | on | 98.9 % of DeepSWE's prompt tokens came from it |

## Known limits
- The KV pool holds 1048576 tokens in all: one request at the full context, or 7 at 131072 tokens with long replies; 16 users share it at up to 65536 tokens each. Further requests wait.
- The model itself sometimes repeats a list without end, up to the caller's `max_tokens` (one DeepSWE reply on b14; one or two question replies in most evals), or ends a reply inside a sentence. fp32 does the same on the replies compared (Long evals). Clients should set `max_tokens`.
- Accuracy against fp32 is measured to 525K tokens; beyond that only recall was checked, to 1033K. Over each whole long text (32K, 131K, 525K) it is within the bounds; three single stretches of 615 to 636 tokens (at 32.0K, 100.9K and 394.5K) are outside them, which bfp8 storage causes. So is `golden_long`, a stress text of pasted source code, past 2,560 tokens (Accuracy at short positions). So is `golden_long`, a stress text of pasted source code, past 2,560 tokens (Accuracy at short positions). So is `golden_long`, a stress text of pasted source code, past 2,560 tokens (Accuracy at short positions).
- With 9 to 16 users each gets one draft per cycle, so speculation gains less than with fewer users, and least at short contexts.
- Requests with `logit_bias`, `min_p` or a repetition, presence or frequency penalty are sampled on the host (50 to 62 tokens/s for one user). While one of them runs, nobody in its steps speculates. Seeded neighbours
  keep their seeds, but a draw made on the host may pick another token than the device's draw would. The same holds beside requests with `logprobs`, `top_k` outside 1 to 64, `min_tokens`, `bad_words`, `allowed_token_ids` or structured output.
- A tool result sent as several text parts gets a newline between the parts: vLLM joins them before the template sees them.
- Structured output: a schema that xgrammar cannot enforce gets a 400. A forced tool call cannot be combined with `continue_final_message` (400). `pattern` and length limits of string tool parameters are not enforced. `parallel_tool_calls: false` holds for forced calls only, not under `tool_choice` "auto".
- A reply that ends by itself (not by `max_tokens`) may leave one speculation cycle running, up to 20 ms, before the next prompt starts.
- Under a stream of long prompts the running users share the device with the prefill: 5.4 tokens/s in the worst 5 s, above the target of 5 but not by much.
- Prefill runs at the chips' 125 W power limit, at about 1000 to 1050 of 1350 MHz; cooler or higher-limited boards would be faster, none were tried.

## What was not done, with estimates
| idea | expected gain | hours | why not |
|---|---|---|---|
| decode: the exp of the attention with SFPLOADMACRO, as in prefill | at most 0.3 ms per step at 131K, 2.5 at 1M, with 1 or 2 users only | 1.5 | small bound; no gate or usual load depends on it (DESIGN.md) |
| speculation: one tile for a request's rows in the 32-row lane too | at most 1.7 ms of 32 at 131K with 8 users | not estimated | its L1 is full and the KV reads bind there |
| decode: 0.95 ms outside the layers at 16 and 32 rows | at most 0.25 ms (0.7 of it is the head's own DRAM time) | not estimated | small bound |
| prefill: quieter waits of the cores | about 1 % (1.6 of 125 W) | not estimated | below 3 %, the least gain worth a change to prefill |
| prefill: weights read once per 512 tokens | a loss: 31.9 against 30.4 J per chunk near the start, 220 against 206 J at 1M | 0.2 for the measurement | measured with the plan starved for L1; no room for a fair one |
| prefill: more than 125 W per chip, or cooler boards | the floor at 1350 MHz is about 1.35 times the clock reached | - | board settings are not this run's to change |
| vision encoder | - | - | out of scope by the run's spec |

## Hours of the attempts
The hours expected were written down before the work for a few attempts only; the others have the hours taken, from the commits and the job log, in DESIGN.md, DRAFT.md and PREFILL.md. No estimate was added afterwards.

| attempt | hours expected | hours taken | outcome |
|---|---|---|---|
| a request's rows as one attention tile, its K and V read once | 2 to 3 | 1.3 | kept (b14) |
| speculation for 5 to 8 users on 16 rows | 1 | 0.4 | off the same hour (too many KV blocks on a core), back in b10 with room for 8 groups |
| speculation on 32 rows for 5 to 16 users | 3 to 6 | about 2 | kept (b10) |
| drafts drawn together with the target's choice (coupled drafts) | 1 | 0.7 | no gain, dropped |
| one pass over the KV blocks per 512 tokens in prefill | 0.3 | 0.2 | slower, dropped |
| bfp8 weights rounded with error feedback | 2 h of CPU, then 5 to 6 for a build with all checks | 2.8, of which 1.8 unattended CPU | KL lower on two of four sets, top-1 unchanged: dropped before the build (71faefb7dad, taken out in 584c27cf822) |

## Hours and cost
From the session's own log with bringup/run_cost.py, at the end of the run; dollars are what the same tokens cost at API prices. "Active" leaves out every gap of 5 minutes or more between two actions of the main session: device jobs, evals, CPU work, or subagents working alone. A subagent's cost is also inside the work item during which it ran.

API-equivalent cost: $449 over 44.7 h (3367 model calls; tokens: output 5.1M, cache read 723.8M, input + cache write 36.4M)

| Model | $ |
|---|---|
| opus | 448 |
| sonnet | 1 |
| haiku | 0 |

| Agent | $ |
|---|---|
| main | 169.5 |
| subagent: Fused prefill programs on shared layouts | 60.6 |
| subagent: Fused DFlash-2 drafter device program | 55.0 |
| subagent: 32-row speculation program: bound, build | 46.5 |
| subagent: 8-row tiles in decode attention | 37.6 |
| subagent: fp32 reference, goldens, quant sensitivity | 31.2 |
| subagent: vLLM TT serving stack on a stand-in | 10.8 |
| subagent: Fix parser, structured output, reply log | 8.7 |
| subagent: Eval harness for four long evals and shorts | 7.7 |
| subagent: Fresh review: sampler, masks, plugin, parsers | 6.2 |
| subagent: Review of the joint attention kernels | 5.3 |
| subagent: Fresh review of KV writes and shared state | 5.0 |
| subagent: logit_bias and min_p with speculation on | 4.1 |
| subagent: Check REPORT.md against raw results | 1.0 |
| subagent: DFlash-2 facts for the drafter | 0.0 |

| Work item (status line, in order) | $ | wall h | active h |
|---|---|---|---|
| (before the first status line) | 13.0 | 0.2 | 0.2 |
| design and platform probe, reference, vLLM stand-in and eval harness in parallel | 5.5 | 0.1 | 0.1 |
| fused decode program, weight streams and FFN half | 21.9 | 0.6 | 0.6 |
| attention half of the fused decode layer, whole step | 16.6 | 1.0 | 1.0 |
| decode fidelity and ring size, generator for the server | 2.9 | 0.1 | 0.1 |
| first served build, then decode at 16 users | 24.6 | 1.7 | 1.6 |
| second served build b2, helpers and lanes | 9.3 | 0.4 | 0.4 |
| speculation verify step, ring prefill acceptance, harness fault | 12.5 | 1.1 | 0.7 |
| serve build b3 with the ring prefill | 1.8 | 0.2 | 0.2 |
| DFlash-2 speculation, drafter program and served path | 55.5 | 1.8 | 1.8 |
| serve build b4 with speculation, all short checks | 7.0 | 0.3 | 0.3 |
| wrong text in build b4 (speculation, 4 users far into their contexts) | 41.8 | 2.1 | 1.1 |
| build b5: 8-row attention tiles, 8-row speculation lane | 21.8 | 1.1 | 0.6 |
| serve build b5, all short checks | 3.8 | 0.2 | 0.1 |
| the 8-row speculation lane accepts almost no drafts (served build b5) | 21.1 | 1.0 | 0.6 |
| serve build b6 (16-row speculation lane only), all short checks; first token at 128/128 | 11.2 | 0.6 | 0.6 |
| serve build b7 (both speculation lanes, first-token fix), all short checks | 3.2 | 0.5 | 0.1 |
| long evals on build b7: DeepSWE (20), Terminal-Bench (10), GPQA (198), Omniscience (300) | 9.5 | 2.5 | 0.2 |
| odd replies in the question evals against fp32; device checks of the faster prefill attent | 3.3 | 0.5 | 0.3 |
| serve build b8 (faster prefill attention, logitbias and minp beside speculation), all shor | 2.9 | 0.9 | 0.2 |
| KV blocks spread over the DRAM banks, speculation for up to 8 users | 39.2 | 4.7 | 2.2 |
| long evals on build b10: DeepSWE (20), Terminal-Bench (10), Omniscience (300), GPQA (198) | 31.8 | 3.9 | 0.9 |
| build b11 (4574b6c4316: three defects fixed, shorter 32-row cycle): soak against plain dec | 6.7 | 0.5 | 0.4 |
| findings of the second review (server crashes, structured output, reply log) and build b12 | 18.3 | 1.9 | 0.9 |
| short prompts share a prefill chunk (first token at 2 to 16 users), then build b13 with it | 7.0 | 0.6 | 0.4 |
| attention of a request's rows as one tile, its K, V read once for all of them (speculation | 18.7 | 1.7 | 1.7 |
| build b14 (a request's rows as one attention tile, the window's start), all short checks | 2.9 | 0.8 | 0.3 |
| long evals on build b14: DeepSWE (20), Terminal-Bench (10), GPQA (198), Omniscience (300), | 6.2 | 1.8 | 0.3 |
| GPQA (198) and Omniscience (300) on build b14; every gate is met on it | 2.7 | 1.2 | 0.2 |
| the DeepSWE reply that ran into the cap (replay on b14) and the 131K sweep with 2 to 7 use | 2.4 | 0.8 | 0.2 |
| the global attention's products at HiFi2 in prefill (13 % less time per chunk at 1M, 5.6 % | 5.2 | 1.4 | 0.5 |
| build b15 (534fa47e450: global and sliding attention's products with K and V at HiFi2 in p | 6.9 | 4.3 | 0.4 |
| final tables on build b15, the build to ship | 5.3 | 0.6 | 0.2 |
| is the error of the harder stretches at 32K and beyond that of the storage formats (whole  | 2.2 | 0.6 | 0.1 |
| error-feedback rounding of the bfp8 weights (same speed; aims at the error the storage for | 4.2 | 3.0 | 0.3 |
| final report on build b15 (hours and cost, a last read-through) | 0.2 | 0.0 | 0.0 |

## Versions
Claude Code 2.1.358, model claude-opus-5-6, bring-up plugin 0.2.1. Stack: tenstorrent/agentic-models@19d964d7ad62; tt-metal 57d4ca8d9112 + 36 patches (`bringup-base`, 863da32db8f); vllm-tt-plugin f6fe76b63366 + 17 patches (431a5cb621b1), then
the commits above; vLLM 0.32.0. Host: Ryzen 7 9700X, 249 GB, 2 p300c cards (4 Blackhole chips), firmware 19.8.1.0, KMD 2.10.0. The run's spec: run_spec.json beside this file.

## Incidents
- 2026-12-26, about 07:23 to 07:33Z: I stopped one of my own running device jobs (a stress test whose reference was wrong). The job runner then
  reset the boards as it does after an unclean exit; that `tt-smi -r` hung past its 300 s limit and device 3 dropped off PCIe. One more
  whole-board reset under the job lock brought all four chips back (44 s). Four queued jobs failed for this reason only and were run again
  or replaced. Since then running device jobs are left to end by themselves.

## Work items (the status lines so far, for bringup/run_cost.py)
- current item: design and platform probe, reference, vLLM stand-in and eval harness in parallel | started: 2026-12-25T22:50Z
- current item: fused decode program, weight streams and FFN half | started: 2026-12-25T22:57Z
- current item: attention half of the fused decode layer, whole step | started: 2026-12-25T23:31Z
- current item: decode fidelity and ring size, generator for the server | started: 2026-12-26T00:27Z
- current item: first served build, then decode at 16 users | started: 2026-12-26T00:36Z
- current item: second served build b2, helpers and lanes | started: 2026-12-26T02:15Z
- current item: speculation verify step, ring prefill acceptance, harness fault | started: 2026-12-26T02:41Z
- current item: serve build b3 with the ring prefill | started: 2026-12-26T03:46Z
- current item: DFlash-2 speculation, drafter program and served path | started: 2026-12-26T03:58Z
- current item: serve build b4 with speculation, all short checks | started: 2026-12-26T05:43Z
- current item: wrong text in build b4 (speculation, 4 users far into their contexts) | started: 2026-12-26T06:03Z
- current item: build b5: 8-row attention tiles, 8-row speculation lane | started: 2026-12-26T08:07Z
- current item: serve build b5, all short checks | started: 2026-12-26T09:16Z
- current item: the 8-row speculation lane accepts almost no drafts (served build b5) | started: 2026-12-26T09:30Z
- current item: serve build b6 (16-row speculation lane only), all short checks; first token at 128/128 | started: 2026-12-26T10:28Z
- current item: serve build b7 (both speculation lanes, first-token fix), all short checks | started: 2026-12-26T11:01Z
- current item: long evals on build b7: DeepSWE (20), Terminal-Bench (10), GPQA (198), Omniscience (300) | started: 2026-12-26T11:33Z
- current item: odd replies in the question evals against fp32; device checks of the faster prefill attention | started: 2026-12-26T14:06Z
- current item: serve build b8 (faster prefill attention, logit_bias and min_p beside speculation), all short checks | started: 2026-12-26T14:33Z
- current item: KV blocks spread over the DRAM banks, speculation for up to 8 users | started: 2026-12-26T15:27Z
- current item: serve build b9 (KV blocks spread over the banks), all short checks and a sweep on the used server | started: 2026-12-26T16:35Z
- current item: drafter for up to 8 users (room for 8 groups, a race in its head), 32-row speculation program | started: 2026-12-26T17:36Z
- current item: serve build b10 (speculation for up to 16 users, faster norms), all short checks and the full sweep | started: 2026-12-26T19:14Z
- current item: long evals on build b10: DeepSWE (20), Terminal-Bench (10), Omniscience (300), GPQA (198) | started: 2026-12-26T19:58Z
- current item: three defects of all builds so far fixed (storage at multiples of 8192, shared prefixes within a prefill call, dead streams); full checks on the build with the fixes | started: 2026-12-26T21:53Z
- current item: build b11 (4574b6c4316: three defects fixed, shorter 32-row cycle): soak against plain decoding, all short checks | started: 2026-12-27T00:02Z
- current item: findings of the second review (server crashes, structured output, reply log) and build b12 with them | started: 2026-12-27T00:33Z
- current item: short prompts share a prefill chunk (first token at 2 to 16 users), then build b13 with it | started: 2026-12-27T02:26Z
- current item: attention of a request's rows as one tile, its K, V read once for all of them (speculation at 131K and 1M) | started: 2026-12-27T03:05Z
- current item: build b14 (a request's rows as one attention tile, the window's start), all short checks | started: 2026-12-27T04:48Z
- current item: long evals on build b14: DeepSWE (20), Terminal-Bench (10), GPQA (198), Omniscience (300), after its speed sweeps | started: 2026-12-27T05:36Z
- current item: GPQA (198) and Omniscience (300) on build b14; every gate is met on it | started: 2026-12-27T07:24Z
- current item: the DeepSWE reply that ran into the cap (replay on b14) and the 131K sweep with 2 to 7 users | started: 2026-12-27T08:37Z
- current item: the global attention's products at HiFi2 in prefill (13 % less time per chunk at 1M, 5.6 % at 131K, 1.3 % at 32K): paired accuracy | started: 2026-12-27T09:24Z
- current item: build b15 (534fa47e450: global and sliding attention's products with K and V at HiFi2 in prefill; 1M prompt 453 and 458 s for 513 and 518): short checks, sweeps, then the gated evals again | started: 2026-12-27T10:43Z
- current item: final tables on build b15, the build to ship | started: 2026-12-27T15:00Z
- current item: is the error of the harder stretches at 32K and beyond that of the storage formats | started: 2026-12-27T15:41Z
- current item: error-feedback rounding of the bfp8 weights | started: 2026-12-27T16:18Z
- current item: final report on build b15 (hours and cost, a last read-through) | started: 2026-12-27T19:05Z
