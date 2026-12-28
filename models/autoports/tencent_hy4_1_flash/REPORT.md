Status: current: finished, budget reached 2026-12-28T11:14Z, nothing running, boards free; all four gates met on the build that ships, a4b9b169314, and every eval score in section 5 belongs to the build named in its row | started at: 2026-12-28T11:17:00Z | next: nothing | decode DRAM utilization (b1, 32K): 0.80 (5.98 ms per step on real pages, floor 4.80, measured on b65827b9127, same kernels; target 0.5)

# Hy4.1-flash on QB2: report

Started 2026-12-25T23:14:25Z, budget 60 h. Run spec: `run_spec.json` beside this file. How each result came about, with the defects found on the way, is in
`HISTORY.md`; design and per-stage numbers in `DESIGN.md`, `DECODE16.md`, `PREFILL.md`, `SPECULATIVE.md`; accuracy in `ACCURACY.md`, checks of single stages in `CHECKS.md`, hours per attempt in `HOURS.md`.

## Gates

"Measured" is the result on the build that ships, a4b9b169314, and all four gates are met on it.

| Gate | Needed | Measured | Met | Commit |
|---|---|---|---|---|
| API parameter tests | 22 of 22, no waivers | 22 of 22 (thinking off in the test requests only; 2026-12-27 19:51Z) | **met** | a4b9b169314 |
| Served 128/128, 1 user | FUNCTIONAL (>= 9.9 tok/s) | 162.6 and 163.4 tok/s, first token 70 and 73 ms (fresh server, 2026-12-28 00:30Z; 157.3 and 71 ms on 12-27 19:40Z; 100 requests each, random prompts): tier COMPLETE (>= 49.5 tok/s and <= 278 ms) | **met** | a4b9b169314 |
| SWE-bench Pro V1, 10 tasks | >= 3 solved | **7 of 10 audited** (8 raw) | **met** | a4b9b169314 |
| Terminal-Bench 2.1, 10 tasks | >= 3 solved | **5 of 10 audited** (7 raw) | **met** | a4b9b169314 |

| Target, not a gate | Wanted | Measured | Commit |
|---|---|---|---|
| Decode DRAM utilization, 1 user, 32768 | 0.5 | 0.80 | b65827b9127 (5.98 ms on real pages, floor 4.80) |
| Users at once | 16 | 16 | a4b9b169314 |
| Context per request | 131072 at least, 1048576 where accuracy holds | 1,048,576: a prompt of 1,047,808 tokens is answered after 278 s, 4 of 4 facts found in 1,040,384 tokens; accuracy at 131,072 on the edge of the bound, behind a million no growth of the error seen (section 4) | a4b9b169314 |
| Shared KV pool | 1,048,576 tokens | 1,572,864 | a4b9b169314 |
| Mixed load, 16 users decoding while 32768-token prompts arrive | nobody below 5 tok/s | slowest 7.0 tok/s, 0 of 87 windows of 2 s below 5 | a4b9b169314 |

## 1. Decode

DRAM utilization = (bytes a chip must read per step / 512 GB/s) / measured step. All tables are measured on real pages of the pool.

**One user, real pages, build b65827b9127 (kernels and programs of the build that ships, a4b9b169314, which differs only in the host code of the prefix cache)** (`tests/test_one_ab.py ... real`, 1227_172339_spec, 2026-12-27 18:09-18:17Z, PASS; free sampled steps, three turns that differ by at most 0.002 ms, every block of the longest context its own; 1M is 1,046,528):

| Context | ms per step | Floor, ms | DRAM utilization | tok/s |
|---|---|---|---|---|
| 4096 | 5.95 | 4.79 | 0.81 | 168 |
| 32768 | 5.98 | 4.80 | 0.80 | 167 |
| 131072 | 6.33 | 4.84 | 0.76 | 158 |
| 1048576 | 6.77 | 5.18 | 0.77 | 148 |

Part by part, ms measured / floor / gap, from clocks written in the step itself (that build is 0.006 to 0.008 ms slower; the parts' sum and the step by the host's clock agree within 0.1 %):

| Part | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|
| Experts, 41 layers | 2.99 / 1.84 / 1.15 | 2.98 / 1.84 / 1.14 | 3.01 / 1.84 / 1.17 | 3.00 / 1.84 / 1.16 |
| Sparse attention, 12 | 0.95 / 0.47 / 0.48 | 0.96 / 0.48 / 0.48 | 1.19 / 0.52 / 0.67 | 1.60 / 0.86 / 0.74 |
| Window attention, 30 | 1.55 / 2.17 / -0.62 | 1.58 / 2.17 / -0.59 | 1.68 / 2.17 / -0.49 | 1.70 / 2.17 / -0.47 |
| Engram, 4 | 0.19 / 0.05 / 0.14 | 0.19 / 0.05 / 0.14 | 0.19 / 0.05 / 0.14 | 0.19 / 0.05 / 0.14 |
| Head and sampler | 0.15 / 0.19 / -0.04 | 0.15 / 0.19 / -0.04 | 0.15 / 0.19 / -0.04 | 0.15 / 0.19 / -0.04 |
| Dense MLP, 1 | 0.05 / 0.07 / -0.02 | 0.05 / 0.07 / -0.02 | 0.05 / 0.07 / -0.02 | 0.05 / 0.07 / -0.02 |
| Start, between steps | 0.08 / 0 / 0.08 | 0.08 / 0 / 0.08 | 0.08 / 0 / 0.08 | 0.08 / 0 / 0.08 |

A negative gap is not a wrong floor: these parts' weights are read early, while the experts' ids are still being chosen, so their bytes fall into the part before. The gap has to be read over the whole step: 1.16 / 1.19 / 1.51 / 1.59 ms.
About 0.32 ms of it are bytes read beyond the floor because of how the weights lie in the banks (floor as built 5.11 / 5.12 / 5.16 / 5.50 ms).
Way here at 32K: 6.33 ms, then 6.16 with ring 56 + 8 and the faster choice of groups (bc549f4121c), now 5.98 with the window's page read whole; at 1M 8.54, 6.95, 6.77. Every one of these steps left all logits equal bit for bit.

**16 users on 16 different real texts, read by prefill at their true positions, build b65827b9127 (same kernels and programs as a4b9b169314)** (tests/test_real16.py of 61f94aba6e0, 1227_172337_real16, 2026-12-27 17:24-17:35Z, one run, 256 steps for each figure,
no wait given up in any round, no late rows from the host). At 128K and 1M the users share the first 126,976 / 1,044,480 tokens; the pool holds 1.5M tokens, so 16 separate texts of 1M do not fit (not required):

| Context | Temperature 1, ms | tok/s, all / per user | Greedy, ms | The texts' own tokens forced, ms | Counted steps, ms | Experts read per layer | Floor, ms | DRAM utilization |
|---|---|---|---|---|---|---|---|---|
| 4096 | 24.08 | 665 / 41.5 | 24.02 | 24.17 | 24.38 | 174.1 | 18.14 | 0.74 |
| 32768 | 23.84 | 671 / 41.9 | 23.74 | 24.22 | 24.28 | 172.1 | 18.15 | 0.75 |
| 131072 | 23.66 | 676 / 42.3 | 23.52 | 24.44 | 24.35 | 163.1 | 18.02 | 0.74 |
| 1048576 | 30.95 | 517 / 32.3 | 30.86 | 31.87 | 31.84 | 166.2 | 23.78 | 0.75 |

Experts, floor and utilization belong to the counted steps (8 of the forced 256, each run several times). Part by part, ms measured / floor / gap; the items' sum and the step by the host's clock differ by 0.48 to 0.58 ms, which are the last two rows:

| Part | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|
| Experts, 41 layers | 17.01 / 14.44 / 2.57 | 16.83 / 14.29 / 2.55 | 16.11 / 13.57 / 2.54 | 16.35 / 13.81 / 2.54 |
| Sparse attention, 12 | 2.17 / 0.70 / 1.47 | 2.49 / 0.88 / 1.62 | 3.28 / 1.47 / 1.82 | 10.48 / 6.97 / 3.51 |
| Window attention, 30 | 4.29 / 2.69 / 1.60 | 4.02 / 2.69 / 1.33 | 4.01 / 2.69 / 1.32 | 4.01 / 2.69 / 1.32 |
| Engram, 4 | 0.34 / 0.05 / 0.29 | 0.34 / 0.05 / 0.29 | 0.34 / 0.05 / 0.29 | 0.34 / 0.05 / 0.29 |
| Dense MLP, 1 | 0.08 / 0.07 / 0.01 | 0.08 / 0.07 / 0.01 | 0.08 / 0.07 / 0.01 | 0.08 / 0.07 / 0.01 |
| Head | 0.19 / 0.19 / 0.00 | 0.19 / 0.19 / 0.00 | 0.19 / 0.19 / 0.00 | 0.19 / 0.19 / 0.00 |
| Start and between steps | 0.29 / 0 / 0.29 | 0.32 / 0 / 0.32 | 0.34 / 0 / 0.34 | 0.39 / 0 / 0.39 |

The experts' gap is fixed cost: an experts' item takes 1.95 us per different expert and 75 us beside it. Tables before this one (738 tok/s at 32K) came from a synthetic state and were too good above 4K; they are in HISTORY.md.

Speculative decoding with the checkpoint's own drafter (`HY41_SPEC=3`, off: a sure token was lost at one position of a source file and the cause was not fully found, ACCURACY.md): 207 tok/s at 700 tokens and 206 at 2,300
for one user at temperature 0.9, against about 160 without (measured on the boards, one text, 4 seeds; not yet through the server).

## 2. Prefill

FPU utilization = FPU floor / measured. With routed experts a chunk also has to read its experts, so the floor of all limits (stage by stage the largest of FPU, DRAM and the links between the chips) is given too.

**Build b65827b9127 (same kernels and programs as a4b9b169314)** (tests/test_p_table.py, 1227_165824_p_table_try and p_table1m, 2026-12-27; one user, real text, chunks of 128, 512 and 2048 as the server cuts them, with its page writes and snapshots, without HTTP, vLLM and tokenizer; 20, 5, 2, 1 and 1 rounds):

| Tokens | Prefill, s | First token, s | Tokens/s | FPU floor, s | FPU utilization |
|---|---|---|---|---|---|
| 128 | 0.0610 | 0.0678 | 2,100 | 0.0030 | 0.05 |
| 4096 | 0.490 | 0.498 | 8,360 | 0.0984 | 0.20 |
| 32768 | 4.61 | 4.62 | 7,110 | 0.832 | 0.18 |
| 131072 | 21.73 | 21.74 | 6,030 | 3.40 | 0.16 |
| 1048576 | 266.5 | 266.5 | 3,940 | 31.73 | 0.12 |

Gap part by part, seconds measured (FPU floor), share of the whole gap. The parts are counted up from a profile of six layers at position 0 on the same build; the last row is what the prompt takes beyond them, so it also holds host time and the profile's error (negative at 128):

| Part | 128 | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|---|
| Experts | 0.0354 (0.0010), 59 % | 0.136 (0.031), 27 % | 1.09 (0.24), 22 % | 4.35 (0.98), 18 % | 34.8 (7.8), 12 % |
| Sparse attention, as at position 0 | 0.0037 (0.0001), 6 % | 0.067 (0.003), 16 % | 0.54 (0.02), 14 % | 2.15 (0.10), 11 % | 17.2 (0.8), 7 % |
| Sparse attention's growth with the prefix, host | -0.0043, -7 % | 0.040 (0.002), 10 % | 1.01 (0.05), 25 % | 7.31 (0.29), 38 % | 151.1 (6.8), 61 % |
| Exchanges between the chips, layer boundary | 0.0080 (0), 14 % | 0.105 (0), 27 % | 0.84 (0), 22 % | 3.37 (0), 18 % | 27.0 (0), 11 % |
| Matmuls: attention, o_proj, router, shared expert | 0.0123 (0.0015), 19 % | 0.065 (0.049), 4 % | 0.52 (0.40), 3 % | 2.09 (1.58), 3 % | 16.7 (12.7), 2 % |
| Sliding attention | 0.0029 (0.0004), 4 % | 0.033 (0.013), 5 % | 0.26 (0.11), 4 % | 1.04 (0.42), 3 % | 8.3 (3.4), 2 % |
| Engram, start, layer 0's MLP, format changes | 0.0017 (0), 3 % | 0.033 (0.001), 8 % | 0.26 (0.01), 7 % | 1.06 (0.04), 6 % | 8.4 (0.3), 3 % |
| Choice of the 16 experts | 0.0013 (0), 2 % | 0.011 (0), 3 % | 0.09 (0), 2 % | 0.36 (0), 2 % | 2.9 (0), 1 % |

**Why the FPU is not the limit.** The floor of all limits (stage by stage the largest of FPU, DRAM and the links between the chips) is 34.8 ms for a chunk of 128, about 52 for 512 and about 101 for 2048, against 61, 98.6 and 240 ms at position 0: utilization of that floor 0.57 / 0.53 / 0.42.
At 128 tokens reading the experts' weights alone takes 30.7 of their 35.4 ms. At long prompts the sparse attention scores every earlier group of four tokens for every new token, and a chunk of 2048 takes 240 ms at the start and 608 in the last half of a million. PREFILL.md has every part.

Through the server: section 3.

## 3. Served speed

**The build that ships, a4b9b169314, server with bare defaults** (no `HY41_*` variable; thinking on, temperature 0.9; round 3, 2026-12-27 19:37-20:15Z, through vLLM and HTTP):

| Point | Measured | Floor |
|---|---|---|
| 128 in / 128 out, 1 user, 100 requests in a row | **163.4 and 162.6 tok/s, first token 73.4 and 69.7 ms: COMPLETE** (needs 49.5 tok/s and 278 ms; two runs on a fresh server, 2026-12-28); 157.3 and 71.3 on 12-27, 162.6 and 69.8 on b65827b9127, same kernels: runs differ by up to 4 % | 4.79 ms a step = 209 tok/s; first token 34.8 ms (one chunk of 128, floor of all limits) and one decode step 4.8 |
| 16 users decoding while 32,768-token prompts arrive (`serve/checks/mixed_load.py`) | slowest user 7.0 tok/s, mean 24.6; 0 of 87 windows of 2 s below 5; longest gap 0.39 s | target: nobody below 5 |
| first token of the arriving prompts | 15.4 s mean, 21.2 at most: 9.3 waiting for a slot (all 16 are in use), 6.0 reading | 4.6 s alone on the boards |

Tier by the served-speed skill's formula (11.31e9 parameters read a step, 155.6e9 in all, 2 bytes each, 560 GB/s a chip): 1.65 and 1.64 times the decode ceiling and 0.53 and 0.50 times the first token's; above the ceiling because the experts are read at 4 bits, not 16.

First token by prompt length, cold, 1 user, random tokens (2 requests each, the last two lengths 1):

| Prompt | 128 | 512 | 2048 | 4096 | 8192 | 32768 | 131072 | 1047808 |
|---|---|---|---|---|---|---|---|---|
| First token, s | 0.070 | 0.106 | 0.250 | 0.511 | 1.076 | 4.91 | 23.3 | 277.9 |
| FPU floor of the prefill, s | 0.003 | 0.012 | 0.049 | 0.098 | 0.203 | 0.832 | 3.40 | 31.7 |

By users and prompt length on real text, 1,024 tokens each (8 users: 8,192), counted while all users decode (`serve/checks/sweep.py`):

| Users | Prompt | Tokens/s per user | Total | First token cold, s: first / mean / last user | First token, prompt cached, s |
|---|---|---|---|---|---|
| 1 | 128 | 160.2 | 160.2 | 0.074 | 0.072 (too short for the cache) |
| 1 | 4096 | 168.3 | 168.3 | 0.518 | 0.118 |
| 1 | 32768 | 167.6 | 167.6 | 4.73 | 0.144 |
| 1 | 131072 | 160.2 | 160.2 | 22.3 | 0.200 |
| 2 | 4096 | 87.8 | 175.7 | 0.52 / 0.78 / 1.04 | 0.188 |
| 2 | 32768 | 87.9 | 175.8 | 4.77 / 7.16 / 9.55 | 0.215 |
| 3 | 4096 | 80.0 | 240.0 | 0.51 / 1.03 / 1.54 | 0.266 |
| 8 | 118784 | 56.5 | 452.1 | 20.2 / 90.1 / 160.1 | 0.867 |
| 16 | 128 | 43.7 | 698.5 | 0.08 / 0.61 / 1.13 | 0.94 (too short for the cache) |
| 16 | 4096 | 43.5 | 695.6 | 0.52 / 4.38 / 8.25 | 1.34 |
| 16 | 32768 | 44.2 | 706.8 | 4.83 / 40.8 / 76.7 | 1.49 |

- One user through the server is as fast as the program alone (167.6 against 167 tok/s at 32,768). Prompts are read one after the other, so many cold long ones at a time wait for each other: that is the largest remaining cost of a cold start with 16 users.
- From two users on the 16-user program runs; its step hardly depends on how many of its rows are in use, which is why two users get 88 tok/s each and not 160.
- **Share of decode steps sampled on the host in the sweeps and the mixed load: 0 % (0 of 19,346).** Only requests with logprobs or penalties are sampled there.
- The same request four times beside 15 others: 0 of 14 cases differ (`repeat_busy.py`). One user against 16: six known differences (section Known limits).

**Found in round 2 (2026-12-27 18:52Z, b65827b9127) and fixed in a4b9b169314: eight users with 118,784 tokens each read everything again on their next request** (first token after 99 s on average instead of 0.2 s; nothing from the cache). The key-value rows were still there, but a request can only continue where a snapshot
of the sliding windows exists; there are 48 (39 MB a chip each), and a long prompt left seven inside itself, so eight users drove out each other's ends. Now snapshots inside a prompt, those a request has already continued from and the unused end of a finished turn go first above 12 of them.
`tests/test_prefix_index.py` (host): 8, 12 and 16 users with 32,768 to 122,880 tokens over four turns, 0 of 29 cases wrong; 18 wrong with the old order. Only host code differs from b65827b9127, so the decode, prefill and accuracy figures measured on that build hold. Round 1's evals lost little by it (24,000 of 36 million cached tokens in SWE-bench Pro, 88,000 of 12 million in Terminal-Bench).

## 4. Accuracy

Everything is compared with the original weights in fp32 on the host (`ref/`), on tokens the served model wrote itself, by KL divergence per position and by how often the first choice is the same (top-1). Every measurement, with logs, rules and dead ends: `ACCURACY.md`.

**Bounds, set before the results they judge.** The four own_* texts together (11,188 positions, up to 4K): KL mean at most 0.020, top-1 at least 95.0 %, and from position 2,048 on top-1 not more than 1 point lower. own_131k and own_131k_b, each alone, the first two. Changes of a setting: paired KL at most +0.0003 (95 % upper end +0.0008).

Results with the fitted 4-bit experts, the default of the build that ships. They were measured on 9c9cdc187cb and later builds; every later change of decode left all logits equal bit for bit, and the last change of prefill moved KL by -0.00011 (95 % -0.00039 to +0.00013, 11,619 positions):

| Text, position | Program | Positions | KL mean | Top-1, % | Bound |
|---|---|---|---|---|---|
| own_*, up to 4K | 16 users | 11,188 | 0.0114 | 96.35 | met |
| own_*, from 2,048 on | 16 users | 4,424 | 0.0106 | 95.91 (0.74 below the earlier ones) | met |
| own_swe32k, five prompts up to 32,868 tokens read by prefill | one user | 3,508 | 0.0041 | 98.20 | met |
| own_131k, behind 130,431 | one user / 16 users | 640 | 0.0085 / 0.0084 | 96.09 / 96.25 | met |
| own_131k_b, behind 127,744 (another text, more positions) | one user | 3,072 | 0.0138 +-0.0018 | **94.987** (2,918; 2,919 needed) | KL met, **top-1 missed by one position** |
| the same, behind 127,999 | 16 users | 3,072 | 0.0139 +-0.0018 | 95.05 (2,920) | met by one position |

Behind a million tokens no full fp32 pass exists. fp32 continued on the state the boards had stored gives, against a decode step of the boards (first round's build, plain experts; 640 positions each): KL 0.0083, 0.0066, 0.0089, 0.0054 and 0.0073 behind 32,768, 131,072, 262,144, 524,288 and 1,047,808, top-1 96.1 to 98.0 %: no growth with the position.
That leaves out the error of the stored state, which is known up to 131K only (KL 0.0012 to 0.0049). Through the server all four facts hidden in 1,040,384 tokens are found (Known limits has the one question that failed). **So the build ships with a context of 1,048,576**; 131,072 is the longest at which accuracy is measured in full.

**Where the distance from fp32 comes from: the 4-bit experts, not the programs.**

- own_131k_b: fp32 arithmetic with our number formats gives KL 0.0110, of which the experts alone 0.0101; the boards behind fp32's own rows 0.0110. The other 0.003 come with the rows that the boards' prefill wrote.
- end026 (an end of a Terminal-Bench reply, 7,300 tokens): fp32 arithmetic with all our weight formats from position 0 gives KL 0.0218 and top-1 92.97 %, the boards 0.0215 and 92.97 %.
- Fitting the 4-bit values (GPTQ on the model's own text, no text of any eval) took own_* from KL 0.0169 to 0.0114 at the same size and speed; all 16 texts gain. One condition set by its author was missed: no token with a new error above KL 1 (4 new, 11 gone).
- 8-bit experts fit in five layers at most and would give about 0.0012 KL for 0.14 ms per step with one user and 1.2 ms with 16: not done.

**Text the model only reads** (user text, source files behind a long session) is predicted differently by any two correct ways of computing: KL 0.8 to 1.1 between our own chunk sizes, 0.7 to 1.2 between fp32 and fp32 with noise of 0.0007 to 0.0016. The predictions are as good as fp32's (first round's build, 6,912 positions of source files: the text's own token is the first choice in 42 to 50 % for both).

**Missed, and reported as missed:**

| Check | Limit | Measured | What is known |
|---|---|---|---|
| own_131k_b, one user, top-1 | 95.0 % | 94.987 % | 4-bit experts; with 16 users the same text is on the other side of the limit: chance decides |
| Tokens the model wrote, largest KL between ways of reading the same prompt | 0.005 | end026 0.0057, end030 0.0054 | noise of bf16's size explains 0.47 and 0.45 of it, the rule asked for half: open. own_swe32k 0.0003 and a repeated session 0.0011 meet it |
| own_131k, one user, 513 positions, plain experts (builds up to 1ad471a7b39) | 95.0 % | 94.93 % | passes with the fitted experts (96.88 %) |
| end030, distance from fp32 | none set | 0.0237, of it 0.0100 from the formats | the rest is not explained |

## 5. Evals

| Eval | Result | 95 % interval (Wilson) | Wall time | Steps sampled on the host | Build |
|---|---|---|---|---|---|
| GPQA-10 | 10 of 10, none cut off, 112,128 tokens | 72-100 % | 446 s, 10 at once | 0 of 43,641 | **a4b9b169314** |
| SWE-bench Pro short | 2 of 2 raw, 1 of 2 audited; 130 requests, 0 errors, 46,654 tokens; 127 of 130 requests start from a cached prefix | raw 34-100 %, audited 9-91 % | 774 s, 2 at once | 0 of 39,162 | **a4b9b169314** |
| **SWE-bench Pro V1, 10 tasks (gate)** | 8 of 10 raw; **7 of 10 audited**; 810 requests, 0 errors, 236,713 tokens; 796 of 810 requests start from a cached prefix (35,401,984 tokens from the cache, 1,020,051 read) | raw 49-94 %, audited 40-89 % | 2,272 s, 4 at once | 0 of 145,358 | **a4b9b169314** |
| **Terminal-Bench 2.1, 10 tasks (gate)** | 7 of 10 raw; **5 of 10 audited**; all 10 graded; 402 requests, 0 errors, 1,003,695 tokens; 383 of 402 requests start from a cached prefix (15,479,552 tokens from the cache, 851,115 read) | raw 40-89 %, audited 24-76 % | 5,847 s, 4 at once | 0 of 526,671 | **a4b9b169314** |
| SWE-bench Pro V1, 10 tasks (gate), first round | 8 of 10 raw; **4 of 10 audited** (a pass that fetched anything from a forge or package index counts as failed); 838 requests, 0 errors, 214,724 tokens; 824 of 838 requests start from a cached prefix | raw 49-94 %, audited 17-69 % | 3,666 s, 4 at once | 0 of 156,095 | 1ad471a7b39, drafter off |
| Terminal-Bench 2.1, 10 tasks (gate), first round | 9 of 10 raw; **8 of 10 audited**; one task was never graded (grader timed out) and counts as not solved here; 333 requests, 0 errors, 948,489 tokens; 315 of 333 requests start from a cached prefix | raw 60-98 %, audited 49-94 % | 5,538 s, 4 at once | 0 of 515,784 | 1ad471a7b39, drafter off |
| GPQA Diamond, 198 (report only) | 180 of 198 = 90.9 %; 2 cut off at the length limit without an answer; 0 errors, 2,008,683 tokens. Biology 15 of 19, chemistry 82 of 93, physics 83 of 86 | 86.1-94.2 % | 3,077 s, 16 at once | 0 of 148,870 | **a4b9b169314** |
| MMLU-Pro, 500 seeded (report only) | 423 of 500 = 84.6 %; none cut off; 0 errors, 1,877,522 tokens. Lowest: other 26 of 36, health 27 of 36; highest: math 35 of 36 | 81.2-87.5 % | 2,973 s, 16 at once | 0 of 131,382 | **a4b9b169314** |

SWE-bench Pro on the build that ships: the audit takes off qutebrowser, where the model looked at the upstream repository. The two failures are the same tasks as in the first round (flipt, webclients). No task was cut off, no request failed.

Terminal-Bench on the build that ships, read by hand: the audit takes off caffe-cifar-10 (a `git clone` of Caffe) and torch-tensor-parallelism, where the model only asked whether pypi.org answers, so 6 would be fair and 5 is what is reported. The three failures, all solved in the first round, are misses of the
answer, not garbled output: llm-inference-batching-scheduler passes 5 of 6 tests and is 0.4 % above the allowed cost in one bucket; overfull-hbox passes 3 of 4 and changed text it may not change; make-mips-interpreter ran into its limit of 90 minutes (first round: done after 83). 3 replies were cut off at 32,768 tokens and 3
hold stray special tokens the scan lists, as many of each as in the first round (see "Replies that do not end cleanly"). 9 and 7 of 10 are no significant difference (Fisher p 0.58).

SWE-bench Pro, first round, read by hand: in 3 of the 8 solved tasks (teleport, openlibrary, qutebrowser) the model fetched the upstream fix from GitHub, as the open network of the tasks allows; rightly taken off. In one
(ansible-949c50) it only tried whether pypi.org answers; the audit takes that off too, so 5 of 10 would be fair, and 4 is what is reported. The two failures are the model's: the patches run and miss tests of the new behaviour
(flipt: TestLoad's two cases of environment variables; webclients: 3 of 4 tests of remote images). The scan's 4 "tool-call parse failures" include summaries that the harness asks for in plain text; one reply of 838 holds a second
end-of-thinking tag in its text.

Terminal-Bench, first round, read by hand: the harness prints 9/9 because it leaves the ungraded task out; the table counts it. In that task (torch-tensor-parallelism) 11 of the grader's 13 tests had passed when the twelfth, four
processes over gloo, stood still until the grader's limit of 1,800 s; the same test with the model's file, repeated on this host, passed 34 of 34 times (torch 2.11 there, 2.7 in the grader), so chance is likely, not proven. The audit takes off caffe-cifar-10 for a `git clone` of Caffe.

**Replies that do not end cleanly: the original model's own behaviour (decided 2026-12-27 07:10Z).** In Terminal-Bench the reply is a JSON object in plain text. In 83 of 321 replies with valid JSON the token after it is not the end of the turn but `</arg_value>` (80) or `</think>` (3); some of
these ramble on, 7 up to the cap of 32,768 tokens. While the history holds no such token it is 7 of 195 replies (3.6 %), afterwards 76 of 126: the model copies itself. SWE-bench Pro, with real tool calls, has 1 in 838. Being measured:
the probability of these tokens in fp32 and on the devices at the same places (result below). Rule fixed before (2026-12-27 05:10Z): more than 1.5 times fp32's expected count, and more than 0.5 % per reply above it, is a defect of this build.
Measured on the devices (05:48Z and 06:02Z, 9c9cdc187cb, the position reached as served): it is the model's probabilities, not the sampler; most replies have the end of the turn above 0.99, some far below. Expected wrong endings over
the 34 replies fixed for the comparison with fp32: 3.05 with the plain experts (16-user program 3.00), 4.67 with the fitted ones; over 65 replies 5.27 and 7.91 (+0.041 +-0.016 per reply). Whether the fitted experts do harm here or are
nearer to the original is decided by fp32, rule fixed 06:03Z before its result: a set of experts whose expected count is above 1.5 times fp32's (and more than 0.5 % per reply above it) is not shipped if the other one holds; if both hold
or both fail, the fitted ones stay unless their error of the end token's probability is larger by more than two standard errors.

| 34 replies (fixed before; ref/end_token_list.json) | Expected wrong endings | against fp32 | per reply above fp32 | mean error of the end token's probability |
|---|---|---|---|---|
| fp32, original weights | 3.77 | | | |
| plain experts, one user / 16 users | 3.05 / 3.00 | 0.81 / 0.79 | -2.1 +-1.7 % / -2.3 +-1.8 % | 0.046 / 0.053 |
| fitted experts, one user / 16 users | 4.67 / 4.20 | 1.24 / 1.11 | +2.7 +-2.0 % / +1.3 +-1.6 % | 0.050 / 0.043 |

Both sets hold the rule, so it is no defect and the fitted experts stay the default. Limits of this: nine replies carry 98 % of fp32's count, so differences below about 4 points per reply cannot be seen; only prompts without such a token in
the history were compared; "not worse" is shown, "better" is not. The sampler fits: 5.4 +-1.7 expected over the 66 replies read on the devices, 4 seen. A client that parses such replies should cut at the first special token.

**Words in another script inside English replies: the model's own, and drawn as often as they should be (2026-12-28).** 33 of the 198 GPQA replies and 57 of the 500 MMLU-Pro replies hold single Chinese, Russian or other words in their thinking ("complex颜色?" for colour; a few fit nothing), one reply of each eval
also in its answer. `evals/scan.py` lists only replies with three such characters or more (15 and 18). About 6 times as many as fp32's probabilities on own_* suggest, so three things were tested, each with a rule committed before its first number:

| Question | Result | Limit |
|---|---|---|
| Do our number formats make such tokens likelier? fp32 against the boards (plain experts) on own_*, against fp32 with all shipped formats on own_131k_b, 14,259 positions (`ref/foreign_script.py`) | expected count 0.198 against 0.183: 1.08 times (shipped formats alone 0.90) | 1.5 times: met |
| Does the sampler's arithmetic draw rare tokens too often? 3.4 million draws on the host (`ref/foreign_draws.py`) | foreign 51, expected 45.7; tokens with p below 1e-8 16, expected 17.0 | 3 standard errors: met |
| Did the boards draw as their own probabilities say? All 198 GPQA replies, 2,008,683 tokens, once more through the 16-user program (`tests/test_foreign.py`, 1228_003444_foreign) | begun 92 times, expected 83.7 +-16.7; never where all foreign tokens together had less than 1e-6; tokens with p below 1e-5 22, expected 21.6 | met |

Up to the first such word of a reply there are 32, expected 31.0 (1.6e-5 per token; fp32 on own_* 1.3e-5); the others follow it, because the model copies what it wrote. Not measured: fp32 on the GPQA replies themselves. The card's top_p of 1.0 leaves the tail open; a client that minds can send a lower one (it is then sampled on the host).

Task lists fixed before the first run: `evals/tasklists.json` (seed 20261225). **Against the card:** it gives no score of this instruct model for any of the four evals, so there is nothing to match but the sampling (temperature 0.9, top_p 1.0, reasoning effort high: used in all). Its MMLU-Pro figure, 71.1, is the base model's with 5 examples and a macro average, and not comparable.
What differs from the benchmarks' usual setup: samples of 10 tasks (SWE-bench Pro, Terminal-Bench) and 500 questions (MMLU-Pro), one attempt each; time limits 3 times the tasks' own; output capped at 65,536 tokens (GPQA, MMLU-Pro) and 32,768 per call (agents); questions without examples, GPQA's choices shuffled by seed;
harnesses mini-swe-agent 3.1.0 with the official grader and Terminus 2, both in Harbor 0.31.0; network open in the tasks, with an audit that takes off passes that fetched something. Details: `evals/README.md`.

## API parameter tests

**22 of 22 passed on the build that ships** (a4b9b169314, 2026-12-27 19:47-19:51Z, 243 s, suite commit b823d3c0b83 unchanged), so there is no failure to classify; the same on every build served before. Thinking is turned off with `--chat-template-kwargs` in the test requests only
(`reasoning_effort: no_think`, a switch the model's own template has, so nothing was added to it); the server's default keeps thinking on, and the evals use that default.

**Checks of single stages: 21 of the 24 listed in `CHECKS.md` fail at their first limit, 12 of them in programs that ship.** They compare one stage with fp32 (relative error of the worst user). For most the cause is shown on the host: the number formats of the weights alone give the same figure, or two experts lie closer together than the scores' error and the
other one is taken. An audit on 2026-12-26 found that some of these limits had been raised after a failure; all are back at the first value and stay failed there. None shows in the results over whole texts (section 4), which decide.

## Stability

The soak (`tests/test_soak.py`) runs one and 16 users in turns with new prompts in between and long prompts read again beside running steps; every token is compared with the first pass, and that with freshly read prompts. No build is served before it has passed.

**The build that ships, a4b9b169314: PASS, 30 minutes** (1227_185835_soak, 2026-12-27 19:00-19:34Z, seed 6, same test): 74,357 steps of 16 users, 6,145 of one, 798 stretches, 1,669 prompts, 80 of them whole ones with 1,118 steps between their calls, 0 wrong tokens, longest wait 25 ms;
at least 35 different tokens in 256 in all 16 slots of the 16-user program and at least 32 in the 7 slots counted for one user. It differs from the next one only in the host's prefix cache, which this test does not use (its own test: section 3).

**b65827b9127, the same kernels and programs: PASS, 30 minutes** (1227_171537_soak, 2026-12-27 17:35-18:09Z, tests/test_soak.py of f9296ff232a, seed 5, drafter off): 75,039 steps of 16 users, 7,237 of one, 772 stretches, 1,639 prompts, 97 of them whole ones with
1,351 steps between their calls, 0 wrong tokens, longest wait 24 ms, no wait gave up, logits behind the 9 whole prompts looked at finite. New in this form: every slot samples at temperature 1 with its own seed, each slot's first 32 tokens in either program are taken behind freshly read
prompts and every later stretch has to begin with them, and the references have to hold at least 20 different tokens in 256 (16 users: 20 to 93 in all 16 slots; one user: 41 to 102 in the 10 slots that ran 256 steps in one stretch, the other 6 were compared over shorter ones).
Why the form changed: a short soak (1227_145733, 3 minutes) failed on that count alone, slot 2 of the one-user program with 14 different tokens under greedy decoding. Same prompt, same build, freshly read: the same 14 (1227_170309), so the text repeats itself; on the final
build's prefill the reply is another one (30 different tokens; against fp32 KL 0.0070, top-1 98.8 %). The limit of 20 was not changed.

**A stop, most probably of the host, not proven** (1227_165714_real16, final build, 17:04Z, a test and not the server): the 16-user measurement stood still in its second round and the watchdog ended it after 300 s. There was no dump. In those ten minutes two CPU passes of the fp32
reference ran beside it and the host swapped 12,000 pages a second in and out; in tests a wait for the host's lookup rows gives up after 0.22 s, and after that the program can stand for good (DECODE16.md). The server's waits have no such limit. The same measurement on a quiet host, with a dump prepared, ran
through all 16 rounds with 0 late rows and no wait given up. Rule from this: nothing heavy runs beside the boards.

Soaks and prefill path tests of earlier builds, with the faults they found: HISTORY.md. Before the fix in 1ad471a7b39 a soak had stopped after 11 minutes because the host took an answer that arrived late for one that was gone; the server would have ended for all users.

## Changes outside the model folder

None in tt-metal (`git diff bringup-base` shows only this folder) and none in vllm-tt-plugin.

## Choices and why

- **bfp4 experts, bfp8 elsewhere:** fits the four chips and is inside the accuracy bounds; the experts are most of the bytes of a step. The 4-bit values are fitted to the model's own text (`gptq2`): same size and speed, closer to fp32.
- **Prompts in chunks of 128, 512 and 2048**, chosen by measured time (641 tokens are 512 + 128).
- **One user and 16 users have programs of their own;** 2 to 16 running requests use the 16-user program.
- **KV pool of 1,572,864 tokens** shared by 16 slots (needed: 1,048,576).
- **No unfused version;** the separate programs that exist (change of program, snapshots, prefill's chain of programs) are listed with reasons in the next section.

## What is not one program

Decode is one program for all 42 layers, one for each number of users. Prefill is a trace of 990 programs a chunk at 128 tokens, 836 at 512 and 1,114 at 2048 in the final build. The table was counted before the last change, which made one program of
the three behind the attention (shuffle out, boundary, shuffle in) at 512 and 2048: 990 / 990 / 1,268 programs, 22 in a layer with sliding attention, 27 in one with sparse attention (45 at 2048). Every one is a `ttnn.generic_op` with our own kernels; there is no other ttnn op, only copies, reads, traces and events.
Cost of the cuts in ms per chunk at 128 / 512 / 2048, counted up from six layers (6ccbcdf5d03, one profile each). **Gap:** no core of the chip runs. **Idle:** mean wait
of a stage's cores behind their own last kernel until its slowest core ends; an upper limit of what overlap could give, not an expected gain.

| Programs | What they hold | Why cut there | Gap | Idle |
|---|---|---|---|---|
| attention matmul; o_proj, to bf16 | projections in front of and behind the attention | possible; does not pay: under 1 ms in all | 0.23 / 0.23 / 0.28 | 0.7 / 0.6 / 0.7 |
| swa | whole sliding attention with softmax and ring state | one program already | 0.07 / 0.07 / 0.07 | 0 |
| keys and state | sparse attention: norms, pooled keys, what decode reads | layer 41 ends here; does not pay | 0.03 / 0.03 / 0.03 | 0.4 / 0.4 / 0.3 |
| scores, lists, choice, sparse attention, parts, sum of parts (per 512 tokens) | selection and attention | lists and parts are exchanges between the chips; the choice needs all chips' lists. Starting on what has arrived: possible, not built | 0.14 / 0.14 / 0.25 | 0.9 / 1.9 / 11.1 |
| shuffle out, boundary, shuffle in (twice a layer) | sums to the tokens' owner chips, residual, norm, inputs back out | exchange over the ring; constants and tables of the next stage already load beside it. Norm beside both shuffles: in the final build behind the attention, at 512 and 2048 | 0.28 / 0.70 / 1.15 | 2.2 / 4.2 / 12.3 |
| matmul 1, glue 1, shuffle 1, glue 2 | router, shared expert, choice of 16 experts | an expert's tasks need the choices of all tokens | 0.19 / 0.47 / 0.28 | 0.8 / 2.4 / 5.5 |
| experts | the routed experts | at 2048 not possible beside a neighbour: its buffers fill L1 (the residual waits in DRAM) | 0.02 / 0.02 / 0.02 | 2.6 / 3.0 / 2.4 |
| sums to bf16, tilize, shuffle 2, add parts; matmul 2, 3, glue 5 | sum of a token's experts, way back up | shuffle 2 crosses the chips; the matmuls: possible, does not pay | 0.17 / 0.17 / 0.15 | 1.3 / 2.0 / 6.2 |
| start; layer 0's MLP (5 programs); engram (5, at 2048 5 passes of 5) | once, once, four times per chunk | engram at 2048 in passes for lack of L1; the rest does not pay | 0.03 / 0.08 / 0.30 | 0.3 / 0.4 / 2.1 |
| **Sum** | | | **1.2 / 1.9 / 2.5** | **9.1 / 14.8 / 40.6** |
| change of program (arena load) | loads the tables of decode or prefill into L1 | decode and prefill share the same L1 | 0.12 ms into prefill, 0.41 to one user, 0.51 to 16 | |
| ring snapshot copy | sliding windows, DRAM to DRAM | only every 16,384 tokens and at a prompt's end; not in any step | not measured | |

Fusing without overlap would save the gaps, 1 to 2 %. The idle time (14, 15, 18 %) is mostly not a gain either: 28 of its 40 ms at 2048 are waits for the links, and a stage that starts on
what has arrived ends when its last input comes, as now (at most 0.5 ms for each of the largest pairs, from every core's times). What can pay is hiding a stage behind an
exchange. Bounds at 2048: boundary beside both shuffles 7.3 ms, built since as one program behind the attention (512 and 2048 tokens): 77.9 +-5.0 ms of a 32,768 prompt, about 4.9 a chunk; the parts beside the next pass 6, tried as item 2 and left out (PREFILL.md).

## Known limits

- **A question for something that is not in a text of a million tokens gets no answer within 3,000 tokens; that check FAILED in both rounds** (`serve/checks/needles.py`, temperature 0). The model goes through the files one by one while thinking; it invents nothing. At 131,072 tokens it says that there is no such note, and what is there is found at both lengths (8 of 8).
- Stopping the server while it reads a very long prompt takes about four minutes: vLLM waits for the running call, the stop script ends it after two and resets the boards. Seen once, with a prompt of a million tokens.
- On long text that the model reads rather than writes, above all chat headers and user text behind a long session, its predictions change with rounding of any kind (chunk size, cached or fresh prompt, batch): KL around 1 between two correct ways, also in fp32 with noise of 7e-4. Tokens the model writes agree to 0.0003-0.006. See Accuracy.
- Prefill's sums over the experts do not depend on the order in which contributions arrive as long as partial sums stay below 8. Bound measured: 6.01, in layer 8 with one text (p_fbig1; largest sum 5.97). Other layers and texts were not measured with the bound;
  above 8 two reads of one prompt could differ in last bits. No repeat in any test or soak so far has differed. A constant that is exact below 16 is prepared (X_BIG 12), not tested, not in.
- Host memory: about 115 GB that no process owns have gone since this run began (available with nothing running: 205 GB on 12-25, about 120 after the first day, 89 at 18:09Z on 12-27, so about 115 gone by now; sar). The likely holder is the board driver, by what is known of it from other hosts, not shown here;
  a reboot is expected to give it back and was not possible during the run. A server with its lookup tables and the evals' containers fits in what is left; watch it on a host that opens the boards hundreds of times between reboots.
- **The fitted 4-bit experts are not in the repository.** They are 84 GB in `work/gptq/gptq2` on this host, the images made from them 86 GB in `work/weights`. Copy one of the two folders to serve elsewhere; without them the server stops at the start and
  names the commands. Fitting them again takes a server for the calibration text and about 8 h of CPUs (README.md, "Weights"), gives other bits, and has to pass section 4 again. `HY41_EXPERTS=plain` needs only the original weights.
- **tests/test_image.py fails on layer 42 (the output layer), found 2026-12-27 01:57Z, in the weights served so far as in the new ones (same bytes).** It allows a mean error of 0.3 steps per tile; one of six sampled streams (the end of the
  vocabulary) has 190 of 2,880 tiles above, the one it stops at has 0.306. The largest single error in all tiles looked at is 0.5 steps, which is correct rounding. The limit stays, the failure stands; layers 0 to 41 pass.
- A greedy reply can depend on whether other requests run at the same time: one user and 16 users are two programs with different rounding. The determinism check
  therefore reports six known differences on the build that ships (seven on earlier ones, eight with the drafter and the new 16-user settings) and FAILS; within one program repeats are bit for bit equal: a request beside 15 others gave the same tokens and probabilities 4 of 4 times in all 14 cases
  (`serve/checks/repeat_busy.py`, 0c4763cf7d0). `pair.py` prints `batch_repeats: false` in 10 of 13 cases and must not be read as that: its second run starts at a cached prefix, in other chunks.
- One running request with `logprobs` has the whole batch sampled on the host: 16 users then get 150-190 tok/s together instead of 580-660.
- Sparse attention ranks scores as score + 96. A score below -96 or not a number would rank as the highest and a wrong group would be chosen; nothing checks for it. Seen so far: -9.7 to 13.6 (prefill).
- Equal scores and long lists in prefill's choice of groups: the kernels' own functions on the host, 1,876 cases with 512 to 262,143 groups, up to one score for all: always 511 groups, the lower number first, nothing
  written outside. The extreme inputs have not run on the boards yet.
- Builds before 9c9cdc187cb, round 1's among them: the experts' sums of layer 8 could depend in their last bits on which users share the step (7 of 983,040 values by calculation). Since a62089f824a each layer has its own sum constant; on the
  devices (06:06Z) 226 comparisons of 158 tokens beside other users have no differing value, where the old constant shows 13.
- Drafter: 3 drafts and at most two users in turns; 4 drafts have run only in `tests/test_dfly.py` (30 streams with 2 to 4 drafts, all tokens those of single rows), not in the soak or a server, and are refused at the start. The pass's batch tags wrap after about 230 h of
  uninterrupted rounds without a change of programs; the comparisons are written for it, no test has run that long.
- Blackhole's path-reservation fault for overlapping multicasts: avoided in prefill; in decode two lanes still overlap, argued harmless (tt/kernels/multicasts.md).

## Not done, with bounds

Nothing here is waiting for a decision: each item is off or absent in the build that ships. Hours are the estimates of an agent; bounds are per step or per prompt.

| Item | What it could give | Hours | Why not |
|---|---|---|---|
| One user: attention's query matmul split over the chips | about 0.07 ms of 6.0 (paper) | 4-5 | small, and a new exchange |
| One user: ids of the experts sooner | 0.061 ms (measured by delaying them) | not estimated | small |
| One user: 5 more bursts of the reader ring | 0.05-0.1 ms (a guess) | 1.5 | small |
| One user: 4 steps per launch | 0.057 ms (measured) | not estimated | up to 3 steps too many at a stop |
| One user: engram projections earlier (`eng`, built, bits equal) | 0.010-0.020 ms (measured) | done | below its limit of 0.05 |
| 16 users: rows of the keys written late, page read whole (`HY41_STEP16`, built) | page 0.088 ms (measured) | done | below its limit of 0.1 |
| 16 users: experts guessed and read early (`HY41_GUESS=8`, built, bits equal) | 0.20 of 23.6 ms at 32K (measured; forecast 0.60); 16 guesses not timed, about 0.2 expected | done | below its limit of 0.3 (DECODE16.md) |
| Drafter (`HY41_SPEC=3`, built, soaked) | about 207 instead of 160 tok/s for one user (boards, one text) | done | off, final: see Speculative decoding in section 1 and SPECULATIVE.md |
| Prefill: two chunks as a pair (item 5, built, correct) | 141 ms of 4.7 s at 32K, 554 ms of 23 s at 131K | done | a cold prompt's last bits would depend on its neighbours |
| Prefill: sparse attention's hand-over (item 2, built) | about 0.04 s at 32K | done | three of its limits missed |
| Prefill: scoring as scores arrive (A, built) | 0.85 % of round 1's requests | done | limit 1 % |
| Prefill: half layers' inputs in bfp8 (item 7, built, not run) | 60 ms at 32K (expected) | 0.5 of checks | trades accuracy; runs only beside item 5 |
| 8-bit experts in some layers | about 0.0012 KL, 4 to 8 of 154 changed first choices | 8-16 | small gain for more bytes per step |

## Open questions

- **Accuracy at 131,072 is on the edge of the bound** (section 4): one text misses 95.0 % top-1 by one position with one user and holds it by one with 16. The distance from fp32 comes mostly from the 4-bit experts.
- **end026 and end030** differ by 0.0057 and 0.0054 KL between ways of reading (limit 0.005): missed. end026's distance from fp32 is that of the weight formats; for end030 about half (0.0137 of 0.0237) is not explained.
- **Reference at 131,072 (own_131k): one of its controls failed at its first limit and stays recorded as failed** (KL 0.0131 at one of 2,048 positions, limit 0.01; two experts 4.5e-8 apart, below what fp32 resolves). A second control agrees everywhere. The reference is used.
- `tests/test_image.py` fails on layer 42 and `tests/test_p_dsa2.py` on index scores more than 0.1 off; both limits are narrower than the number formats, neither was changed.
- Defects found and fixed on the way, the drafter's among them, with their evidence: HISTORY.md.

## Versions

| | |
|---|---|
| tt-metal | 57d4ca8d911 + 36 patches of the stack = b5ad16ba147 (tag bringup-base); commits of this bring-up behind it |
| vllm-tt-plugin | 5731313, unchanged |
| vLLM / transformers / torch | 0.32.0 / 5.16.1 / 2.11.0+cpu |
| Host | Ryzen 7 9700X, 249 GB RAM, 4 Blackhole chips on two p300c, firmware 19.8.1.0, driver 2.10.0 |
| Model | tencent/Hy4.1-flash, snapshot e08355106a4203e212bc512c809912a28d2509ff |
| Agent | Claude Code 2.1.358, model claude-opus-5-6 |

## Hours and cost

API-equivalent cost: $1544 over 50.2 h (11033 model calls; tokens: output 14.0M, cache read 2414.2M, input + cache write 153.1M)

From `bringup/run_cost.py`, 2026-12-28 01:30Z; 60 h were budgeted. Boards in use: 46.8 h. Estimated and actual hours of every attempt: HOURS.md.

| Model | $ |
|---|---|
| opus | 1536 |
| sonnet | 7 |
| haiku | 0 |

| Agent | $ |
|---|---|
| subagent: DFly speculative decoding: bound and design | 273.0 |
| subagent: 16-user fused decode program | 267.6 |
| subagent: Prefill: design and build fused | 236.7 |
| main | 228.2 |
| subagent: Routed experts block kernels | 180.0 |
| subagent: SWA attention block kernels | 165.9 |
| subagent: fp32 CPU reference and goldens | 133.7 |
| subagent: 16-user sparse selection block | 30.0 |
| subagent: vLLM serving stack on a stand-in | 10.9 |
| subagent: Engram host service and platform probes | 10.4 |
| subagent: Eval harness setup | 7.1 |
| subagent: Read NoC multicast rule in docs | 0.0 |
| subagent: Check the NoC atomics erratum text | 0.0 |

| Work item (status line, in order) | $ | wall h | active h |
|---|---|---|---|
| (before the first status line) | 56.4 | 1.1 | 1.1 |
| one-user decode step, all item kinds in one resident program (MoE, dense, engram, embeddin | 44.4 | 0.6 | 0.6 |
| whole sliding-window layers chained (attention item 82 us, MoE 68 us, embedding, head, sam | 73.8 | 1.5 | 1.5 |
| first server on the device backend (prompts read by decode steps until prefill is in) | 23.5 | 0.3 | 0.2 |
| API parameter tests and determinism on the first server build | 34.3 | 0.9 | 0.9 |
| 16-user program, prefill at 512 and 2048 tokens, repeat of the 32K run | 43.8 | 1.0 | 0.8 |
| server with 16 users and prefill at 128 tokens (determinism with 16 requests, 100 prompts  | 33.4 | 0.7 | 0.6 |
| probabilities of the 16-user program against the one-user program on the server; proof of  | 19.1 | 0.4 | 0.4 |
| soak of the fixed prefill (128 and 512 tokens) | 9.9 | 0.1 | 0.1 |
| prefill at 128 and 512 tokens, two faults fixed, proof on one build | 40.6 | 0.6 | 0.6 |
| qualification of build ee330d86fab (prefill 128 + 512), then its server session | 20.4 | 0.6 | 0.6 |
| server session with prefill at 128 + 512 (build ee330d86fab) | 26.7 | 0.5 | 0.5 |
| defect: prompts past 2048 tokens do not repeat bit for bit with prefill | 58.1 | 1.0 | 0.8 |
| qualification of build 8c3ef958bc6 (decode fixed past 2048; prefill 128, 512, 2048) | 67.2 | 1.3 | 1.0 |
| next build (multicast rule kept in all kernels, faster prefill, 16 users version 2): merge | 36.6 | 1.1 | 0.7 |
| server session on 6ccbcdf5d03 (speed, 22 API tests, SWE short, GPQA-10, calibration text) | 16.3 | 0.3 | 0.2 |
| the server on 6ccbcdf5d03 stopped in a 16-user step after 18 min: cause (soak test with na | 76.3 | 1.7 | 1.6 |
| server session on 9ce1b20a885, the build with the fix (speed, 22 API tests, SWE short, GPQ | 20.8 | 0.8 | 0.5 |
| board checks of the sparse attention's sums by head and of the drafter's programs | 38.0 | 1.4 | 1.2 |
| soak of the build with the drafter (6fa4716d2b4), then the 16-user options, then one quali | 50.1 | 1.5 | 1.2 |
| large single-step differences between the one-user program, the 16-user program and the ve | 11.5 | 0.6 | 0.4 |
| accuracy at 32K behind prefilled prompts, with 16 users and through the verify pass; where | 14.4 | 0.8 | 0.7 |
| which 16-user settings stay (pairs of old and new on the same texts), then repeat past pos | 13.8 | 1.0 | 0.4 |
| soak of 0c4763cf7d0 with the drafter on (30 min) | 8.9 | 0.6 | 0.2 |
| server session 5 on 0c4763cf7d0: drafter on (checks, 22 API tests, speed, SWE short, GPQA- | 26.0 | 0.8 | 0.7 |
| two users in turns with the drafter (bits, speed), accuracy past 131072, end of the 1M tab | 11.0 | 0.5 | 0.4 |
| up to which position rounds of the drafter equal single rows (testspecfar) | 14.8 | 0.4 | 0.4 |
| checks of the prefill branch (bit equality, KL of bf8 outputs, times) | 41.3 | 0.9 | 0.7 |
| which prefill goes into the first eval round's build (garbage-first test, time of bf8 outp | 15.0 | 0.2 | 0.2 |
| build of the first eval round (prefill branch merged; its paths, the drafter's remaining p | 10.6 | 0.3 | 0.2 |
| wrong number of chosen groups in the drafter's pass when more than 128 scores are equal; t | 21.4 | 0.4 | 0.4 |
| accuracy at 131072 with one and 16 users, prefill paths and soak of the first eval round's | 39.2 | 1.2 | 0.9 |
| soak of the first eval round's build with the fixed token reader (1ad471a7b39, drafter off | 25.5 | 0.9 | 0.6 |
| first eval round (session 6, build 1ad471a7b39, drafter off): speed, API tests, then the g | 53.1 | 3.6 | 0.9 |
| fitted 4-bit experts on the devices, then checks and soaks of 9c9cdc187cb with the drafter | 47.0 | 1.5 | 1.3 |
| soaks of 9c9cdc187cb with the drafter and the fitted experts | 10.8 | 1.0 | 0.2 |
| prefill, wave 1 (scoring of the sparse attention, one program per edge) and the stage that | 145.9 | 3.3 | 3.0 |
| one-user and 16-user decode (latents written behind the send, ring 56+8, faster choice of  | 38.8 | 0.9 | 0.6 |
| accuracy on text that repeats a long document: the logits change with prefill's chunk size | 54.4 | 1.5 | 1.1 |
| second text at 131,072 (missed by one position): split by number format, so that a format  | 59.9 | 1.5 | 1.1 |
| prefill wave 2 (items 8, 5 and 2) and the degenerate baseline of 1227134238 | 58.4 | 2.2 | 1.2 |
| final build b65827b9127 (prefill wave 1 and item 8, one user ring + dsa + page, fitted exp | 16.9 | 1.2 | 0.4 |
| one user's decode times on real pages and prefill of a million tokens on the final build b | 2.7 | 0.1 | 0.0 |
| prefill of a million tokens on the final build b65827b9127, then round 2 on the server: ch | 0.2 | 0.1 | 0.0 |
| round 2 on the server with the final build b65827b9127: checks, speed, API tests, then all | 2.5 | 0.6 | 0.4 |
| 30-minute soak of the build that ships, a4b9b169314 (b65827b9127 with a fixed prefix cache | 0.9 | 0.6 | 0.1 |
| round 3 on the server with the build that ships, a4b9b169314 (soak passed): checks, speed, | 2.2 | 1.5 | 0.6 |
| Terminal-Bench 2.1, 10 tasks (gate), on the build that ships, a4b9b169314; three of four g | 0.9 | 1.6 | 0.0 |
| GPQA Diamond, 198 questions (report only), on the build that ships, a4b9b169314; all four  | 1.4 | 0.9 | 0.1 |
| MMLU-Pro, 500 questions (report only), on the build that ships, a4b9b169314; all four gate | 0.8 | 0.8 | 0.0 |
| 128 in / 128 out once more on a fresh server, then the final report; all four gates met on | 1.0 | 0.0 | 0.0 |
| words in foreign scripts in the evals' English replies: does the sampler draw them more of | 1.6 | 1.0 | 0.3 |
| finished, all four gates met on the build that ships, a4b9b169314 | 0.3 | 0.0 | 0.0 |
