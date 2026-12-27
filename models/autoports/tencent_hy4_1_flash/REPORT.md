Status: current: round 3 on the server with the build that ships, a4b9b169314 (soak passed): checks, speed, API tests, all evals | started at: 2026-12-27T19:34:41Z | next: what the evals find, then the final report | decode DRAM utilization (b1, 32K): 0.80 (5.98 ms per step on real pages, floor 4.80; target 0.5)

# Hy4.1-flash on QB2: report (in progress)

Started 2026-12-25T23:14:25Z, budget 60 h. Run spec: `run_spec.json` beside this file. How each result came about, with the defects found on the way, is in
`HISTORY.md`; design and per-stage numbers in `DESIGN.md`, `DECODE16.md`, `PREFILL.md`, `SPECULATIVE.md`; hours per attempt in `HOURS.md`.

## Gates

**None of these is final: the final build is not chosen yet.** "Measured" is the last result on a build that was served; the gated runs are repeated on the build that ships.

| Gate | Needed | Measured so far | Met | Commit |
|---|---|---|---|---|
| API parameter tests | 22 of 22, no waivers | 22 of 22 (thinking off in the test requests only) | yes, on this build | 1ad471a7b39, drafter off; 0c4763cf7d0, drafter on |
| Served 128/128, 1 user | FUNCTIONAL (>= 9.9 tok/s) | 160.8 tok/s, first token 84 ms (100 requests, random prompts, drafter off as shipped): tier COMPLETE (>= 49.5 tok/s and <= 278 ms) | yes, on this build | 1ad471a7b39 |
| SWE-bench Pro V1, 10 tasks | >= 3 solved | first round: 4 audited, 8 raw | yes, on this build | 1ad471a7b39, drafter off |
| Terminal-Bench 2.1, 10 tasks | >= 3 solved | first round: 8 audited, 9 raw, of 10 | yes, on this build | 1ad471a7b39, drafter off |

| Target, not a gate | Wanted | Measured | Commit |
|---|---|---|---|
| Decode DRAM utilization, 1 user, 32768 | 0.5 | 0.80 | b65827b9127 (5.98 ms on real pages, floor 4.80) |
| Users at once | 16 | 16 | 9ce1b20a885 |
| Context per request | 131072 at least, 1048576 where accuracy holds | served at 1,048,576: 1,040,384 tokens read in 272 s, 4 of 4 facts found; accuracy at 131,072 on the edge of the bound, see 4 | 1ad471a7b39 |
| Shared KV pool | 1,048,576 tokens | 1,572,864 | 9ce1b20a885 |
| Mixed load, 16 users decoding while 32768-token prompts arrive | nobody below 5 tok/s | slowest 6.0 tok/s, 0 of 97 windows of 2 s below 5 | 0c4763cf7d0 |

## 1. Decode

DRAM utilization = (bytes a chip must read per step / 512 GB/s) / measured step. All tables are measured on real pages of the pool.

**One user, real pages, final build b65827b9127** (`tests/test_one_ab.py ... real`, 1227_172339_spec, 2026-12-27 18:09-18:17Z, PASS; free sampled steps, three turns that differ by at most 0.002 ms, every block of the longest context its own; 1M is 1,046,528):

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

**16 users on 16 different real texts, read by prefill at their true positions, final build b65827b9127** (tests/test_real16.py of 61f94aba6e0, 1227_172337_real16, 2026-12-27 17:24-17:35Z, one run, 256 steps for each figure,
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

Speculative decoding with the checkpoint's own drafter (`HY41_SPEC=3`, off in this run, see section 4): 207 tok/s at 700 tokens and 206 at 2,300
for one user at temperature 0.9, against about 160 without (measured on the boards, one text, 4 seeds; not yet through the server).

## 2. Prefill

FPU utilization = FPU floor / measured. With routed experts a chunk also has to read its experts, so the floor of all limits (stage by stage the largest of FPU, DRAM and the links between the chips) is given too.

**Final build b65827b9127** (tests/test_p_table.py, 1227_165824_p_table_try and p_table1m, 2026-12-27; one user, real text, chunks of 128, 512 and 2048 as the server cuts them, with its page writes and snapshots, without HTTP, vLLM and tokenizer; 20, 5, 2, 1 and 1 rounds):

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

Through the server; the last two builds on a host whose CPUs were busy with the fp32 reference (load 28-35); to be repeated on the final build:

| Prompt | 128 | 512 | 2048 | 4096 | 8192 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|---|---|---|---|
| First token, s, 9ce1b20a885 | 0.082 | 0.121 | 0.302 | 0.615 | 1.275 | 5.701 | to measure | to measure |
| First token, s, 0c4763cf7d0, random tokens | 0.084 | 0.131 | 0.289 | 0.580 | 1.198 | 5.325 | - | - |
| First token, s, 0c4763cf7d0, real text | 0.102 | - | - | 0.572 | - | 5.140 | 23.893 | to measure |
| FPU floor of the prefill, s | 0.003 | 0.012 | 0.049 | 0.098 | 0.203 | 0.832 | 3.40 | 31.7 |

## 3. Served speed

Server settings as shipped (thinking on, temperature 0.9). 9ce1b20a885: 2026-12-26 13:01-13:49Z, no drafter. 0c4763cf7d0: the same day from 19:48Z, drafter with 3 drafts, host CPUs busy:

| Point | 9ce1b20a885 | 0c4763cf7d0 with the drafter |
|---|---|---|
| 128 in / 128 out, 1 user, 5 requests | 161.6 tok/s, first token 81.4 ms: COMPLETE | 261.2 tok/s, 84.5 ms: COMPLETE |
| the same, 100 requests in a row | 161.5 tok/s, 80.4 ms | 254.8 tok/s, 83.1 ms |
| 1 and 16 users by prompt length (`serve/checks/sweep.py`) | not run | table below |
| 16 users while 32768-token prompts arrive (`serve/checks/mixed_load.py`) | not run | active users 23.2 tok/s on average, slowest 6.0 (0 of 97 windows of 2 s below 5), longest gap 0.49 s; the new prompts' first token after 18.6 s on average, 26.3 at most: 11.8 waiting for a slot, 6.8 reading |

One token a step has a floor of 4.79 ms = 209 tok/s; the drafter passes it because one pass of the model gives several tokens (3.19 a round of 12.96 ms over the first 13,652 rounds of the session). The 128/128
prompts are random tokens; what the drafter gains depends on the text, so the sweep on real text is the figure to go by.

By users and prompt length on real text, 256 tokens each at temperature 0.9 (`serve/checks/sweep.py`; 0c4763cf7d0, drafter on, host CPUs busy):

| Users | Prompt | Tokens/s per user | Total | First token cold, s: first / mean / last user | First token, prompt cached, s |
|---|---|---|---|---|---|
| 1 | 128 | 214.78 | 214.8 | 0.102 / 0.102 / 0.102 | 0.093 |
| 1 | 4096 | 232.28 | 232.3 | 0.572 / 0.572 / 0.572 | 0.161 |
| 1 | 32768 | 217.8 | 217.8 | 5.14 / 5.14 / 5.14 | 0.203 |
| 1 | 131072 | 230.88 | 230.9 | 23.893 / 23.893 / 23.893 | 0.433 |
| 16 | 128 | 44.1 | 705.6 | 0.094 / 0.708 / 1.333 | 1.126 |
| 16 | 4096 | 42.8 | 684.8 | 0.596 / 4.925 / 9.271 | 1.673 |
| 16 | 32768 | 43.6 | 697.7 | 5.372 / 44.039 / 82.592 | 1.93 |
| 8 | 131072 | no result: with 256 tokens the users did not all decode at one time; again with longer replies | | | |

First token at 128/128: about 60 of the 81 ms are the chunk on the boards, 7.6 the last prompt token through decode, about 11 the host.

The same build without the drafter, 21:06-21:10Z, same host load (first token cold / cached in s; drafter's figures from the table above):

| Users | Prompt | Tokens/s per user without | with the drafter | First token without | with |
|---|---|---|---|---|---|
| 1 | 128 random / 128 out | 156.5 | 254.8 | 0.089 | 0.083 |
| 1 | 128 | 155.3 | 214.8 | 0.084 / 0.083 | 0.102 / 0.093 |
| 1 | 4096 | 158.6 | 232.3 | 0.568 / 0.138 | 0.572 / 0.161 |
| 1 | 32768 | 160.0 | 217.8 | 5.07 / 0.188 | 5.14 / 0.203 |
| 1 | 131072 | 159.9 | 230.9 | 23.55 / 0.322 | 23.89 / 0.433 |
| 2 | 4096 | 87.3 | 110.3 in turns (without the server; `HY41_SPEC_USERS=2`, not served yet) | 0.86 / 0.220 | - |
| 3 / 4 / 6 | 4096 | 79.9 / 73.6 / 59.2 | not used | 1.17 / 1.45 / 2.47 | - |

**First eval round's build, 1ad471a7b39, drafter off** (session 6, 2026-12-27 01:37-02:05Z, host load 15 to 21): 128/128 with 1 user, 100 requests: **160.8 tok/s, first token 83.9 ms: COMPLETE**. First token by prompt length, random
tokens, 2 each: 128 0.082, 512 0.116, 2048 0.272, 4096 0.564, 8192 1.158, 32768 5.158 s. The same request four times beside other users: 0 of 14 cases differ. Sweep on real text, 2,048 tokens each:

| Users | Prompt | Tokens/s per user | Total | First token cold, s: first / mean / last user | First token, prompt cached, s |
|---|---|---|---|---|---|
| 1 | 4096 | 159.4 | 159.4 | 0.586 / 0.586 / 0.586 | 0.139 |
| 2 | 4096 | 87.6 | 175.2 | 0.576 / 0.854 / 1.131 | 0.238 |
| 3 | 4096 | 80.0 | 240.1 | 0.556 / 1.118 / 1.680 | 0.308 |
| 2 | 32768 | 87.9 | 175.7 | 4.986 / 7.457 / 9.928 | 0.301 |
| 8 | 131072 | no result: all eight decoded at one time for only 703 tokens, the tool wants more; again with longer replies | | | |

Facts in very long prompts (`serve/checks/needles.py`, same session): four notes of our own invention at 5, 35, 65 and 95 % of the text, and a question for one that is not there. 131,072 tokens: 4 of 4, and "no such note".
1,040,384 tokens: read in 272 s (01:58:19 to 02:02:51Z), 4 of 4 found, follow-up questions start from the cache in 1.4 s. **The check FAILED on the fifth question at 1,040,384:** no answer within its 3,000 tokens; the model went
through the files one by one while thinking. It invented nothing. The cap stays as it was set, the failure stands.

**Found in round 2 (2026-12-27 18:52Z, b65827b9127) and fixed in a4b9b169314: eight users with 118,784 tokens each read everything again on their next request** (first token after 99 s on average instead of 0.2 s; nothing from the cache). The key-value rows were still there, but a request can only continue where a snapshot
of the sliding windows exists; there are 48 (39 MB a chip each), and a long prompt left seven inside itself, so eight users drove out each other's ends. Now snapshots inside a prompt, those a request has already continued from and the unused end of a finished turn go first above 12 of them.
`tests/test_prefix_index.py` (host): 8, 12 and 16 users with 32,768 to 122,880 tokens over four turns, 0 of 29 cases wrong; 18 wrong with the old order. Only host code differs from b65827b9127, so the decode, prefill and accuracy figures measured on that build hold. Round 1's evals lost little by it (24,000 of 36 million cached tokens in SWE-bench Pro, 88,000 of 12 million in Terminal-Bench).

## 4. Accuracy

Bounds, set before the comparison they decide: over the four own_* texts (12,050 tokens, 11,188 written by the served model) KL mean at most 0.020, top-1 at least 95.0, and from
position 2048 on top-1 not more than 1 point below that before it. They hold for every program and every change of precision.

| Program | KL mean | Top-1, % | From 2048 on | Log |
|---|---|---|---|---|
| host simulation, weight formats only | 0.0169 | 95.6 | KL 0.0155 | ref/ |
| one user | 0.0167 | 95.64 | 0.0153 / 95.43 | 1226_105042_model |
| 16 users | 0.0169 | 95.69 | 95.43 | 1226_120927_step16 |
| 16 users, new settings (HY41_ROT=4, HY41_SUM=1 outside the router: the default) | 0.0170 | 95.51 | 95.34 | 1226_173654_step16 |
| verify pass of the drafter | 0.0169 | 95.69 | 0.0158 / 95.57 | 1226_132957_spec |
| 16 users, behind 32,768 (long32k, hand-written turns, 383 positions) | 0.0183 | 95.56 | | 1226_120919_step16 |

The error is that of the bfp4 experts: with only the experts in bfp4 the host simulation gives nearly all of it, with everything in bfp8 it is 0.0019 (two of the texts). Prefilled against forced
prompts: at most 0.0023 above forced decode, against fp32.
**At 32K on the model's own text** (own_swe32k: one agent run of swe-short-2, 36,864 tokens, 17,509 of the model's own; one user, all tokens through decode, build fd5149841c9,
log 1226_164659_own32k_decode). Inside the bounds everywhere, and closer to fp32 than on the four replies:

| Positions | Scored | KL mean | KL p95 | Largest | Top-1, % |
|---|---|---|---|---|---|
| 2,048-8,191 | 274 | 0.0050 | | 0.29 | 98.2 |
| 8,192-16,383 | 1,415 | 0.0064 | 0.031 | 0.29 | 97.0 |
| 16,384-32,767 | 13,447 | 0.0087 | 0.040 | 0.89 | 97.2 |
| 32,768-36,863 | 2,373 | 0.0066 | 0.035 | 0.93 | 98.4 |
| all | 17,509 | 0.0082 | 0.039 | 0.93 | 97.4 |

It is one text. Free run at 36,864: 6.36 ms per step.

The same text behind a prefilled prompt, one user, paired by position with the run above (fd5149841c9, 1226_171406_own32k_prefill; three repeats of each prompt bit for bit equal):

| Prefilled tokens | Scored behind them | KL prefilled / decode | Difference (95 % interval) | Top-1, % |
|---|---|---|---|---|
| 16,384 | 1,122 | 0.0042 / 0.0046 | -0.0005 (+-0.0005) | 98.5 / 98.5 |
| 20,480 | 1,351 | 0.0093 / 0.0094 | -0.0001 (+-0.0005) | 97.7 / 97.3 |
| 24,576 | 1,201 | 0.0109 / 0.0103 | +0.0007 (+-0.0007) | 97.5 / 97.9 |
| 32,768 | 1,121 | 0.0030 / 0.0029 | +0.0001 (+-0.0003) | 98.9 / 99.0 |
| all | 4,795 | | +0.00005 (+-0.0003) | +0.0 points |

Through the drafter's verify pass (3e0a69de436, 1226_172035_spec), the same text, paired with the one-user run: from position 0 KL 0.0083, top-1 97.36, difference +0.00011 (+-0.00020) over 17,509
positions; behind 16,384 prefilled tokens 0.0085 / 97.40, +0.00006 (+-0.00021) over 15,820; one position above KL 1 in each run (1.48, 1.18), where the one-user step is far off too (0.81, 0.93).
With 16 users in use, two rows with this text 37 steps apart beside 14 rows of other texts (0c4763cf7d0, 1226_173701_step16): KL 0.0082, p95 0.040, largest 0.98, top-1 97.35 over 17,509 positions;
from 30K on 0.0058 / 98.4 (3,770). Both rows bit for bit equal at every position.
Repeats with 16 different texts in use at 1000-1199, 2060-2259 and 3700-3899, and 12 pairs of rows between 24K and 41K, each after a fresh load of the program: 19,200 and 3,840 rows, all bit for bit equal (25b8830d868, same `tt` as 0c4763cf7d0, 1226_190420_step16).
**At 131,072, one user: the check FAILED, by one position.** own_131k behind 130,304, 513 positions with a next token the model wrote, against the full fp32 pass: top-1 94.93 +-2.07 (487 of 513; the bound of 95.0 needs 488),
KL 0.0129 +-0.0029 (bound 0.020, held). It stays failed. Against fp32 on the device's own stored state the same steps have KL 0.0092 and top-1 96.69, so part of the distance comes from the state that prefill left.

All 640 tokens the model wrote in the same text, prompt of 130,431 read by prefill as served, on the first eval round's build (d5da20123ad, 1227_000603_long16, rc 0; limits set before: KL 0.020, top-1 95.0):

| | KL to fp32 | Top-1 |
|---|---|---|
| one user | 0.0135 +-0.0022 | 95.00 +-1.00 (608 of 640) |
| 16 users, 14 other rows at 0 to 36,000 tokens | 0.0134 +-0.0022 | 95.00 +-1.50 (608 of 640) |
| 16 users - one user, in pairs | -0.00019 +-0.00034 | 0.00 +-0.79 |

Both pass with exactly the 608 that the bound needs, so this is on the edge and no contradiction to the failed check, whose 513 positions are mostly the same ones. The 16-user program is as accurate as the one-user program there.
Another slot with its own read of the prompt, five steps later: 640 of 640 rows of logits bit for bit equal.

What the misses are, by fp32's margin between its first two tokens (logits): two causes, more close calls in this text and a larger distance of the device than at 32K.

| | own_131k behind 130,304 | own_swe32k behind 16K, 24K, 32K |
|---|---|---|
| positions, differing | 513, 26 | 1,465, 23 |
| margin where they differ: median, largest | 0.16, 0.70 | 0.27, 1.62 |
| the device takes fp32's second token | 26 of 26 | 22 of 23 |
| positions with a margin below 0.25; of those differing | 8.0 %; 49 % | 3.7 %; 20 % |
| differing where the margin is 0.5 or more | 2 of 439 | 7 of 1,379 |

These are two different texts; the same kind of text at 28K and 127K is compared in a run queued behind the first eval round.

A decode step on the device's stored state, against fp32 on the same state (text of 1M tokens, 640 positions each):

| Behind | KL | Top-1 |
|---|---|---|
| 32,768 | 0.0083 +-0.0041 | 96.88 +-1.71 |
| 131,072 | 0.0066 +-0.0033 | 97.97 +-1.12 |
| 262,144 | 0.0089 +-0.0033 | 96.09 +-1.72 |
| 524,288 | 0.0054 +-0.0031 | 97.03 +-2.56 |
| 1,047,808 | 0.0073 +-0.0022 | 97.66 +-1.46 |

This does not contain the error of the stored state itself. That is known only where a full fp32 pass exists: KL 0.0012, 0.0030, 0.0016 behind 16K, 24K, 32K and 0.0049 +-0.0020 behind 130K. Beyond 131K it is not measured.

**Single large misses in text the model only reads** (found 01:18Z, explained 01:58Z below). Every program agrees there with the others and not with fp32. All stored positions with fp32 beside them (own_swe32k, own_131k, a text of 1M; 8K to 1M);
"sure": fp32 has p above 0.9; "missed": the devices have that token below 0.5.

| | fp32 sure, and the text goes on that way: missed | fp32 sure of another token: missed | KL above 1 |
|---|---|---|---|
| next token written by the model (5,183 positions) | 0 of 3,504 | 0 of 31 | 1 (1.1) |
| text the model reads: prompt, tool replies (1,222) | 2 of 120 | 64 of 246 | 437 |

In read text fp32's first choice is the text's next token at only 3 to 39 % of the positions (79 to 97 % in text the model wrote), so much of this is a distance between two meaningless predictions; that explains the KL, not the
real misses (8,221 of a source file, KL 10; 130,340 of own_131k, KL 8.8; 25,030 of own_swe32k, KL 2.8). The bounds here are set for tokens the model writes, as the accuracy skill asks, and nothing in those points to a fault, so
the first eval round is not held back. What it cannot show: whether a prompt position read wrongly changes a later reply. Running: the number formats alone, simulated on fp32's arithmetic, over the same tokens; 6,912 positions of
source files at 28K and 127K on the devices.

6,912 positions of source files in own_131k's prompt against the full fp32 pass, on the first round's build (1227_011512_files_r1): large differences, in both directions alike, and no worse at the far end.

| behind | KL mean, median | same first choice | first choice is the text's token: fp32, devices | log p of the text's token, devices - fp32 |
|---|---|---|---|---|
| 28,672 | 1.00, 0.040 | 78.6 % | 43.0 %, 42.2 % | +0.05 +-0.08 |
| 126,976 | 0.79, 0.023 | 81.7 % | 49.0 %, 49.5 % | +0.07 +-0.08 |

The text's own token has p above 0.9 in fp32 and below 0.5 on the devices at 63 positions, the other way round at 62. Names copied from more than 8,192 tokens back are missed no more often (23 of 709 sure ones) than those from
at most 512 back (30 of 675). So the devices read such text as well as fp32 does, but not like fp32: an error of their size decides between two readings. 

**Cause: the number formats of the weights.** The device's weight formats alone, everything else in fp32 arithmetic (ref/quant_sim.py variant A, the 8,256 tokens of that source file, 64 positions scored): KL to fp32 mean 0.374
(one-user program 0.401), and between formats and one-user program 0.068, median 0.0000. At every layer compared both are about equally far from fp32 and in nearly the same direction (cosine 0.94 to 0.99 up to layer 23, 0.86 to
0.91 after it).

| position | KL fp32 to formats | fp32 to one-user program | formats to one-user program |
|---|---|---|---|
| 8,216 | 6.42 | 5.93 | 0.11 |
| 8,221 | 10.28 | 10.49 | 0.07 |
| 8,226 | 1.76 | 5.04 | 1.53 |

So 8,216 and 8,221 are missed by the formats alone; at 8,226 they give a part, and the rest is open. One text, one variant: enough to explain these positions, no proof that the programs have no fault elsewhere. What can reduce it is
a better fit of the 4-bit experts (GPTQ, being computed for the next round) or more bits.

fp32 continued on the devices' own state behind 8,192 (1227 near_r1, first round's build, 512 forced tokens of the source file): at 8,216 fp32 itself misses there, so the stored rows' errors are enough; at 8,221 it does not, so
the errors in the new tokens are, as with the formats alone; 8,226 goes either way between two runs of the devices with different prefill. Both have the text's token as first choice at 54.4 %; log p +0.037 +-0.097 (devices - fp32); a
sure token is lost 5 times by the devices, 4 times by fp32. No sign of a systematic fault.

**Fitted 4-bit experts (`HY41_EXPERTS=gptq2`, GPTQ on 133K to 254K tokens per layer; not on yet), in simulation** (weights in the device's formats, the rest in fp32 arithmetic; tokens the model wrote; +- one standard error):

| Texts | tokens | KL mean, plain rounding -> fitted | Gain | Top-1, % |
|---|---|---|---|---|
| own_*, all four | 11,188 | 0.0169 -> 0.0114 | 0.0055 +-0.0006 | 95.63 -> 96.30 |
| eight held-out replies, chosen by a rule before any KL was seen | 15,474 | 0.0237 -> 0.0173 | 0.0064 +-0.0006 | 94.62 -> 95.55 |
| reason, code, agentic | 4,389 | 0.0106 -> 0.0083 | 0.0024 +-0.0006 | 97.02 -> 97.22 |
| own_swe32k, first 24,576 tokens of an agent run | 8,466 | 0.0083 -> 0.0066 | 0.0017 +-0.0004 | 97.09 -> 97.45 |

All 16 texts gain; on own_swe32k by as much at 16K-24K as at 2K-8K. Same format and size, so no cost in speed is expected. One condition its author had set is **missed**: no token with a new large error (KL from below 0.5 to above 1): 4 new, 11 gone (12 before, 6 after above 1); in read text 13 new, 51 gone.
It is reported as missed; whether the weights ship is decided by the bounds of this section, measured on the devices.
**On the devices** (2026-12-27 05:24Z, 9c9cdc187cb, 16 users, four own texts, 11,188 positions): KL 0.0169 -> 0.0114 (paired -0.0055 +-0.0010), top-1 95.74 -> 96.35 % (+0.62 +-0.40), largest KL 2.11 -> 1.42; every text gains; the
simulation had said 0.0114. From 2048 on KL 0.0155 -> 0.0106, top-1 95.57 -> 95.91 %; there top-1 is 0.74 points below that of the positions before 2048 (0.28 with the present weights; bound 1), because the early ones gain more.
At 131,072 (own_131k, 640 positions, 05:32Z): 16 users KL 0.0134 -> 0.0084, top-1 95.00 -> 96.25 % (+1.25 +-1.6); one user 0.0135 -> 0.0085, 95.00 -> 96.09 %; every logit equal between two rows of the 16.
The one-user control over 513 positions of own_131k, failed with the plain experts (94.93 %, KL 0.0129; that result stands for the builds up to 1ad471a7b39), passes with the fitted ones on 4faf297e457 (06:15Z): 96.88 +-0.82 %, KL 0.0092.
Speed is the same: 16 users 23.13 / 21.71 / 22.58 / 32.47 ms per step at 4K / 32K / 128K / 1M (before 23.12 / 21.69 / 22.62 / 32.56).
**Decided 2026-12-27 05:32Z, confirmed 07:10Z ("Replies that do not end cleanly", section 5): the fitted experts are the default** of the final build (`HY41_EXPERTS=plain` gives the plain ones).
Not done: a second fit of layers 12-41 on more text (254K tokens instead of 133K). Bound from four layers fitted on 37K and 86K tokens and judged on left-out replies: about 0.0001 KL, for 7 to 9 h of the host. The 4-bit format is
the limit now, not the text. No text of any eval was used in the fit. 17 of
20,992 experts saw fewer than 32 tokens in the fit; their output error falls as much as the others' (0.58 of plain rounding's energy, at most 0.64), because their own few tokens hardly count (ref/README.md).

**Does the drafter's pass lose tokens that the one-user program keeps?** Rule committed before the first count (7bac3675704, tests/spec_sure.py): `HY41_SPEC=3` stays off if, on tokens the model wrote, the pass is further from fp32
than the one-user program by more than 0.0005 KL in pairs, or loses sure tokens (fp32 above 0.9, program below 0.5) more often (exact one-sided sign test, p below 0.05; also on read text alone). Stored runs of 2026-12-26, plain
weights: 28,697 positions, 17,828 sure tokens, 1 lost by both, 1 by the pass alone, 0 by the one-user program alone; KL +0.00015 +-0.00015 (own_quantum alone +0.00068). That is no evidence of a difference, and with so few lost
tokens the test can hardly fail: the pass alone loses at most 2.7e-4 of the sure tokens (95 %). 6,912 positions of read text, where more are lost, are queued.

**Blocks `HY41_SPEC=3`: position 8,197 of a source file.** fp32 is sure of its token (0.9998). On the old build (6262b04e5a6, plain experts) the one-user program gives it 0.96, the drafter's pass 0.13, with another order of the
groups 0.99; the weights' formats alone 0.45 to 0.74, depending on the number of CPU threads. Rules committed before each run (SPECULATIVE.md); state 2026-12-27 07:55Z:
- Random errors of the programs' size do not explain it: 0 of 12 continuations of fp32 tip over; in 0 of 120 pairs of runs does any of 46 sure positions move by the 5.0 in log odds that lie between the two programs (largest 4.61).
- Read back from the devices, the event comes back exactly (-1.90, 3.08, 4.23 in log odds). The programs choose other experts from layer 1 on, each time at the cut; every choice read is the 16 best of the program's own scores.
- Exchanging all these choices at 8,197 in the formats' arithmetic moves the token by 3.49 of the 5.0 needed. The last test exchanged those of 8,192 to 8,196 as well (09:08Z, 3236a4a0d8a): 4.37, **not met, so the drafter is off in this
  run, final.** Its four runs are in effect one number (3 and 4 threads give the same bits, 5 and 6 too), so they say nothing about scatter; it is missed by 0.63, less than the 1.2 by which single runs have moved. It shows neither that the
  choices are the whole cause nor that they are not.
- No fault was found in the choices themselves, one-user program included (old build, plain experts): routers of layers 1, 2, 8 and 14 within 2.2e-4 of the host's scores (limit 4e-4), 11 of 12 cases the host's best 16, the twelfth a tie below
  the resolution; groups of layer 1 the 511 best of the device's own scores in all three. In the layers without a limit 8 of 123 router cases are above 4e-4 (largest 5.5e-4), none with another choice.
- What it costs: 128/128 160.8 instead of 254.8 tok/s, real text 155-160 instead of 215-232 (0c4763cf7d0, before two fixes of the pass). `HY41_SPEC=3 HY41_SPEC_USERS=2` turns it on; SPECULATIVE.md says what has to be shown first.
- For it: on five model-written texts with the fitted experts KL +0.00003 +-0.00013, 0 of 17,828 sure tokens lost by either program; soaks with 0 wrong tokens.
- On the current build (9c9cdc187cb) the token is not lost: pass 0.81, one user 0.93 with the plain experts; with the fitted ones it is even in all three (0.46 to 0.56). This does not unblock it.
- On the model's own text the pass is as accurate as one user with the fitted experts: four own texts KL 0.0114, top-1 96.23 %; own_swe32k behind 16,384 tokens, 15,820 positions: KL +0.00026 +-0.00021, top-1 97.69 % for both, right
  alone 67 against 67.

**Second text at 131,072, result (2026-12-27 11:54Z, f5d825f7d0f, fitted experts, one user, log 1227_100104_spec): the check FAILED, by one position.** own_131k_b behind 127,744, 3,072 positions, all
its own tokens: top-1 94.987 +-0.97 % (2,918 of 3,072; the bound of 95.0 needs 2,919), KL mean 0.0138 +-0.0018 (bound 0.020: met), max 0.86. Not repeated, no positions chosen. Of the 154 misses 130 lie where fp32's
first two choices are less than 0.4 nats apart (422 positions), 24 at 0.4 to 1.6 (824), none beyond (1,826). The rule it was judged by is below.

**Cause (fp32 with the boards' formats on the same 3,071 positions, rows before 128,000 exact, 2026-12-27 14:17Z):** the 4-bit experts.

| Formats | KL to fp32 | top-1, % | Misses |
|---|---|---|---|
| stored rows (latents, K/V) only | 0.0013 | 98.53 | 45 |
| dense weights only | 0.0025 | 98.11 | 58 |
| fitted 4-bit experts only | 0.0101 | 96.22 | 116 |
| all as shipped | 0.0110 | 95.96 | 124 |
| all, with plain 4-bit experts | 0.0160 | 95.80 | 129 |
| the boards | 0.0138 | 94.99 | 154 |

**The remaining 0.003 are the older rows that the boards' prefill writes; decode's arithmetic adds nothing measurable** (1227_142349_spec, 57f8f17e203, 3,071 positions; rule fixed before the run: at most 0.0124 behind fp32's rows and the boards' own rows clearly worse).
Decode behind fp32's rows: KL 0.0110, 124 misses, less the simulation +0.00004 +- 0.00044. Behind the boards' own rows: 0.0142, 142 misses, +0.0032 +- 0.0010. Whether the formats or the arithmetic of prefill make the rows differ is not measured on this text
(it needs the simulation over all 128,000 tokens); on end026, 7,300 tokens, it is the weights' formats (below), which makes them likely here. The 142 misses of this run (top-1 95.38 %) do not replace the failed 154.
**Fix considered and not made in this run: 8-bit experts in some layers.** Free DRAM holds 5 layers (453 MB per chip each), worth about 0.0012 KL and 4 to 8 of
the 154 misses if layers count alike (the text's own standard error is 12), for +0.14 ms per step with one user, +1.2 ms with 16, +1.2 to 1.7 ms per layer and chunk of 2,048; 8 h, 16 h at the 90th percentile, in three programs. The check stays failed.
**The same text with 16 users (tests/test_long16.py, bounds fixed before, one run, 2026-12-27 15:33Z, 1227_143339_long16): met, by one position.** 3,072 positions, prompt behind 127,999: top-1 95.05 +-0.95 % (2,920; 2,919 needed), KL 0.0139 +-0.0018. A second user, five steps
later in another slot with its own read of the prompt, has every logit equal; all logits are numbers. One user and 16 are equally accurate here (2,918 and 2,920 of 3,072): the text lies on the bound, and which side it falls on is chance. The failed one-user check stays failed.
The cost has no single place: fitted experts in one group of layers only, first 1,600 of the positions, KL per layer: layers 1-10 0.00018, 11-20 0.00025, 21-31 0.00036, 32-41 0.00039 (all 41 together 0.0090; the groups do not add up, sum 0.0122).


**Second text at 131,072, fixed 2026-12-27 00:22Z, before the text existed:** 513 positions cannot tell 94.9 from 95.0. own_131k_b: another prompt of 128,000 tokens, up to 3,072 tokens the served model writes behind it at the
card's sampling, full fp32 pass. Bar: own_131k_b alone, all its own tokens, KL mean at most 0.020 and top-1 at least 95.0, one run, no choice of positions afterwards. Both texts are reported, own_131k as failed whatever the second one
gives. The first eval round runs at a context of 131,072 because run_spec.json asks for at least that; it does not wait for this result.

### Text that repeats a long document: the model's own sensitivity (2026-12-27 11:48-13:18Z)

A prompt that puts a 33,152-token session behind itself gives other logits when prefill cuts it into other chunks. Positions 33,153 to 33,408 (chat header and user text, read and not written by the model; the
text's own tokens have -log p 9.3 in fp32): between 2048 / 512 / 256 / 128 / decode only, KL mean 0.79 to 1.08, first choice the same in 55 to 73 %; each way is 1.35 to 1.98 from fp32. Rule fixed at 12:05Z, before any fp32
number: if fp32's own swing under noise no larger than the boards' errors is at least half of that, it is the model's; below a fifth, our defect.
- **fp32 against fp32, exact rows before the last chunk (work/logs/edge_chain.log):** noise of 7e-4 in one place, behind layer 1, moves the same stretch by KL 0.68 and 0.73, two seeds against each other 0.84, first choice the same 76 %. Noise of 1e-3 to
  1.6e-3 on every layer: 0.69 to 0.99, seeds 0.98 to 1.16. Rounding to bf16 alone: 0.98. At 1e-2 (state errors still 0.56 of the boards'): 1.34 and 1.48. On the 384 positions just before, written by the model, the same noise gives 0.0007 to 0.0027.
- **Result by the rule: the model's own sensitivity** (0.7 to 1.2 against 0.8 to 1.1). fp32 also amplifies layer by layer as the boards do. Median difference
  behind layers 5 / 16 / 20 / 25 / 40: boards 0.006 / 0.013 / 0.034 / 0.076 / 0.083; fp32 with 3e-3 on every layer 0.006 / 0.012 / 0.018-0.025 / 0.062 / 0.068-0.079 (its two seeds: KL 1.07); one kick of 7e-4 stays 4 to 13 times
  smaller up to layer 20 and reaches 0.034 / 0.054-0.059, because the boards round anew in every layer. No layer of the boards jumps; repetition is not needed for it either (read text in the first copy differs as much, 1.1 to 2.0).
- **Tokens the model wrote** (what is sampled in use): five ways differ by KL 0.0003 (own_swe32k) and 0.0011 (behind a repeated session, 66,344 on): met at 0.005. end026 0.0057 and end030 0.0054: **missed**, limit unchanged. The cause stays open by the rule fixed before (own sensitivity
  only if fp32's is at least half of ours): fp32 against itself with noise of bf16's size (1.6e-3 per layer) gives 0.0013 to 0.0022, 0.47 and 0.45 of the mean distance between our ways (0.0038 and 0.0040; the largest pair decides the check).
  The first choice changes at 1 to 5 of 128 positions there, none is above KL 0.1. Larger noise was not tried: its size would have been chosen after this result.
  Distance to fp32 on the same 128 written positions each (KL): boards 0.0214 +-0.0054 (end026) and 0.0237 +-0.0052 (end030); fp32 with all shipped formats behind fp32's own older rows 0.0148 and 0.0100, nearly all of it the 4-bit experts
  (alone 0.0137 and 0.0094; dense 0.0038 and 0.0027; stored rows 0.0013 and 0.0028). So the formats explain 69 % and 42 %; the rest, +0.0066 +-0.0036 and +0.0137 +-0.0045, are older rows, prefill's bfp8 output or arithmetic.
  **For end026 the rest is separated (2026-12-27 17:05Z): it is the weights' formats on the prompt's own rows, not the program.** fp32 arithmetic with all weight formats from position 0: KL 0.0218 +-0.0044, top-1 92.97 %; the boards' decode 0.0215, 92.97 %. The two are 0.0028 apart, as close as the closest
  two of our ways of reading (0.0029 to 0.0058). Experts alone 0.0199, dense alone 0.0047; with prefill's bfp8 output too 0.0226 (three more changed first choices of 128, no clear cost, a small one not excluded). Not in the run: the stored rows' formats, device arithmetic. end030 was not run from position 0.
  Of the boards' 9 and 5 changed first choices 7 and 4 are also changed in the formats' run, whose own changes all lie where fp32's first two choices are at most 0.21 nats apart.
- **Checked with the formats themselves (2026-12-27 16:14Z, prediction written before: about 1.8):** fp32 arithmetic with all shipped formats, older rows from fp32, is 1.88 +-0.40 from fp32 on these 256 positions (first choice the same 55 %), the boards'
  four ways that read all of them 1.79 to 1.98 (53 to 57 %). To each of the four it is 0.93 to 1.12, as far as they are from each other (0.81 to 0.99); its median 0.46 against 0.51 to 0.65; 94 of its 114 changed first choices also change on the boards.
  Fitted experts alone 1.58, plain 4-bit experts instead 2.32. The text's own tokens have -log p 9.08 with the formats, 9.28 in fp32: another reading, not a worse one. So the formats account for the distance here, nothing points to the program.
  The way in chunks of 2048 has only 64 positions there (formats 1.61 +-0.49 from it) and decides nothing.
- **Reservation, written before the line above, which answers it for the medians:** the rule holds on the mean, which large jumps carry (fp32 to boards 1.79, noise 1e-2 1.35 and 1.49: 0.79 of it). The median position of the boards is 0.51 to 0.75 from fp32, of the noise 0.24. The boards round like noise of about 3e-3 per
  layer, not like bf16 (1.6e-3): in layers 5 to 21 their two ways part 2 to 3 times as far as bf16 noise explains. All numbers: work/again/twice_cmp.txt.
- **Not shown:** fp32 behind more than one copy. At 126,976 (fourth copy) the boards' ways grow about three times further apart, and at 1M behind 141 copies one written token of p 0.999 at its first place has 0.60. Real text there is inside its bounds (long1m: KL 0.0073, top-1 97.7).

### Large single-step differences on some prompts: no fault, precision (2026-12-26 16:40-17:35Z)

16 prompts (documents cut at arbitrary places), 300 forced steps each: in 80 of 4,800 steps the verify pass or the 16-user program is more than KL 1 from the one-user program, up to 27.
- fp32 on three of them, 900 steps: our weight formats alone, computed on the CPU, are above KL 1 at 25 steps, the one-user program at 27, the pass at 30; 20 and 22 of them are the same steps (about 1 by
  chance). Top-1 94.0 / 93.7 / 93.9 %.
- Every one of the 80 steps repeats bit for bit in each program. The state counts more than the program (mean KL 2.4 between states, 0.7 between programs), no program's state is the odd one, and the
  jumps stay without any prefill. All 1,280 engram rows checked are right (1226_164920_spec).
- On real text of the model (own_swe32k, 17,509 positions) the largest single KL is 0.93.
- Not compared with fp32: such prompts past 2,048 tokens, where the jumps are six times as frequent. Details: SPECULATIVE.md.

## 5. Evals

| Eval | Result | 95 % interval (Wilson) | Wall time | Steps sampled on the host | Build |
|---|---|---|---|---|---|
| GPQA-10 | 10 of 10 | 72-100 % | 358 s, 10 at once | 0 of 37,564 | 9ce1b20a885 |
| GPQA-10 | 10 of 10, 74,697 tokens | 72-100 % | 308 s, 10 at once | 0 of 37,985 | 0c4763cf7d0, drafter on (2.59 tokens a round) |
| SWE-bench Pro short | 2 of 2 | 34-100 % | 1,798 s, beside other load | mixed with checks, see HISTORY.md | 9ce1b20a885 |
| SWE-bench Pro short | 2 of 2, audited; 113 requests, 0 errors, 39,841 tokens | 34-100 % | 785 s, 2 at once | none from 20:05Z on (before: counters shared with the API tests) | 0c4763cf7d0, drafter on |
| GPQA-10 | 10 of 10, none cut off, 68,854 tokens | 72-100 % | 307 s, 10 at once | 0 of 30,979 | 1ad471a7b39, drafter off (first round) |
| SWE-bench Pro short | 2 of 2, audited; 138 requests, 0 errors, 84,473 tokens; 135 of 138 requests start from a cached prefix (4,965,120 tokens from the cache, 188,060 read) | 34-100 % | 1,521 s, 2 at once | 0 of 74,242 | 1ad471a7b39, drafter off (first round) |
| SWE-bench Pro V1, 10 tasks (gate), first round | 8 of 10 raw; **4 of 10 audited** (a pass that fetched anything from a forge or package index counts as failed); 838 requests, 0 errors, 214,724 tokens; 824 of 838 requests start from a cached prefix | raw 49-94 %, audited 17-69 % | 3,666 s, 4 at once | 0 of 156,095 | 1ad471a7b39, drafter off |
| Terminal-Bench 2.1, 10 tasks (gate), first round | 9 of 10 raw; **8 of 10 audited**; one task was never graded (grader timed out) and counts as not solved here; 333 requests, 0 errors, 948,489 tokens; 315 of 333 requests start from a cached prefix | raw 60-98 %, audited 49-94 % | 5,538 s, 4 at once | 0 of 515,784 | 1ad471a7b39, drafter off |
| GPQA Diamond, 198 | not run | | | | |
| MMLU-Pro, 500 seeded | not run | | | | |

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

Task lists fixed before the first run: `evals/tasklists.json` (seed 20261225). The card gives no scores for this instruct model that these could be compared with.

## API parameter tests

22 of 22 passed on 0c4763cf7d0 with the drafter (438 s), 9ce1b20a885 (377 s), 6ccbcdf5d03 and 41ae96b7858; no failure to classify. Thinking is turned off with `--chat-template-kwargs` in the test requests
only (`reasoning_effort: no_think`, a switch the model's own template has); the server's default keeps it on.

**Item checks that FAIL at their first limit.** During the bring-up some limits of single-stage checks were raised, and one check replaced, after they had failed
(found in an audit of the tests' history, 2026-12-26 13:12Z). All are back at the first limit except the kv_a check of the first sparse version; the narrower checks added beside them stay. The values are from item tests before 06:25Z, not from the served build. Last measured values
(relative error against fp32, worst user):

| Check | Limit | Measured | Raised or dropped in | Cause |
|---|---|---|---|---|
| decode, latent (moe_in) | 5e-3 | 8.2e-3 one user, 9.5e-3 16 users, 1.0e-2 in layer 5 on 9c9cdc187cb (12-27 06:06Z; the soaks of that build start all the same): FAILS | 9b1ae11c845 (to 2e-2) | bfp8 weights: alone they give 9.2e-3 to 9.6e-3 on the host where the device has 9.5e-3 to 1.0e-2 (layers 2 and 5; layer 11 8.4e-3 and 9.4e-3 against 8.9e-3 and 9.8e-3); on the same weights the check at 4e-3 is separate |
| 16 users, sum of the experts, and moe_up, layer 5 of mixed4k (plain experts, 1226_164829, three runs alike) | 0.2 | 0.25, 0.24: FAILS; layer 5 of the usual text with the fitted experts 0.11 passes | 8670e53ed6d (written with 0.25; 0.2 since 12-27 06:24Z, 6225123f438) | the same runs fail "experts chosen as the reference": 14 of 16 users, the two others at gaps of 1.05e-4 and 1.6e-5 between fp32's 16th and 17th; not computed on the host for this case |
| verify pass, latent (moe_in), layers 7 / 8 / 14 / 39 (9c9cdc187cb, fitted experts, 12-27 06:19Z) | 5e-3 | 9.8e-3 / 1.0e-2 / 8.3e-3 / 6.6e-3: FAILS in all | 618508e143c (written with the raised 2e-2) | the formats alone, on the host: 9.9e-3 / 1.0e-2 / 8.4e-3 / 6.6e-3 |
| verify pass, shared expert, same layers | 1e-2 | 9.8e-3 / 7.5e-3 / 1.1e-2 / 1.3e-2: FAILS in 14 and 39 | the same (3e-2) | the formats alone give the same four figures |
| verify pass, sum of the experts, and moe_up, same layers | 0.2 | 0.26, 0.24 in layer 7: FAILS; the others 0.076 to 0.17 | the same (0.25; failed there too) | inferred: one other expert at position 1,028, where fp32's 16th and 17th are 2.4e-5 apart; that exchange alone, on the host, gives all five figures of the devices, also in fp32 arithmetic (0.25) |
| decode, shared expert | 1e-2 | 8.9e-3, 9.0e-3: passes | 9b1ae11c845 (to 3e-2) | |
| 16 users, divisors of the sparse attention | 1e-2 | 1.2e-2 to 1.9e-2: FAILS | dcc138826f9 (only shown) | shown in part: rounding the inputs to bf16 gives up to 1.1e-2, the device's query is 7e-3 off as well; from the device's own query 2.2e-3; the quotient o is within its 1e-2 (7.6e-3) |
| 16 users, sums over all chips per head (the served version) | 1e-2 | 2.5e-2, 2.6e-2; layer 1 of mixed4k 6.6e-2 (median 7.4e-3; the same in every build measured, added to this table 16:50Z): FAILS | a086dfa15b8 (written with 3e-2 when its sibling had failed at 1e-2) | the formats alone give 2.7e-2 and 3.9e-2 at these positions (host); see the next row |
| 16 users, the same sums from the device's own query, per head | 1e-2 | reason 5.9e-3 passes, mixed4k layer 5 1.8e-2 FAILS (median 1.2e-3; logs 1226_132749, 1226_132754), layer 1 2.6e-2 FAILS (median 1.6e-3; 1226_144106) | new in dfbbf310fb3 | shown for this text: the check's reference takes fp32's groups and fp32's row of the new token, the device chose 2 of 511 groups differently, each within 0.03 of the cut; with the device's own inputs the kernels are 4.3e-3 off (logs 1226_135510, 1226_135514) |
| the same with the device's own groups and row, layer 1 of mixed4k | 1e-2 | 1.2e-2 in 2 of 1024 heads: FAILS; o, the quotient, 3.9e-3 | new, 14:05Z | shown: the FPU aligns the 8 products of a lane to the largest and rounds each to 10 fractional bits before adding (tt-isa-documentation, MatrixUnitArithmetic); a host model of it gives the same worst head, 1.2e-2, and the same count over the limit, 2; all of it from the rotary part. Computing that part in 4 passes (HY41_ROT=4, off by default) brings the worst head to 7.7e-3, none over the limit (1226_144101); against fp32 nothing changes (o 7.8e-3 to 8.2e-3), time per step and texts queued |
| streams after one attention, engram or dense item | 5e-3 | one user 1.0e-3 to 3.0e-3, 16 users up to 4.2e-3: passes | 0f1b31f0331 (to 1e-2) | |
| 16 users, streams after chained layers | 0.1 | 4.6e-2: passes | was 0.15, one user has 0.1 | |
| 16 users, first sparse version (never served), kv_a's rope part | 1e-2 | 3.9 to 9.9: FAILS | 44f7ec7247d (dropped, no cause written down) | unknown; that version was deleted in a2d7cad1571 (the default's 32 kernel binaries are unchanged by it) |
| 16 users, last job's sums per head | 1e-2 | 1.6e-2: FAILS | a086dfa15b8 (to 3e-2) | not split up for this program |
| 16 users, layer 1 on reason: sums per head; divisors; from the device's query: divisors, sums, sums per head | 1e-2 | 5.9e-2; 1.4e-2; 1.2e-2, 1.8e-2, 1.8e-2: FAILS (with HY41_SUM=1 5.9e-2; 1.4e-2; 1.5e-2, 2.3e-2, 2.3e-2) | first run of this case 17:58Z | the token's own row in the device's formats: with the device's own groups and row it is 6.6e-3 with both settings and passes |
| 16 users, layer 5 on reason: sums per head; divisors | 1e-2 | 2.6e-2; 1.9e-2: FAILS with both settings; from the device's query 5.0e-3 passes | first run of this case 17:58Z | as for mixed4k above |
| 16 users, layer 5 on mixed4k, experts chosen as the reference | 15 of 16 users | 14: FAILS (1226_164154, _164829) | first run of this case 16:42Z; the same with every setting | the two users: gap of 16th and 17th expert 1.05e-4 with scores off by -1.8e-4 / +9.1e-5, and gap 1.6e-5: ties within the scores' error |
| the same run, sum of the experts and streams behind it | 2e-1, 5e-2 | 2.5e-1 (median 1.1e-1), 5.4e-2 (median 1.8e-2): FAILS | as above | shown on the host for the sum: the user at 3800, whose expert 202 became 313 at that tie; with fp32's 16 experts it is 9.8e-2, with the device's 2.3e-1 in fp32 and 2.5e-1 with bfp4. The streams' line is probably the same user, not split up |
| 16 users, layer 11, shared expert | 1e-2 | reason 1.3e-2, mixed4k 1.4e-2 (median 1.2e-2): FAILS (1226_164159, _164203) | first run of these cases 16:42Z; the same with every setting | shown: bfp8 weights and bf16 input alone, everything else fp32, give the device's figures (1.3e-2, 1.4e-2, median 1.2e-2); nearly all from the weights |
| verify pass (not served), query and sums by head | 1e-2 | sums 1.4e-2 to 2.2e-2: FAILS | 0fe3c802b2e (to 1.3e-2 / 7.3e-2; back in 4b7b9495a55) | formats alone give 1.6e-2 to 2.7e-2 there |
| verify pass (not served), mixed4k 2040-2149, KL | 0.02 | 0.283, top-1 92.7: FAILS | b82f47fe6f0 (not judged; back in e7ba3874d17) | output of a tool, where fp32 itself is wrong by 7.3 nats a token |
| verify pass (not served), mixed4k 0-79, KL against the one-user program | 0.02 | 0.044: FAILS | not judged before | open; against fp32 the pass is 0.021 worse with a standard error of 0.022 |
| drafter against fp32, anchors in the prompt at 96-211, drafts 1 / 3 / 4, KL | 0.021 to 0.049 | 0.031 / 0.067 / 0.041: FAILS | new | open; can only cost acceptance, the pass decides every token; anchors in the model's own text pass (0.001-0.004) |
| verify pass (not served), reason 0-79, KL | 0.02 | 0.0212: FAILS | not judged in log 1226_103137, whose PASS is therefore wrong | open |

Never run until now: for a sparse item alone, test_dec16 returned before "streams after" (5e-3), "next input" (1e-2) and "next input identical on all cores"
(since a086dfa15b8). They run again from a2d7cad1571 on and pass on both texts (4.4e-3, 5.5e-3, identical).

## Stability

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

**One user's faster decode (02914c3a3f8: ring 56 + 8, faster choice of groups, page read; with prefill wave 1 and the adapter's fix): 30 minutes, printed PASS, does not count until it is shown that its tokens varied** (2026-12-27 13:01-13:35Z, log 1227_125723_spec): 71,283 steps of 16 users, 8,566 of one, 1,663
prompts, 0 wrong, longest wait 29 ms, no wait gave up. The final build is soaked again.
Why it does not count (14:52Z): the soak compares a build with itself, and neither its log nor saved data say how many different tokens the reference held. A run at 14:41Z (1227_134238_spec, test builds `eng`, `englate` and
`qx`) had a baseline that gave one single token in 256 steps on the text and in 256 free ones, and every variant was "equal" to it: that result is withdrawn. **Cause, shown at 16:41Z (1227_161552_spec):**
the test ran one step of each build without loading the L1 image in between. `qx` counts signals between cores differently from all other builds (to the root, and in the lanes' exchanges; the waits listed first are the latter, which one fails first was not looked at); the default build right behind it in the same L1 gave up 832 waits, wrote wrong rows in 29 of 30 window
layers and logits that are not finite. `qx` itself and the default build on a new image are right, every logit equal. The server runs one build per process and loads the image whenever the program changes, so it cannot get there. The test loads the image before every build now. For the default build speaks 1227_142349_spec, right after it: 2 x 3,071 steps behind 128,000 tokens, all logits finite, 674 and 677 different first choices, KL to fp32 0.011 and 0.014. It says nothing about 16 users.
From a53e9d38ccf on the soak fails below 20 different tokens in the first 256 of a slot's reference or with logits that are not finite. All earlier soaks lack this count too.

**Soak of 9c9cdc187cb with the drafter (2 users in turns) and the fitted experts, 2026-12-27 06:42-07:14Z (1227_062016_spec): PASS.** 55,360 steps of 16 users, 61,564 of one, 1,283 prompts, 126 whole streams, 51,722 rounds of the
drafter (2.81 tokens each; 407 starts with two users in turns), 0 wrong tokens, longest wait 36 ms. 0 of 211,536 cuts of the group choice lay outside the usual window. A second soak of 10 min that forces batches in parts (`HY41_SPEC_UNITS=40`, 77,318 further parts; 07:14-07:27Z): PASS, 0 wrong in 13,584 + 16,912 steps and 322
prompts; one round of the drafter took 1,268 ms (mean 13.5). Very likely the soak's own memory read: in a third soak (dd11913cc82, 6 min, seed 3, PASS, 0 wrong) the two longest rounds (2,468 and 1,674 ms) stand
right behind such reads of 2,441 and 1,645 ms and contain 0.1 ms of waiting for the boards; three of 121 to 148 ms within one second are not explained, the longest wait for a line was 19.5 ms. Started although two item checks are failed at their first limits
(formats and a near tie, see the table of failed item checks); both are about accuracy, not stability.

Soak (`tests/test_soak.py`): one and 16 users in turns, new prompts in between, whole prompts read again in calls of 2048 with steps of 16 users between the calls; every token, and the logits behind whole
prompts, compared with the first pass. One wrong token or a wait that gives up fails it. It was written after the server on 6ccbcdf5d03 stopped in a 16-user step after 18 minutes, and reproduced that stop. Every build is served only after it has passed.

| Build | Drafter | Time | 16-user steps | One-user tokens | Prompts | Wrong | Longest step, ms |
|---|---|---|---|---|---|---|---|
| 9ce1b20a885 | none in the build | 30 min | 76,339 | 5,883 | 1,602 | 0 | 31 |
| 6fa4716d2b4 | on | 30 min | 63,787 | 75,581 | 1,809 | 0 | 37 |
| 0c4763cf7d0 | on, 2.77 tokens a round of 13.2 ms | 30 min | 50,476 | 54,480 | 1,399, 116 of them whole with 1,515 steps between their calls | 0 | 37 |

Prefill's paths that no test had judged one by one (125cdc9e685, 1226_215557_p_paths; the kernels read for them, list in PREFILL.md): prompts of 6 to 135 tokens, last chunks with 6 to 64 real tokens, chunks of 128
and 512 behind 32,768, starts at 256, 6,400, 7,168 and 7,936 as behind a cached prefix. Prefilled against forced decode KL 0.0000 to 0.0035, against fp32 as close as decode (0.0006 to 0.031 on
code, 0.0031 to 0.0070 on own_swe32k), repeats bit for bit equal where a prompt ran more than once (the five own_swe32k prompts ran once). The job ended with rc 1, not complete: its last case, own_131k at 130,304 (later portions of scores, wrap of the score ring, against
fp32), found no reference logits on disk, so that path is not judged yet; it was repeated on the merged build, see below. Paired over the 3,508 positions of the own_swe32k cases, prefilled minus forced decode is -0.00007 (95% -0.00040 to +0.00027). Also open until then: a chunk
of 512 that needs a second portion of scores (from 39,936). One token repeated 120 and 2,100 times ran without a stop and with equal repeats, but its next token is certain whatever is attended to, so equal scores at the cut
are not judged by it. No kernel counts its paths yet: that a case takes its path is concluded from its lengths. Still without a test on the boards: chunks of 128 and 512 in the last 1,792 tokens of a 1M context, a few extreme inputs (PREFILL.md, 9 and 12 to 15).

On the first eval round's build (d5da20123ad, 1226_224148_p_paths_in, rc 0) all 16 cases ran, every own_* prompt twice with the same bits. Short prompts and short last chunks: prefilled against forced decode KL 0.0000 to
0.0041; own_swe32k against fp32 0.0031 to 0.0066. The two at 131,072 (later portions of scores, second portion of a 512 chunk), judged on the host against own_131k: 130,500 tokens, 501 positions: KL 0.0140, top-1 95.4;
130,660 tokens, 401 positions: KL 0.0142, top-1 94.3 (limit KL 0.020; the 95.0 of top-1 is set for the four own_* texts together). Time: 32,868 tokens 4.92 s, 130,500 tokens 22.89 s.

Prefill's sparse attention with memory filled with garbage first (d16a5624f62, 1226_203751_p_dsafresh3, one layer, chunk of 2048): 8 runs, alone and behind another chunk, all the same bits, 0 words written outside the
chunks' blocks, no value that is not finite; per token against fp64 on the device's choice median 0.0071, max 0.011. This was the first pass of this test on the present kernels.

Prefill branch pf-rel (empty lists skipped, change B, shuffled outputs in bf8), against today's build: without bf8 bit equal in all 19 prompts, 0.7 to 2.2 ms a 2048 chunk (3 asked for). With bf8: KL to fp32 paired over
11,619 positions +0.00006 (95% -0.00019 to +0.00033; allowed +0.001), top-1 -0.06 points; the whole branch 6.9 ms a chunk faster at 32K, bf8 alone 4.7 to 6.1 ms by prompt, one run each, where 5 ms measured in the chain were
asked for. The branch's garbage-first test passed (1226_*_p_dsabfr_b, chunks of 2048 and 512, 16 runs, 0 words differ; same prefill code as the prepared merge ccccd422a21). bf8 alone in the chain of layers 0 to 5, both forms alternating 150 times in one opening
(1226_223109_p_rel_ab; conversion and bar committed before the run, d8e990d87e0): 6.71 ms a chunk (95% 5.82 to 8.51), 5.00 asked for. So the branch goes into the first round's build
(d5da20123ad); the prefill paths are run again on it. Whole prompts showed less for bf8 alone, 4.7 to 6.1 ms; why the chain shows more is not known, so read it as 5 to 7. Whole branch, without the server: 32,768 tokens
5.01 -> 4.90 s, 131,072 tokens 24.46 -> 23.96 s. Uneven edges (1226_*_p_dsaedge3, 8 sequences of chunks of 2048, 512 and 128, one of them with a single token behind 2048, up to position 4,096): 0 words differ; it passed two
minutes after the merge, which should have waited for it.

**The first soak of the first eval round's build (d5da20123ad) FAILED after 11 minutes (1226_234850_soak, rc 1; 14,481 steps of 16 users, 378 prompts, 0 wrong tokens before): the host reported the tokens of feed 17,675 as gone.**
A fault in served code, in every build before 1ad471a7b39: the reader (tt/engram/engram.cpp, eng_loop_tokens) looked first at the feed's place and then whether the feed had been served. If it lost its CPU between the two and the
feed arrived meanwhile, it took it for one that is gone, raised, and the server would have ended for all users. That it was this and not another fault follows by elimination: the caller was two feeds ahead at most, not 256, and the
feed was not a reload. Fix: the two looks in the other order, the clock before both; nothing on the devices changes. tests/test_engram_gap.py (host only) puts a pause of 2 ms between the looks: old order 369 of 400 feeds reported gone,
new order 0 of 400; as shipped 0 of 20,000. The first round's build is therefore 1ad471a7b39 = d5da20123ad + this fix, and its soak starts anew. (Its first start, 1227_003734_soak, was
ended by the queue's watchdog after 200 s without output: compiling, after a job with other kernels; no test ran.) The soak of 1ad471a7b39 PASSED (1227_004957_soak, 30 minutes, drafter off, pages from the whole pool): 72039 steps of 16 users, 6795 of one, 747 stretches, 1593 prompts, 98 whole ones with 1316 steps between their calls, 0 wrong, longest wait 59 ms. The results on d5da20123ad above hold for it: same kernels, programs and weights.

Known limit of the first round's build, by review after that defect: if the whole server process stands still for longer than a wait's limit (10 s) in the middle of a step, the wait can end as a timeout although the devices answered,
and the server ends. Shown on the host by stopping the process (9 s of 10 s: 1 of 3 waits), never seen in a run. The next build counts running time only. The drafter's host code (tt/spec) was held at each of its 277 places
(tests/test_spec_gap.py, 69 s, PASS): no wrong token, no exception.

Soaks up to 0c4763cf7d0 took their pages from the first 4,096 of a pool of that size; the server's pool has 6,144, so group numbers of more than 16 bits had been used only in the server. From a3e5333907b on the soak takes
its pages from all over the server's pool.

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
  therefore reports seven known differences (eight with the drafter and the new 16-user settings) and FAILS; within one program repeats are bit for bit equal: a request beside 15 others gave the same tokens and probabilities 4 of 4 times in all 14 cases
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
| 16 users: experts guessed and read early (`HY41_GUESS`, built) | 0.56-1.04 ms (expected) | 1 more | never measured in a run that counts |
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

To be filled at the end from `bringup/run_cost.py`; hours per attempt in HOURS.md.
