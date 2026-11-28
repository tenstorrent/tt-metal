**#1221 answered, with the kernel cuts for #1248** (16:20 PST 11-27; from the code on ltx-rt and the #773 and #840 data on disk, no device job)

**Kernel cuts** (10 s 1344x768 clip, Sol; 50 sparse calls a step, 400 a clip at 8 forwards)

| cut | ms a call | ms a sparse step | s a 10 s clip | measured or estimated |
|---|---|---|---|---|
| A: main's #66705 on ltx-rt (#871 lands it) | 1.43 | 72 | 0.57 | measured a call (#840) |
| A2: row-max cut | 0.17 | 9 | 0.07 | measured a call (#840) |
| Mask reuse as #773 tested it | 0 | 0 at 10 s (13 at 6 s) | 0 | measured (#773) |
| Plan cache inside the op (needs held masks) | up to 1.52 | up to 76 | up to 0.53 | estimated ceiling; 1.13 of it may only move into the K/Q wait |
| C: member tables built once a call | up to 0.77 | up to 39 | up to 0.31 | estimated ceiling; #874 sizes it |
| D: overlap the K/Q wait with compute | up to 0.72 | up to 36 | up to 0.29 | estimated ceiling; #873 measures it |
| B: even out cores and chips | up to 1.68 | up to 84 | up to 0.67 | estimated ceiling; overlaps D; #874 sizes it |
| E: first stage of each step | up to 1.81 | up to 91 | up to 0.72 | #840's estimate, not rechecked |
| F: do not stream unused K/V pieces | up to 0.25 | up to 12 | up to 0.10 | estimated ceiling |

A and A2 are measured and landing: 13.15 s to about 12.5 s. The plan cache, C and D can add: 3.0 ms a call, 150 ms a step, 1.1 s a clip if each is reached in full, so about 11.4 s against NVIDIA's 3.7 s. A sparse step would be about 1184 ms (1.59x over dense; today 1414 ms, 1.33x; 1217 needed). The rest of the gap is outside these cuts: about 750 ms a step outside the sparse op (6.0 s a clip) and the op's compute (7.56 ms a call, 3.0 s a clip).

**The mask pass: both numbers are right, they are two different passes**

1. #773's reuse test skipped the host ops that make the mask (pool, two gathers, route). It did skip them at 10 s: 50, 100 and 50 of those calls against 400 sparse calls (`post773.report.txt:8`).
2. The profile's 2.34 ms is inside the sparse op: its own planning from the mask (unit tables 1.13 ms, step plan 0.39, member tables 0.77). It runs on every call, whoever made the mask, so the reuse test could not save it.
3. The 2.34 ms is real. The profiler adds 0.27 ms to the whole call, so at least 2.0 ms is real.
4. Cheapest cut: C, the member tables. One function (`sparse_ring_streaming.hpp:1310`) rebuilds them 330 times a core a call. No held mask needed. A plan cache needs held masks, whose quality nobody has checked, and 34 MB of DRAM a chip.
5. Sync waits (2.92 ms): only the K/Q wait (0.97 ms) is a barrier compute could overlap. Compute waits at `sparse_ring_streaming.hpp:496` for rows its reader holds back (`sparse_ring_reader.cpp:495` and `:579`) until the balance core has sent the unit table and the row swap between chips has arrived (`sparse_ring_balance.cpp:253`, `:260`). A core could start on its own rows before that. The other 1.93 ms is not a barrier: popping K/V pieces 0.25, uneven cores 1.05, uneven chips 0.63.

**Open:** at 10 s, doubling the host pre-pass cost 30 ms a step, but removing it saved 0 (at 6 s the two agree: +16 and -13). Nothing on disk explains it. The reused mask is not costlier for the op (1% denser, same imbalance between chips). #773's control for this never ran.

**Proposed tasks**
- T4: blx04 jobs at 10 s, one each for the Sol, held and host-delay arms, held clips saved, then VBench and a look. 0.5 agent-day. Settles the open 30 ms and the quality of held masks.
- T5: marks inside the balance kernel in the next profile job. 0.5 agent-day. Shows why the unit table comes 0.77 ms later on chips that swap rows.
- T1: member tables once a call. 1.5 to 2 agent-days, after #874.
- T2: own rows first (D). 3 agent-days, after #873.
- T3: plan cache. 2 agent-days for unit tables and swap lists, 2 more for plan pages, after T4 and T5.

**Two corrections to #840's table** (review #868): its column "main with the cut" is main without the cut (11.78 ms a call, rest 0.47, profiler 0.27; the cut head runs 11.61 ms and was not profiled). And a step has 50 sparse calls, not 48, so its step and clip columns were 4% low. No conclusion changes. The corrected write-up is `tt-project/t840/MESSAGE.md`.

Details and cites: `tt-project/t872/ANSWER.md`.
