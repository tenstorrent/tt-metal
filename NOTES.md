# Task #791 notes (H3 non-attention step time: zone profile, to_out and FF down)

State at 01:45 PST 2026-11-27. Device work is on exabox only (blx04 comes back when sulphur's hold file is gone
and `ttp lock blx04` is allowed, user #1057; nothing of mine is queued there).

## Branch

`ttp/t791-h3-non-attention-step-time-beyond-769-o9`, base 33409a262e2b (#769's unlanded stack).
- 8fc086b52ca4 + c755dbfebd39: `MINIMAX_H3_TO_OUT_MM_FIDELITY`, `MINIMAX_H3_FF_DOWN_MM_FIDELITY` (default HiFi2) and
  `test_to_out_and_ff_down_flags`. Measured: under the stop rule (below), so not worth landing by themselves.
- b4671d1d1c79 reverts the two profile-only commits. The zone patch (kernel sum zones, SUM_COUNT 8, SwiGLU zones)
  is `tt-project/t791/zones-profile.patch` in the project root; apply it uncommitted before a profile submit
  (`git apply`), remove it after the wrapper synced (`git apply -R`). It never lands.
- Harness and job scripts are in the root checkout under `tt-project/t791/` (tp-commit d1ce6fb4d1b9).

## Running: exabox run exa-ops2-t791-1127T093920 (bh-glx-120-a07u02, up to 5 jobs of 10 min, about 30 box-minutes)

Build job 240131 first (the kernel files changed), then device jobs. One job runs every item that fits.
Items: profile ff1 9216 (with SwiGLU zones); ops ff1 and ff1_noact 9216 (what the fused SwiGLU costs);
ops to_out_rp, to_out_bf8, to_out_cast8 9216 (each times today's to_out in the same job as ref_hifi2);
profiles to_out, ff2, to_qkv 9216; ops to_out_rp, to_out_bf8, ff1, ff1_noact 6112; profile to_out_rp 9216.
- status: `tt-project/exabox/submit.sh status exa-ops2-t791-1127T093920` (0 ended, 1 running)
- then: `tt-project/exabox/submit.sh fetch exa-ops2-t791-1127T093920`, `python3 tt-project/t791/sum791.py`

## Next step (the wake)

1. Fetch and read the run. Stop rule: an arm under 20 ms per step at 10 s is dropped.
2. to_out_rp (row-parallel to_out, no gather) or bfp8 on the wire at 20 ms/step or more: write it behind an off
   switch, default off (attention_minimax_h3.py line 812; `RowParallelLinear(7168, 5376, bias=False)` and
   `forward_fused_addcmul(x, residual, gate, mmrs_config=FusedMMRSConfig(CoreCoord(12, 8), ...))`), CPU test that
   fails on the base. It changes rounding, so the quality gate (VBench, 5 seeds) is owed before default-on: a
   follow-up once the exabox weight caches are warm.
3. SwiGLU zones: if copy, Dst hand-offs and init calls (not silu itself) carry the epilogue, batch several pairs
   per Dst acquire in `swiglu_block` (bit-identical). If silu itself does, the fp32 Dst mode decides its cost
   (fp32 arm of the exp against exp_21f): #769's balanced pins turn fp32 Dst off for FF up, say so there.
4. Fused norm kernels only if a profile shows 0.3 s or more per 8-step clip. Not shown so far.
5. Hand-off: measurement only unless step 2 or 3 gives a product change; `message` with the reconciliation.

## Results so far

Exabox run exa-ops-t791-1127T082411 (a07u02; build 240022 on a06u08; device jobs 240043, 240047, 240049, 240052,
240054, 240057, 240058, 240067; 00:39-00:53 PST; about 13 box-minutes). Tables:
`python3 tt-project/t791/sum791.py`, data in /home/smarton/fasth3/data/exabox/exa-ops-t791-1127T082411/.

Zones at 6 s (6112 rows), ms per call, 50 calls per step:

| | FF up | FF down | to_out | to_qkv |
|---|---|---|---|---|
| op span | 2.690 | 1.282 | 1.130 | 1.926 |
| matmul issue (math thread) | 1.145 | 0.733 | 0.426 | 1.615 |
| unpack waits on the gathered input | 0.088 | 0.051 | 0.469 | 0.256 |
| unpack waits on weights | 0.265 | 0.018 | 0.028 | 0.318 |
| waits on output room, partials, Dst | ~0 | ~0 | ~0 | ~0 |

- to_out waits on the gather for 42% of its span. FF up: about 1.5 ms of the math thread is outside the matmul
  and the waits (fused SwiGLU suspected; the second run measures it). to_qkv's math thread is stalled inside the
  matmul zone by the unpacker's waits. No op waits on its output.
- Arms, saving per step at 10 s against table HiFi2 (same node): to_out LoFi 0.4, best to_out pin 8.3 (HiFi2
  [4,8,8,4,2,T]), FF down LoFi 9.6, FF down LoFi + pin 11.9, FF down pin at HiFi2 1.4. At 6 s: at most 2.1 and
  9.0. All under 20 ms per step: dropped, no e2e row or quality gate owed.
- blx04 job 740 (to_out, 10 s, older snapshot; I ended it with `tt-device-mcp kill 740` because my parser was
  slow, not a device fault): op 1.664 ms, matmul issue 0.623, unpack waits 1.517, output back-pressure nil.

## Run 3041 (03:10 PST 11-27): second exabox run read, product change committed

State: code head bf45446d3774 (row-parallel to_out behind MINIMAX_H3_TO_OUT_ROW_PARALLEL, default off). CPU: whole
test file 22 passed; on the base the new test fails 5 of 5 (am has no RowParallelLinear). Opus ponytail review: no
block findings. No device test of the product path and no e2e row yet: both are in the follow-up.

Second run exa-ops2-t791-1127T093920 (node bh-glx-120-a07u02; build 240131, device jobs 240136, 240153, 240206,
each 10 min or less, about 25-30 box-minutes; run 1 was 1 build + 8 device jobs, about 13 box-minutes). It ended
FAILED exit 6 because one item, ops:to_out_rp:9216, was given up after 4 tries: its blocking descent tried
candidates that do not fit L1 ("Statically allocated ..." TT_THROW, e.g. (12,4,8,4,2,1) and (8,4,14,4,2,1)), each a
recompile under the 150 s cap. Only its second reference and end marker are missing; no fourth cluster try.

Zones at 10 s (9216 rows), ms per call, 50 calls per step: op / matmul issue / in0 wait / in1 wait
- FF up 3.743 / 1.633 / 0.253 / 0.386, SwiGLU silu 0.469 + pack 0.509; about 1.5 ms of math-thread time in no zone
- to_qkv 2.873 / 2.421 / 0.423 / 0.435
- to_out 1.694 / 0.636 / 0.688 / 0.063 (41% waiting on the gathered input)
- FF down 1.809 / 1.094 / 0.076 / 0.025
- row-parallel to_out 1.510 / 1.004 / 0.480 / 0.016
No op waits on its output. Sum 10.12 ms per block = 506 ms per step (6 s: 7.03 = 351).

Arms (ms per call, saving per step = 50 x difference; same job, same node):
- row-parallel to_out, 10 s: 2.2238 -> 1.6288 HiFi2 on ff2's pinned blocking = 29.8 ms/step (other pins 31-32, LoFi
  adds 2: not taken). 6 s: 1.5904/1.5769 -> 1.1406 = 22.5 ms/step. KEPT (passes the 20 ms rule).
- bfp8 on the wire for to_out: 8-10 ms/step at 10 s, none at 6 s; with the cast timed it is slower. Dropped.
- FF up without SwiGLU (diagnostic): 4.6812 vs 4.0227 at 10 s = 33 ms/step; silu itself dominates, constants are
  already hoisted, so no bit-identical fix; #769's balanced ff1 pin (fp32 Dst off) already takes the cheaper exp.
- run 1 arms (all dropped): to_out LoFi 0.4, to_out pin 8.3, FF down LoFi 9.6, FF down pin 1.4, FF down LoFi + pin 11.9.

Left for follow-ups: device smoke + e2e rows (6 s, 10 s) + quality gate of the flag; zones for FF up's un-zoned
1.5 ms per call (compute.cpp of all_gather_minimal_matmul_async, between the matmul block and swiglu_block); the
small step kernels (RMS norm) were not profiled here.
