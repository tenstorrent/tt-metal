# AB speed: B=1 decode latency (speed agent, worktree wt/speed)

Goal: traced B=1 decode step toward DRAM util 0.4 at 32K (~4.9 ms/step; A release 6.034 ms at 4K, 6.476 at 32K),
B=8/32 not slower. Gains count only as traced 40 layers + head step times (single-layer marks overstated ~8x once).

## 1. rpb 4 at B <= 8 (32 matvec readers per chip instead of 24)
Switch (be0621b3464, opt-in): QMK_RPB=4 sets the builder's default rpb (decode stack builders), moves the AR lanes to
(6,8);(6,9), the weight cache probe captures GR at B 1 / 8 only (B 16 needs 32 glue cores, rpb 4 leaves 29), and the
decode stack refuses a cache built at another rpb, B > 8, or QMK_MV_OUT_ALIGN off (needed at rpb 4: fa830f81800).
rpb 4 cache: /home/ubuntu/bringup/cache/qwen4_weights_v1_rpb4 (`weight_cache build --rpb 4 --variants 1,8`).
Prediction: -7.4 us/layer in-program at B=1 -> ~-0.3 ms/step [marks]; traced may be several times smaller.
Fixes found on the way (no effect at rpb 3): the cache's expert capture put its top-k core at (3,0), inside the rpb 4
reader rectangles (f18221cfe13); layer 1's PLE program needs 32 + 4 free cores, rpb 4 leaves 27: at rpb 4 it takes 16
glue workers (unused by the default sfpu glue) (866b4a2fcd4). rpb 4 cache build: 221 s, 41 x ~0.93 GB.

rpb 3 baselines, same session (rpb4_traced, snapshot f18221cfe13, 12-07 11:55-12:12Z, o1_refresh flags; logs
/home/ubuntu/bringup/speed/rpb4_traced/): B=1 4K 6039 / 6045 us/step, B=1 32000 6481, B=8 4K (distinct) 12367; all
PASS (pcc 0.964-0.966). A's o1_final: 6034 / 6476 / 12362.

Status: PARKED (lead, 12-07 ~13:50Z), traced rpb 4 number NOT measured. Why: board time is the bottleneck, and the
1-user speed now comes from decode buckets (B=1 gets its own stack). Served releases run one weight copy per server, so
rpb 4 would only apply to servers with max_num_seqs <= 8. The CI release runs max_num_seqs 16/32, so it would use rpb 3.
Known: the switch builds; the rpb 4 cache is built (/home/ubuntu/bringup/cache/qwen4_weights_v1_rpb4, 38 GB, built at
f18221cfe13 code); the stack runs past the cache / GR / AR checks up to the PLE program, which 866b4a2fcd4 fixes (not
yet run on device). To resume: `tools/rpb_traced.sh <out> "rpb4:1:4096 rpb3:1:4096 rpb4:8:4096 rpb4:1:32000"` (~20 min of
board), then tie gates at B 1/8 with QMK_MV_OUT_ALIGN=1. Gain bound [marks]: -7.4 us/layer in-program, ~-0.3 ms/step;
traced may be several times smaller. Matvec fix 1b (i) depends on the same per-server rpb and is parked with it.
Hours: est 1.5 agent-h to the traced number; actual ~1.2 agent-h (two device-placement fixes), ~21 min of board (rpb 3
baselines only), ~2.5 h waiting for the lock.

## 2. Served prefill vs the chunked-prefill budget (--max-num-batched-tokens)
Tool: tools/prefill_budget.{py,sh}. Jobs pfb_8192 (+ served_check), pfb_2048, pfb_4096; max_num_seqs 16, max_model_len
172032; est ~45 min of board in total.
