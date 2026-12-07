# Decode batch buckets (agent "buckets", branch qwen4-ab)

Goal: one server that serves its full batch and gives one or a few active users near-B=1 decode speed. Before: every
served step replays the max_num_seqs trace (one user: 153 tok/s on a B=1 server, 84.8 on B=8, 74.1 on B=16, 47.4 on
B=32).

## What was built (`QWEN4_DECODE_BUCKETS`; served default `auto` = 1, 2, 4, 8, 16 below max_num_seqs; `none` = before)
- `QWEN4_DECODE_BUCKETS="1"` (comma list of sizes below max_num_seqs): `Qwen4Generator` builds one `DecodeStack` per
  bucket over the one `DeviceState` (SERVING.md 11 design). Shared: DeviceState (KV pool, GDN rows, QSA tails, decode
  rows), PleTable (`DecodeStack(ple_table=)`), prefill, and every weight of the same layout (`WC.share_uploads`).
- `QWEN4_BUCKET_XL=1` (default): stacks of B <= 8 are built with `QMK_GR_XL=1` (x_local GR W_down at every RB), the
  form the B=8 stack uses: they load the same ng16x weights (no second copy of the GR weights) and run the same W_down
  arithmetic. MK_DESIGN: XL alone at B=1 is speed-neutral (layer 122.9 vs 123.0 us) and gate-PASS.
- Only one stack is resident in L1; the others are parked (`park_l1` / `restore_l1`: same addresses, so traces and
  runtime args stay valid). Build: max stack, park, each smaller stack built and parked, max restored. Capture: each
  bucket in turn (smaller first), the max last (stays resident). L1 base for the prefill leak check is per resident
  stack. An assert checks that no L1 tensor belongs to two stacks.
- PLE ring (per-stack DRAM, layout depends on B) as a logical ring [9, max, 8192]: rows below the resident stack's B on
  the device, the rest on the host (`ring_host`; those slots are idle, so their rows are frozen exactly like idle
  device rows). Switch: read the logical ring and the step counter, park old, restore new, copy the step counter,
  write the rows. Admission into a slot past the resident stack (`_admit`) lands in the host rows.
- Row invariance (`QWEN4_BUCKET_INVARIANT=1`, default): every bucket stack computes each row bit-identically to the max
  stack, so batched == solo holds across buckets and a switch never changes tokens. bk_t3 found B=4 already bitwise
  equal to B=8 (AR schedule mcast vs rs, QSA cores 23 vs 59, tile rows: all row-invariant) but B=1 / B=2 not: (1) MoE
  experts dealt to reader groups by id (`QMK_XP_IDDEAL`) is on only for B > 1; (2) the GR / PLE glue at RB < 4 sums a
  row's lane groups by folding (gr_fold / plg_fold) where RB >= 4 sums each row in one lane group plane by plane. The
  B < 4 stacks are built with `QMK_XP_IDDEAL=1`, `QMK_GLUE_RB_MIN=4`, `QMK_TINY_MIN=4` (glue rows and tiny tile rows at
  least 4; tile rows must be >= glue rows). GDN split (4 at B=1) is row-invariant and stays.
- Host RAM: each Matvec stage kept its quantized host weights (`wq`, zero placeholders under the weight cache) and its
  setup input (LM head fp32 slices): ~11.6 GB per stack; served max 32 with 6 stacks was OOM-killed (p05t02 has ~76 GB
  free). `_free_host_copies()` drops them after each stack build (+ malloc_trim): B=8 + buckets 1, 2: 51.2 -> 13.6 GB.
- Switch policy: up at once; down after `QWEN4_BUCKET_HYST` (default 32) consecutive steps that fit a smaller bucket
  (meanwhile the resident stack runs, rows past the plugin's bucket idle). A down switch at a steady (no reload) step
  feeds the new stack's input stream from the device rows' sampled tokens. Up switch on admission rides on the
  prefill's own park / restore (`QWEN4_BUCKET_PREFILL_UP=1`, default): the larger stack is restored after the prefill.
  The down switch rides on it too (`QWEN4_BUCKET_PREFILL_DOWN=1`, default): a lone request runs B=1 from its first
  decode step (with only the hysteresis, served speed_b1 spent its first 32 steps on the B=8 stack: 142.6 tok/s).
- `generator_vllm`: declares `tt_supported_decode_batch_sizes = gen.buckets` once every trace is captured.
- tests/test_buckets.py: fixed bucket per bucket vs max; down switch with slot_remap and hysteresis at a steady step;
  up switch with a slot admitted while the small stack is resident; up switch riding on a real prefill; speed.
- tools/served_check.py `--extra-conc` (more concurrency levels in the speed check).

## Gates and measurements
(filled below as they run)

## Hours: estimated vs actual
