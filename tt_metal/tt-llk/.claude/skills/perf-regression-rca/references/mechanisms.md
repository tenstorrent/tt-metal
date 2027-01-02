# Mechanisms

Mechanisms that change LLK perf cycles without a change in work, or with a change that is not
where it looks. Each entry: where it shows, its **signature** in gate data and counters, and the
**test** that identifies it. The hardware explanation of each ID is on the internal pages
([internal.md](internal.md)); IDs match those pages.

| Symptom | Look first at |
|---|---|
| WH matmul / reduce, ±2–36 %, work counters equal | WH-LAYOUT |
| WH PACK_ISOLATE or L1_TO_L1 steps of ~1–10 cy/tile | WH-PACK-PHASE, WH-LAYOUT |
| BH INIT or KERNEL marker moves by a few to ~40 cycles, loop unchanged | BH-ZONE-EDGE |
| Same work per thread, a few cy/tile, both directions across configs | PHASE-OP-CUT, WH-PACK-PHASE |
| Unpack RISC-V end wait grows, issue rate unchanged | the Tensix side became the bottleneck: PHASE-OP-CUT, a data or address change |
| Every isolate the same or faster, `L1_TO_L1` slower; unpack faster | the threads meet at a new phase: PHASE-OP-CUT |
| One op moves; the PR claims a gain with runtime arguments; the test passes literals | BINDING |
| Test arguments changed in the PR | crossed arms first (SKILL step 5) |

## WH-LAYOUT: code position on Wormhole (internal IDs WH-1, WH-2, WH-3, WH-P)

- **Shows in:** perf_math_matmul, perf_matmul, perf_reduce most; MATH_ISOLATE and L1_TO_L1.
  A 16-byte shift with no work change moves values by up to ±17 % (L1_TO_L1) and ±36 %
  (MATH_ISOLATE); one NOP outside a pack loop moved it 9,070 → 9,317 cycles.
- **Signature:** Tensix work counters equal on both sides; the move changes with a relative code
  shift inside the loop, and also with a start delay of a few cycles in another thread.
- **Test:** work counters (tools.md) equal + the move tracks code position in a NOP sweep. A
  card arm with the TRISC branch predictors off separates the predictor-driven part.
- **Consequence:** no cycle-only rule is placement-immune on Wormhole; decide with work counts.

## WH-PACK-PHASE: packer rhythm on Wormhole (internal IDs WH-5, WH-9)

- **Shows in:** PACK_ISOLATE and L1_TO_L1, ~1–10 cy/tile steps, either sign.
- **Signature:** counters `PACKER_DEST_READ_1/2/3` request cycles rise above the grant count
  (fast 32,775 / 32,778 / 32,780 against slow 35,842 / 37,877 / 42,989 in one repro).
- **Test:** a `STALLWAIT(STALL_PACK, PACK)` every N tiles resyncs the packers and removes it. It
  is a proof, not a fix (+2–57 % cost).

## WH-CARRIED-STATE: state left by the previous kernel (internal IDs WH-7, WH-8, WH-10)

- Fixed in infra (#60314). Suspect it again only if a PR changes kernel launch order or BRISC
  start-up. **Signature:** the same ELF gives two levels depending on the test that ran before it.

## HARNESS-TRAFFIC (internal IDs X-1, X-2, X-3)

- Host or BRISC polls, or profiler stores, inside the timed window. Fixed in infra. Suspect it
  when a PR touches `helpers/`, the profiler or firmware.

## BH-ZONE-EDGE: profiler zone edges on Blackhole (internal IDs BH-1, BH-2)

- **Shows in:** INIT and KERNEL markers; INIT up to +13.5 %, KERNEL a few to ~40 cycles, with
  identical work.
- **Signature:** the move sits at zone open / close, not in the loop body. It follows when
  another thread's profiler accesses moved.
- **Test:** cycle trace of the zone edges in the Blackhole simulator.

## BH-L1-ACC: L1 accumulate rates on Blackhole (internal ID BH-3)

- pack with L1 accumulate locks into one of two rates (~30 % apart). Reduced by #60894.

## PHASE-OP-CUT: another thread's instruction cuts a running FPU op (#61665, Blackhole)

- **What:** pack's `ZEROACC` (the DEST clear in `_llk_pack_dest_section_done_`) reaches the FPU
  while math runs an `MVMUL` MOP. Issued between ops it costs nothing; issued at the start of an
  op it cuts the op, which restarts 3 cycles later. Once per tile.
- **Signature:** same instructions on all threads; Tensix tile period up ~2.5 cy/tile; the unpack
  RISC-V end wait grows (41 → 346 cycles); rows of the same module move in both directions.
- **What moves the phase:** anything that changes when pack reaches `dest_section_done` relative
  to the math MOP: the unpacker running ahead (new L1 addresses or strides), issue timing of new
  code.
- **Test:** count cut FPU ops in the simulator trace (0 of 23 against 23 of 23 tiles). Causal arm:
  math clears DEST (`_llk_math_clear_dest_section_`, pack `clear_dest=false`): the base-to-head
  delta falls from +215 to +22, but both arms get ~540 cycles slower, so it is a proof, not a fix.
- **Public write-up:** the #61665 comment (issuecomment-7362347651).
- **Also seen:** #68413 (test change, Blackhole matmul 2x2x1 LoFi Bfp8_b): unpack -7.26, math
  -1.77, pack +0.02 cy/tile in the isolates, `L1_TO_L1` +0.70 cy/tile. Mechanism not proven.

## BINDING: the test folds what production passes at runtime

- **What:** the perf test calls an LLK function with literal arguments, so the compiler folds
  the address and loop constants; production passes the same arguments at runtime. A change
  that cuts instruction issue (replay, fewer RISC-V instructions per Tensix instruction) helps
  the runtime binding, where issue is the limit, and can add cycles to the folded binding, where
  the Tensix unit is the limit and the change adds slots.
- **Signature:** only the changed op moves; the slowdown scales with the added slots per group
  over the body length; rows that stay issue-bound in the test (for example 32-bit Dest) get
  faster.
- **Test:** measure the op with the arguments read through a `volatile` (runtime binding) on base
  and head. Count the added Tensix instructions per group in the disassembly.
- **Seen in:** #62767 (Wormhole topk merge replay: fused +13.5 %, stable +3 to +6 %, Float32 with
  32-bit Dest -4 to -6 % in the test; -17 to -52 % with runtime arguments, from the PR).
- **Verdict:** MORE-WORK in the test binding; justified by runtime-binding numbers. Ask for a
  perf variant with runtime arguments, so the gate measures the production binding.
