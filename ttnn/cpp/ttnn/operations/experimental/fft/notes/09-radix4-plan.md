# Phase 2e — Radix-4 butterflies in the 1D Stockham

Status: **LANDED (N=4096, forward complex FFT, 4-tile batched)**.
See notes/12-phase2e-r4-landed.md for the shipped summary.
See notes/10-radix4-mentor-checkin.md for the mid-course correction.
See notes/11-vector-mode-recon.md for the sub-tile SFPU null result
that forced the "it's the reader, not the SFPU" pivot.

## Measured (Wormhole, cryo-EM 4096², B=1, 30 iters)

| Workload                         | r2 baseline  | r4 (shipped) | Speedup |
|----------------------------------|--------------|--------------|---------|
| 1D complex FFT N=4096 (naive 2D) | 11.84 ns/pt  | 7.72 ns/pt   | **1.53×** |
| 2D rfft (cryo-EM frame, ms)      | 103.59 ms    | 86.32 ms     | **1.20×** |
| 2D rfft (cryo-EM, ns/pt)         | 6.17         | 5.15         | 1.20×   |

Plan predicted "~1.33× on 1D, cascades to 2D" — actual per-SPL(N=4096)
speedup is **1.53×**, because the real mechanism wasn't the one in the
original plan (see below).  The 2D rfft only sees 1.20× because the
rfft **row pass** goes through its own factory (not SPL dispatch), so
r4 only applies to the column pass today.

## What the shipped mechanism actually is

Original plan: radix-4 halves stage count ⇒ halves DMA + sync overhead
⇒ ~1.33× speedup.

Actual shipped kernel: **4-tile batched r4** — one compute call per
in-tile stage (not per tile).  Reader scatters 4 tiles' worth of
data into X0..X3 CBs in one go, SFPU processes 1024 element-butterflies
per call at 100% utilization, reader gathers back.

| Metric                   | r2 (shipped)         | r4 (shipped, 4-tile batched) | Ratio |
|--------------------------|----------------------|------------------------------|-------|
| In-tile stages per row   | 10                   | 5                            | 0.50× |
| In-tile compute calls    | 40 (10 × 4 tiles)    | 5 (batched)                  | 0.125× |
| In-tile SFPU util/call   | 50% (EVEN/ODD)       | 100% (X0..X3 fully packed)   | 2.0× |
| Scatter+gather DMA calls | ~4100 + 2 scalar     | ~2720 + 1 scalar             | 0.67× |
| Observed per-SPL speedup | —                    | —                            | **1.53×** |

So the actual win is **DMA call count** (reader bound), not SFPU
throughput (compute is always idle waiting for reader).  The
sub-tile SFPU recon in notes/11 proved compute isn't the bottleneck
by giving 2× per-op SFPU speedup with 0% end-to-end gain.

## Why

With Phase 2c-2 we're at **12.68 ns/pt** at N=4096 and **13.27 ns/pt**
at N=8192 for 1D rfft, which cascades through the Phase 2d composition
to **6.17 ns/pt** for 2D rfft at cryo-EM 4096x4096.

Radix-4 is mentor item #2. Expected cascade:

| Workload               | Today      | w/ radix-4 (est) |
|------------------------|------------|------------------|
| 1D rfft N=4096         | 12.68      | ~9.5 ns/pt       |
| 1D rfft N=8192         | 13.27      | ~10  ns/pt       |
| 2D rfft 4096x4096      | 6.17       | ~4.6 ns/pt       |
| Cryo-EM frame (ms)     | 103.5      | ~77              |

Net: ~1.33x on 1D, cascades 1:1 to 2D through the Phase 2d composition.

## Honest cost accounting (why the standard radix-4 analysis doesn't apply directly)

Standard radix-4 saves ~25% of complex multiplies vs radix-2. But in
**our** kernel the SFPU math is small relative to the per-stage orchestration:

**SFPU ops per output (current spl_compute.cpp):**

| Radix | per butterfly                      | outs | ops/out |
|-------|-------------------------------------|------|---------|
| 2     | 1 cmul (8 push) + 4 add/sub (4 push) = 12 push | 2    | **6**   |
| 4     | 3 cmul (24 push) + 8 add/sub (8 push) = 32 push | 4    | **8**   |

If SFPU were the bottleneck, radix-4 would be 1.33x *slower*, not faster.

**Where the actual win is — per-stage overhead:**

Each in-tile stage iteration pays for:
- 2 twiddle tile loads from DRAM (~200 ns each)
- 4 scatter DMAs (tile-sized, ~400-800 ns)
- 4 gather DMAs (~400-800 ns)
- Reader<->compute sync: 10 reserve/push on the reader side, 10 wait/pop on compute, per butterfly

Radix-4 **halves the stage count** => halves all of the above.
That's the whole game.

## Design

### In-tile radix-4 butterfly (SFPU vectorized within a tile)

Each in-tile stage currently groups 512 radix-2 butterflies per tile.
Radix-4 groups 256 radix-4 butterflies per tile.

For stride `s`, group size `g = 4s`, the butterfly over indices
`(lo, lo+s, lo+2s, lo+3s)` with precomputed twiddles `(1, w, w^2, w^3)`:

```
x0 = X[lo]
x1 = X[lo +  s] * w
x2 = X[lo + 2s] * w^2
x3 = X[lo + 3s] * w^3

y0 = x0 +    x1 + x2 +    x3
y1 = x0 - j*x1 - x2 + j*x3
y2 = x0 -    x1 + x2 -    x3
y3 = x0 + j*x1 - x2 - j*x3
```

Multiplying by `-j`: `(a + bi) * -j = b - ai`.
So `-j*x1 = x1.i - x1.r * j` (swap + negate on real).
This means we can compute `y1, y3` without additional complex multiplies —
just add/sub on the twiddled `x1,x2,x3` with real/imag swizzling.

### Twiddle layout change

Currently reader loads **1 twiddle tile** per in-tile stage.
Radix-4 needs **3 twiddle tiles** per in-tile stage (w, w^2, w^3), but at
half the stage count:
- radix-2: 10 stages × 1 tw = 10 twiddle-tile DMAs per batch
- radix-4: 5 stages × 3 tw = 15 twiddle-tile DMAs per batch

That's 1.5x more twiddle DMA volume — eats some of the savings.
**Mitigation**: pre-store all stage twiddles in one contiguous DRAM
buffer and issue one larger DMA per stage (covers w, w^2, w^3 back-to-back).

### CB pressure

Current CBs: EVEN_R/I, ODD_R/I, OUT0_R/I, OUT1_R/I, TW_R/I, TW_ODD_R/I.

Radix-4 needs: X0_R/I, X1_R/I, X2_R/I, X3_R/I, W1_R/I, W2_R/I, W3_R/I,
Y0_R/I, Y1_R/I, Y2_R/I, Y3_R/I, plus scratch for the 3 cmuls.

That's ~24 CBs. Current spl_program_spec declares ~16. Room is tight
but not blocked (we have the fp32 L1 budget at ~1MB per core).

### Cross-tile radix-4

For N=4096 (NUM_TILES=4), today's 2 radix-2 cross-tile stages become
**1 radix-4 cross-tile stage**: one quad-butterfly over all 4 tiles.

For N=8192 (NUM_TILES=8), today's 3 radix-2 cross-tile stages become
**1.5 radix-4 stages** — doesn't divide evenly. Options:
  (a) one radix-4 stage + one radix-2 stage (hybrid), or
  (b) radix-8 cross-tile (one stage, 7 cmuls, consumes all 8 tiles)

Lean (b) for N=8192 if we're building radix-8 anyway.

### Odd log2(N) handling

For N=8192 (LOG2_N=13), in-tile portion is 10 stages — still even,
good. For future power-of-2 N where total is odd, add one radix-2
cleanup at the end. Not a concern for current targets.

## Implementation plan (staged, so each phase is testable)

**Phase 2e-1**: In-tile radix-4 only; keep cross-tile as radix-2.
  - New compute kernel `spl_compute_r4.cpp`
  - Modified reader with radix-4 scatter in in-tile path, radix-2 in cross-tile
  - Host twiddle layout: generate (w, w^2, w^3) triples for radix-4 stages
  - Factory selects r4 path when `LOG2_N` even and some flag set
  - **Correctness gate**: identical rel_err to radix-2 (~1.8e-7)
  - **Perf gate**: >= 1.15x speedup, else investigate before proceeding

**Phase 2e-2**: Cross-tile radix-4.
  - Extend reader + compute for radix-4 cross-tile
  - Target N=4096: goes from 2 cross-tile stages to 1
  - **Perf gate**: additional >= 1.05x on top of 2e-1

**Phase 2e-3** (optional): Radix-8 cross-tile for N=8192.
  - 1 radix-8 stage replaces 3 radix-2 or 1.5 radix-4 stages.

**Phase 2e-4** (fallback if 2e-1 disappoints): Revert and instead pursue
  SFPU micro-optimizations in the existing radix-2 kernel:
  - Fuse cmul + butterfly add/sub into fewer DST register sessions
  - Pack multiple butterflies per tile_regs_acquire/release cycle
  - Reduce CB push/pop overhead by batching tiles

## Risks

1. **Twiddle generation code**: `fft_inner_host.hpp` and the twiddle
   emitters need a new layout generator. Risk of mis-ordering w, w^2, w^3.

2. **CB slot count**: ~24 CBs for radix-4 vs ~16 for radix-2 — need to
   confirm fits in slot budget for Metal 2.0.

3. **Debug complexity**: more state in the pipeline. Mitigation: build
   a small standalone radix-4 unit test (N=16 or 64) first with hand-
   checked twiddles before scaling up.

4. **Readback perf regression** if twiddle DMA volume (1.5x more tiles)
   isn't masked by reduced stage count.

## Estimated effort

- 2e-1 (in-tile only): 2-3 build+test cycles on WH
- 2e-2 (cross-tile): 1-2 more cycles
- Total: ~1 day of WH iteration if nothing surprises us.

## Revised cost analysis (after deep-dive during Phase 2e implementation)

Original estimate: **1.3x speedup from halved stage count**.

Upon closer inspection of the per-tile model (where each compute call
processes one tile's data via SFPU vectorization):

| Metric                      | r2 (current)     | r4 per-tile       |
|-----------------------------|------------------|-------------------|
| In-tile element-butterflies | 20,480           | 5,120             |
| In-tile compute calls       | 40  (10 st × 4 tiles) | 20 (5 st × 4 tiles) |
| SFPU work per element-bfly  | 3 ops (1 cmul + 2 add/sub) | 12 ops (4 cmul + 8 add/sub) |
| **Total SFPU ops**          | **61,440**       | **61,440**  (identical) |
| Per-tile SFPU utilization   | 50% (EVEN/ODD half-filled) | 25% (X0..X3 quarter-filled) |
| DMA stage-call overhead     | 40 iters         | 20 iters (halved)  |

**Insight**: the halved stage count halves DMA + reader<->compute sync
only.  SFPU work is identical.  So the realistic speedup is bounded by
how much of r2's runtime is DMA/sync vs SFPU.

A 4-tile batched version (one r4 call processes ALL 4 tiles at once)
would get 100% SFPU util and cut call count to 5 (in-tile) + 1
(cross-tile) = 6 per batch row — a 7x reduction in dispatch overhead
vs r2's 44.

**Revised strategy**:
  - Phase 2e-1a: land per-tile r4 for N=4096 first (simpler reader).
  - Measure vs r2.
  - If gain < 1.2x: either batch 4 tiles (much more complex reader) OR
    revert and pursue SFPU microopts on r2 instead.

## Open questions before coding

1. Does the `DataflowBuffer` CB count budget allow ~24 CBs? Need to check
   `spl_program_spec.hpp` and the Metal 2.0 CB enumerator.

2. Do we build radix-4 as a new kernel path (`single_pass_large_r4_factory.cpp`)
   or extend the existing `single_pass_large_stockham_factory.cpp` with a
   `use_radix4` branch? Lean **new factory** to avoid destabilizing
   the proven radix-2 path while testing.

3. For the rfft variant (Phase 2c kernels), does radix-4 benefit flow
   through automatically, or do we need a parallel `spl_rfft_compute_r4.cpp`?
   The rfft shares the first LOG2_N-1 stages with cfft, so YES it should
   benefit — but needs a parallel kernel file since the SFPU unscramble
   layer is bolted on at the end.
