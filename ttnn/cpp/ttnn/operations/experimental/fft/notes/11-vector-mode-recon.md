# Phase 2e reconnaissance — SFPU VectorMode / single-face operation

## What the mentor was pointing at

> "each op should cover the lanes that exist, not a 1024-wide tile"

This is the `VectorMode` enum in `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_defs.h`:

```cpp
enum class VectorMode : std::uint8_t {
    None      = 0,
    R         = 1,   // Face0 + Face1 (upper half, 512 elements)
    C         = 2,   // Face0 + Face2 (left half, 512 elements)
    RC        = 4,   // All 4 faces (full tile, 1024 elements) — DEFAULT
    RC_custom = 6,
};
```

The SFPU iterates once per face under control of
`_llk_math_eltwise_sfpu_apply_vector_mode_` in
`tt_llk_quasar/llk_lib/llk_math_eltwise_sfpu_common.h:85`.

## Impact for our FFT

For our in-tile radix-4 at any stride S ∈ {1, 4, 16, 64, 256}:
each tile has exactly **256 valid butterflies = 1 face**.  The
upper 768 slots the SFPU computes under `VectorMode::RC` are wasted
work the reader never gathers.

| Mode        | Faces iterated | Elements/op | SFPU cost per op  |
|-------------|----------------|-------------|-------------------|
| `RC` (now)  | 4              | 1024        | 1x (baseline)     |
| `R` or `C`  | 2              | 512         | ~0.5x             |
| single-face | 1              | 256         | **~0.25x**        |

Single-face mode = **4x per-op SFPU speedup**, AND it eliminates the
need for the 4-tile batching trick in our Phase 2e design.

## Access routes

**Public binary APIs are hardcoded to RC**: `add_binary_tile`,
`sub_binary_tile`, `mul_binary_tile` in
`tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h` all pass
`VectorMode::RC` with no parameter to override.

Three routes to exploit sub-tile vector modes:

### Route A (cheapest — R/C = 2 faces, 2x speedup)
Call the lower-level `SFPU_BINARY_CALL` macro directly from our FFT
compute kernel with `VectorMode::R` or `VectorMode::C` instead of
`RC`.  No LLK changes.  Gets us to 50% SFPU efficiency (vs 25% today
at per-tile r4).

### Route B (custom single-face primitive — 4x speedup)
Write FFT-specific `add_binary_tile_sf`, `sub_binary_tile_sf`,
`mul_binary_tile_sf` helpers that call the SFPU with the right
iteration count (1 face, not 8).  Lives in an `fft_sfpu_helpers.h`
header inside our op folder; doesn't touch public API.  Risks: need
to validate the face-count math, confirm DST indexing semantics
match (the underlying call should increment dst face addr the same
way, just fewer times).

### Route C (upstream tt-llk work)
Add vector_mode parameter to public `add/sub/mul_binary_tile`.
Right thing to do long-term but out of scope here.

## Other finding: fp32 DST capacity

Comment in `eltwise_binary_sfpu.h:28-30`:
> A maximum of 4 tiles from each operand can be loaded into DST at
> once, for a total of 8 tiles, when using 16 bit formats. This gets
> reduced to 2 tiles from each operand for 32 bit formats.

In fp32 (what we use), **DST holds 4 tiles total** (2 per operand).
Our current kernel uses only slots 0 and 1 (DST indices 0 for A, 1
for B, 0 for output).  **We have 2 more DST slots unused.**

Could use those to hold additional butterfly intermediates and cut
CB push/pop overhead for cmul's internal operations, but need to
reason carefully about the operand A/B distinction (2 each).

## Recommendation

**Before finishing Phase 2e factory**, prototype Route A (R/C mode)
in a tiny test: replace one RC-mode SFPU call in the current r2
`spl_compute.cpp` with an R-mode call, measure.  If we see ~2x
per-op speedup, that's strong evidence to:

  1. Redo Phase 2e compute kernel to use per-tile r4 with R-mode
     SFPU calls (eliminates the 4-tile batching complexity entirely,
     and wins on SFPU throughput too)
  2. Apply R-mode to existing r2 kernel as an orthogonal optimization

Route B would be a follow-up if R-mode works and we want the full
4x.  Route C is community work for later.

## Cost to verify (reconnaissance test)

~1-2 hour kernel modification + one WH build + one perf run.  Tiny
scope, big information value.  Should happen BEFORE either (a)
continuing Phase 2e as currently designed, or (b) committing to any
of the AI-analysis items.
