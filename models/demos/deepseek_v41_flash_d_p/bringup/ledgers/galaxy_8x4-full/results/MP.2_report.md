# MP.2: mhc_post's tail (MHC_POST_TAIL v2 / v1)

Verdict at the probe: **pays** (`results/probes/MP.2.json`). Bytes: identical (meant to be, and measured: every
output of the op at 10 shapes x 3 repeats; 0 of 21 layers differ in the model probe). The stats order is unchanged.

## What changed

Fork option `tail_v2` on `ttnn.bringup.ds41.mhc_post` (needs fast, v2, norm_weight), and `roots_beyond` (needs
tail_v2). Model setting `MHC_POST_TAIL` (v2 default, v1 = PM.1's program), read per call in `tt/mhc.tail_kwargs`;
`roots_beyond` only outside a gather-hide region.

1. **Mix**: each column's y collapse runs in the mix's own DEST window. After both halves, the pre-block tile goes
   over DEST 0 and ymix runs on the fp32 X' rounded on the SFPU the way the packer rounds (nearest, ties away). The
   old second window re-read the packed bf16 X' tiles (5 unpacks a column).
2. **Placement**: the units split over the cores in reverse grid order. The last blocks then sit on the cores whose
   reads land last.
3. **Partials**: with one rooted row a root, each partial goes into its root's L1 (cb_part page b), then sets the
   root's flag word b. The root clears its flags at start and then arms its units' cores (semaphore). The root sums
   the partials in block order as they land, in groups of up to 8 / 7 a DEST window. The old path read all 27 from
   DRAM after the last one landed, then summed them one at a time.
4. **rstd**: the root's SFPU writes the row's rstd as the units' rstd tile, and the reader sends its first 1 KB. The
   units no longer lay out 256 words each. The hc transpose moved to a second window, after the rstd went out.
5. **Roots**: with roots_beyond, the roots sit on the free cores of column 11 (past the cap; no matmul). The ffn call
   gets all 8 roots there. The attn call has 6 free cores (4 are feed ports) for 8 rows, so its roots stay on unit
   cores.

## Probe: op level

Setup: 8x4, FABRIC_2D_TORUS_XY, device profiler, slowest chip, median of 6 calls, all variants in one open. Test:
`tests/perf/test_mp2_mhc_post_tail_probe.py`.

| shape | call | v1 (us) | v2 (us) | v2 without roots_beyond (us) |
|---|---|---|---|---|
| [256, 5120] (packed 8192) | ffn | 156.1 | 137.1 (-18.9) | 138.5 |
| [256, 5120] | attn + feed | 209.6 | 198.2 (-11.4) | 198.6 |
| [160, 5120] (5120 chunk) | ffn | 101.7 | 94.2 (-7.5) | 94.5 |
| [160, 5120] | attn + feed | 137.0 | 126.0 (-11.1) | 125.9 |

Every output had 0 differing elements against v1: X', stats, hc, y, feed.

Latest unit partial end by NoC row, [256] ffn, v1 -> v2:

| row y | v1 (us) | v2 (us) |
|---|---|---|
| 2 | 129.3 | 117.5 |
| 3 | 130.3 | 126.6 |
| 4 | 118.8 | 122.2 |
| 11 | 77.2 | 71.3 |

The late rows stay late after the reversed order, so the lateness is positional (DS41-509).

## Probe: model level

Setup: the held layers 0-20 (DECODER_SKIP=decode), the gate's walls env, one load, 6 seeded rounds, steady. Test:
`tests/perf/test_mp2_model_probe.py`, HS.3's framework.

| cell | sync wall v1 -> v2 (ms) | device-clock end v1 -> v2 (ms) |
|---|---|---|
| 4x2k @ 131072 | 90.69 -> 89.92 (-0.77) | 88.95 -> 88.26 |
| 8x1k @ 1024000 | 121.89 -> 120.31 (-1.57) | 119.11 -> 117.79 |
| single @ 131072 | 88.57 -> 87.81 (-0.76) | 86.63 -> 85.86 |

In every cell: 0 of 21 layers differ, 0 builds after warm-up, and the stress chunks were equal.

## Owner rules

- **Matmul cap**: matmul runs on the unit cores only, at most 110. The roots past the cap run the sum, the rstd and
  the Sinkhorn, with no matmul. Ports unchanged.
- **Native op**: no Python-built program was added; the change is in the native C++ op.
- **Serving**: no per-chunk value is touched. tail_v2 and roots_beyond are op attributes fixed per call kind, so the
  same programs serve every chunk (0 builds).
- **MoE and contract**: no MoE change; the contract is unchanged.
- **Device opens**: 1 own open (the op probe needs the profiler at the open). The resident restarted twice after the
  builds.

## What is left

- The attn call still ends with the feed's sends (DS41-355).
- The late NoC rows' second unit's mix is still on the critical path: ~2 units of compute after their data lands.
  The y fusion trimmed it.
- A row-aware unit count (fewer units on rows y 2-4) is the next lever; it would be a measured table per box.
