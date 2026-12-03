# Compute fusion — per-phase device-zone micro-benchmark

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=Arch.WORMHOLE_B0  cores=1  placement=single-core sharded-L1  num-tiles=32  kernel-iters=16  metric=median ns per phase (per launch)

Each phase is one `eltwise_chain` / `reduce` call. A compute zone records on all three TRISCs; `wall` is the slowest engine (they pipeline). `Σ wall` sums the variant's phases = the serial cost the whole-kernel number reflects.

| Scenario | Variant | Phase | unpack ns | math ns | pack ns | wall ns |
|---|---|---|---:|---:|---:|---:|
| sfpu_chain | fused | CF_FUSED | 58857 | 61688 | 61713 | 61713 |
| sfpu_chain | unfused | CF_SQRT | 26852 | 30625 | 30442 | 30625 |
| sfpu_chain | unfused | CF_ADD | 13313 | 10146 | 10646 | 13313 |
| sfpu_chain | unfused | CF_EXP | 20725 | 22991 | 22661 | 22991 |
| sfpu_chain | unfused | **Σ wall** | | | | **66929** |
| fpu_sfpu | dstreuse | CF_FUSED | 34998 | 36160 | 36174 | 36174 |
| fpu_sfpu | sfpu | CF_FUSED | 55387 | 57954 | 57976 | 57976 |
| fpu_sfpu | unfused | CF_SQRT | 26857 | 30663 | 29802 | 30663 |
| fpu_sfpu | unfused | CF_MUL | 6608 | 3196 | 4054 | 6608 |
| fpu_sfpu | unfused | **Σ wall** | | | | **37271** |
| reduce_recip | fused | CF_FUSED | 4582 | 6922 | 6947 | 6947 |
| reduce_recip | unfused | CF_REDUCE | 4581 | 4285 | 6784 | 6784 |
| reduce_recip | unfused | CF_RECIP | 722 | 2775 | 291 | 2775 |
| reduce_recip | unfused | **Σ wall** | | | | **9559** |

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

arch=Blackhole p150b, compute grid 11x10 = 110 Tensix cores  AICLK=1350 MHz  cores=1  placement=single-core sharded-L1  num-tiles=32  block=1  kernel-iters=16  metric=median ns per phase (per launch)

| Scenario | Variant | Phase | unpack ns | math ns | pack ns | wall ns |
|---|---|---|---:|---:|---:|---:|
| sfpu_chain | fused | CF_FUSED | 42632 | 44599 | 44601 | 44601 |
| sfpu_chain | unfused | CF_SQRT | 20911 | 24816 | 24438 | 24816 |
| sfpu_chain | unfused | CF_ADD | 9946 | 6404 | 6990 | 9946 |
| sfpu_chain | unfused | CF_EXP | 12561 | 14434 | 14230 | 14434 |
| sfpu_chain | unfused | **Σ wall** | | | | **49196** |
| fpu_sfpu | dstreuse | CF_FUSED | 28254 | 29210 | 29214 | 29214 |
| fpu_sfpu | sfpu | CF_FUSED | 41540 | 43401 | 43406 | 43406 |
| fpu_sfpu | unfused | CF_SQRT | 20912 | 24766 | 24067 | 24766 |
| fpu_sfpu | unfused | CF_MUL | 5854 | 2327 | 3031 | 5854 |
| fpu_sfpu | unfused | **Σ wall** | | | | **30620** |
| fpu_chain | dstreuse | CF_FUSED | 4859 | 5061 | 5067 | 5067 |
| fpu_chain | unfused | CF_ADD | 1106 | 1343 | 1346 | 1346 |
| fpu_chain | unfused | CF_MUL | 2200 | 2295 | 2293 | 2295 |
| fpu_chain | unfused | **Σ wall** | | | | **3641** |
| reduce_recip | fused | CF_FUSED | 961 | 1552 | 1555 | 1555 |
| reduce_recip | unfused | CF_REDUCE | 956 | 1047 | 296 | 1047 |
| reduce_recip | unfused | CF_RECIP | 407 | 573 | 1327 | 1327 |
| reduce_recip | unfused | **Σ wall** | | | | **2375** |

- Same attribution as WH B0 n150: the round-tripped phases (`sfpu_chain` CF_ADD, `fpu_sfpu` CF_MUL) are
  unpack-bound; the SFPU multiply costs ~14k ns more `math` than the dest-reuse FPU multiply (43401 vs 29210).
- The fused FPU → FPU chain costs 158 ns per tile against 42 + 72 = 114 ns per tile for the two passes: the
  DEST→SrcA move and DEST face clear the dest-reuse multiply runs on each face outweigh the scratch-CB unpack it
  replaces once a call covers more than ~2–4 tiles (see README "Work per call").
