# IS.1 (perf, WD.1 pick 2): the ring indexer score's head sum on the FPU (INDEXER_HEAD_REDUCE)

Result: **the FPU head sum is slower than the old path at every shape. The pick does not pay at op level, so it stops
here** (overseer OV-126). The code stays in the tree behind the call-time switch `INDEXER_HEAD_REDUCE` (fpu = the
change, sfpu = the path before). The owner decides whether it stays or goes.

## Op-level numbers (tests/perf/test_is1_score_probe.py, held 8x4 model, model dtypes / configs, random data)

ms a call (4 calls between syncs, median of 3). The ranges are spreads across repeated runs.

| form / history | sfpu k32 (old) | fpu k32 (new) | delta a call | delta a chunk (3 calls) |
|---|---|---|---|---|
| single 131072 | 1.115-1.153 | 1.240-1.279 | +0.09..+0.16 | +0.3..+0.5 |
| ranges 131072 | 1.486-1.526 | 1.551-1.582 | +0.03..+0.10 | |
| owned 131072 | 1.210-1.211 | 1.264-1.306 | +0.05..+0.10 | |
| lanes 131072 (glued, DYNAMIC=off) | 1.42 | 1.40 | -0.02 | |
| single 1024000 | 8.805-8.807 | 10.80-10.83 | +2.0 | +6 |
| ranges 1024000 | 10.24-10.56 | 11.67-11.72 | +1.1..+1.5 | |
| owned 1024000 | 8.814-8.843 | 10.51-10.54 | +1.7 | |
| lanes 1024000 | 10.53 | 11.51 | +0.98 | |

Expected (written before the change): -1.0..-1.6 ms a chunk at 131k and -6..-9 at 1M. Measured: +0.3..+0.5 at 131k
and +3.4..+6 at 1M. Full table, including k_chunk 64 / 128 / 256: known_issues_detail.md, section "The ring indexer
score's head sum as an FPU matmul is slower than its eltwise MAC" (DS41-508).

Accuracy (probe): fpu rel L2 4.5-4.7e-3 vs sfpu 4.7-4.8e-3 (one bf16 rounding is 1.7e-3). Top-512 overlap: fpu
0.989-0.993, sfpu 0.991-0.994, the bf16-rounded reference 0.990-0.994. Both paths are deterministic. Bytes are not
identical (this was stated up front): |fpu - sfpu| rel 2.7e-3.

## Why the FPU path is slower

1. The premise was wrong: the old path never used the SFPU. Its gate multiply is an FPU eltwise MAC (bcast-col
   ELWMUL into DEST, `indexer_mul_custom` / `_llk_math_bcast_cols_reuse_custom_`). So moving to the FPU had no
   per-element SFPU work to remove.
2. The head sum has no dense matmul form. score[t, k] = sum_h w[t, h] * relu(q[t, h] . k[k]). The token t indexes
   both operands, so it is a batch index, not a contraction index. The only matmul form is
   sum_h diag(w[:, h]) @ relu(q_h k^T): 32 full tile matmuls per 32 x 32 score tile, and 31/32 of their MACs multiply
   zeros. That costs about 1.4 us a score tile more than 32 eltwise MACs (about 2k cycles).
3. Packing relu(q.k) as bf16 instead of fp32 halves the bytes of the intermediate tiles but saved almost nothing. So
   pack / unpack bandwidth of those tiles does not bound the op.

## What actually bounds the op

- At its default (Q_CHUNK 32 by DS41-117, K_CHUNK 32), a score tile costs about 19.5k cycles: 1.09 ms over ~75 tiles
  a core. The QK matmul's HiFi2 work (128 tile matmuls) is about 4.1k of that.
- Time scales linearly with history: 8.8 ms / 1.12 ms = 7.9x for 7.8x the keys. The op is bound by per-tile
  compute-side work, not by a fixed cost a call.
- Neither the gate MACs nor the intermediate pack bytes are the bound (points 1 and 3 above). What is left is the
  per-head, per-tile sequencing: for every head of every 32 x 32 tile there is a DEST acquire / release, a relu pack
  of one tile, a CB push / wait handshake between pack, unpack and math, and a matmul <-> eltwise reconfigure. The
  matmul blocks are 1 x 1 out with kt = 4, too small to amortize that.
- This is an inference, not a measurement: no zone-level device profile of the kernel was taken. It fits the k_chunk
  sweep: larger blocks (k_chunk 64-128) save 0.1-0.25 ms a call in the packed forms at 131k. At 1M they cost
  +1.4..+1.8 ms in both modes, so a second effect (likely the key-read pattern at long history) appears there.
- A pick that could pay: keep the eltwise MAC, cut the per-head handshakes. Examples: relu + MAC on DEST without a
  pack / unpack round trip per head, or several heads per DEST acquire. Confirm with kernel zone markers (DeviceZoneScopedN)
  before building it.

## Side finding

K-13 ("k_chunk > 32 ignores fidelity in the gate multiply") is out of date. The blackhole
`_llk_math_bcast_cols_reuse_custom_` walks the fidelity phases, and the probe's k128 scores equal k32's.

## Gate (attempt 1, before the overseer stop)

`gate IS.1 --check`: every metric is ok (determinism 0, chunk8192 reference, no_rebuild 0 builds, walls 1x8k / 4x2k /
4x1792s / 8x1k, skip positions; fast tier and deep sweep rc 0). It FAILs only on the F339 isolation reach:
tt/packed_glued.py GluedCall._index (the lanes-ring call of the PACKED_GLUED_DYNAMIC=off path) is not reached by the
isolation units, which run DYNAMIC=on. No model-level A/B or profile was run, per OV-126.

## Re-run

Op probe, through the resident runner, with the walls env:
`IS1_KCHUNKS=32,64,128 IS1_CHECK_K=128 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_is1_score_probe.py`
