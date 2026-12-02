# PK8.2: the per-segment device cost of a packed chunk (galaxy_8x4, chunk 8192, 21-layer prefill load, DECODER_SKIP=decode)

OWNER 2026-12-02: cut what 8 x 1k pays per segment over 4 x 2k (PK8.1: +1.2 ms a segment at 131k, +1.6 at 524k; +5.5
ms "attention" at 1M). Switch: `GLUED_CARRY_CHIPS` (tt/settings.py, call-time, default on; off = the path before).

## 1. Attribution (before the change)

`tests/perf/test_pk82_seg_profile.py`: the packed ladder's harness chunk (every segment its own slot at history h, the
real previous chunk first, order rotated every iteration), 10 timed walls (median) and 3-5 real-time profiled runs
(median a section, the slowest chip), sides by call-time switches in one load.

| section (ms a chunk) | 131k 4x2k | 131k 8x1k | delta | 1M 4x2k | 1M 8x1k | delta | what runs once a segment |
|---|---|---|---|---|---|---|---|
| attn_region | 3.06 | 5.00 | +1.94 | 3.11 | 5.00 | +1.89 | the glued window send: every segment's carry and ring pieces, on every chip |
| ffn_residual | 5.40 | 6.64 | +1.24 | 5.42 | 6.80 | +1.38 | the multi-segment snapshot send: each segment's 128-row served snapshot to every chip's slab |
| compressor | 2.77 | 3.67 | +0.90 | 2.75 | 3.63 | +0.88 | served writes a segment (update_padded_kv_cache 32 -> 64 calls, ckv_bfp4_rows 12 -> 24) |
| engram_rows | 0.98 | 1.74 | +0.76 | - | - | - | the first engram wait's index-key decodes, one a segment's history (12 -> 24 calls) |
| attention | 26.71 | 27.35 | +0.63 | 31.58 | 37.31 | +5.73 | at 1M: the history decodes / packs of 8 histories run beside it (below) |

The 1M attention delta is not the 8-lane sparse_sdpa: it stays with the gather engine off (+5.11 ms), and the per-op
rows put ~7.5 ms of `unpack_fp8_rows` (24 calls: every segment's index-key history decode) and `ckv_bfp4_rows` (history
packs) into the attention section: gather-hide regions run them on the gather sub-device beside the attention and the
real-time profiler books them there (K-83). That work is per history: 8 histories of 1M are twice 4 (DS41-452).
sparse_sdpa itself is one call a layer with 8 lane tensors for both layouts (lane list padded to GLUED_SEGS).

## 2. The change: the glued window send per chip (DS41-451)

The glued send (ttnn.bringup.layer_send, glued kind; one core a chip) has one value list for all chips. RISCV_0 copied
every active segment's 128-row carry into every chip's region, RISCV_1 every segment's ring pieces (a segment's last
<= 192 rows, named by the owner chip's local rows) into every chip's ring. A carry block is read only by the chips of
its segment's first 128 rows (GluedGeo.region_lists), a ring block only from its owner (WindowRing.own). Op bench
(test_pk82_glued_send_bench, slowest chip a call): own rows 0.033 ms, + ~0.024 a segment slot's pieces; 8 carries + 8
pieces 0.228 ms. A carry-only filter (first try) moved nothing in the model: the pieces were the cost.

Now (GLUED_CARRY_CHIPS=on): `GluedGeo.carry_chips()` gives each slot's chip range, `_write_own_glued` tags each piece
with its owner chip; both ride as per-call values of the fork's glued plan with const 11 = 1 (option
GLUED_CHIP_FILTER: a chip copies a carry only in its range, a piece only if it owns it). Off: the plan without the
const, the program before. Op bench: 0.228 -> 0.061 ms a call (8 + 8). Op test (test_glued_ops run 2: ranges, owners,
every-chip pieces): 0 chips differ; CPU check: every carry-block read of region_lists lies in its range (8x4, 4x4,
2x4, 2x2). Outputs bit-identical by construction (only blocks no read takes are left unwritten).

## 3. A/B (one load, switch off -> on; wall: median of 10; device: median of 3 rt-profiled runs)

| history | 4x2k wall ms | 8x1k wall ms | 4x2k device | 8x1k device | 8x1k - 4x2k wall | 8x1k - 4x2k device |
|---|---|---|---|---|---|---|
| 131072 | 100.3 -> 98.9 | 105.6 -> 102.9 | 89.73 -> 87.62 | 94.79 -> 91.13 | +5.3 -> +4.0 | +5.1 -> +3.5 |
| 524288 | 110.2 -> 108.8 | 116.8 -> 114.0 | 104.23 -> 102.01 | 104.79 -> 101.19 | +6.6 -> +5.2 | +0.6 -> -0.8 |
| 1024000 | 121.3 -> 121.4 | 134.5 -> 130.1 | 110.12 -> 108.59 | 121.67 -> 117.17 | +13.2 -> +8.7 | +11.6 -> +8.6 |

attn_region: 4x2k 3.06 -> 1.70-1.79 ms, 8x1k 5.00 -> 1.75-1.80 ms at every rung. Nothing worse at 4x2k (it gains
too; its 1M wall is flat within noise). Single requests do not run the glued send (unchanged).

## 4. Left for a next step (measured, not changed)

- The snapshot broadcast (+1.2-1.4 ms at 8): every segment's 128-row served snapshot into every chip's slab (the
  served layout the next chunk's carry and the server read); a smaller fan-out is a layout change.
- Per-segment served writes and history packs (+0.9): one update_padded_kv_cache / ckv_bfp4_rows call a segment; a
  multi-target fork call would batch them (call overhead, not bytes).
- The decodes at 1M (~+5 ms, also engram_rows +0.8 at 131k): per history; less only with fewer decoded rows (keeping
  decoded keys across chunks), not with fewer programs.

## Re-run

    gate PK8.2 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
    <the gate's packed switches> PK82_POS=131072,524288,1024000 PK82_SIDES=off:GLUED_CARRY_CHIPS=off,on:GLUED_CARRY_CHIPS=on \
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk82_seg_profile.py
    BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_glued_ops.py \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk82_seg_profile.py::test_pk82_glued_send_bench
