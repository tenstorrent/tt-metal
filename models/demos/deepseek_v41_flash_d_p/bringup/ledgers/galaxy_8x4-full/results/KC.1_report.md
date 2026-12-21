# KC.1: fused KV compressor behind COMPRESSOR_FUSED: STOPPED at STEP 0

Owner brief 2026-12-21. Verdict: **STOP (STEP 0)**. COMPRESS_KV_SERVED=bfp4_rows fails on the stock compressor path
for a packed chunk. The brief says: "If bfp4_rows itself fails on the stock path, STOP and report (do not fix: that is a
4-bit gap outside this task)". No perf probe was run and no switch was added. No gate --check was run. No A/B was run.

## STEP 0: the stock compressor with COMPRESS_KV_SERVED=bfp4_rows (measured)

One load: the serving model, layers 0-20 under DECODER_SKIP=decode, 8x4, BRINGUP_CHUNK=8192, the gate's packed env,
DS41_COMPRESS_KV_SERVED=bfp4_rows (resident runner; run log
`/scratch/dnijemcevic/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/resident/logs/20261221-105610.run0.log`).
Probe test: `models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_model_probe.py`, KC1_SIDES=off, KC1_N=2.

| Cell (history 131072) | Result | Sync wall (median of 2) | Device begin -> end | Same chunk twice | Builds after warm-up |
|---|---|---|---|---|---|
| single, 8192 tokens | runs | 82.98 ms | 81.20 ms | 0 layers differ | 0 |
| single5k (one request, 5120 tokens, the last 3072 rows pad) | runs | 91.76 ms | 90.15 ms | 0 layers differ | 0 |
| 4x2k packed (glued) | **fails** before the first layer | - | - | - | - |

The failure (4x2k), in runtime.prefill_packed -> model.begin_packed -> GluedCall -> gather_hide.Hide._plans ->
history_gather.owned_prepare -> `_pack_targets` -> `ttnn.bringup.ds41.ckv_bfp4_rows_targets(srcs, ...)`:
`AssertionError: (DataType::UINT8, Layout::ROW_MAJOR, Shape([12, 1, 16384, 320]))`. The owned (PB.HG) history gather
packs every segment's history from the served slab as bf16 rows (`ckv_bfp4_rows_targets` takes bf16 [.., 512] rows).
Under bfp4_rows the slab already holds the 320 B uint8 records. `history_gather.gather` / `_full` / `_tail` check
`_served_records` (history_gather.py:270-338, 494, 582) and move the records as they are. `owned_prepare` /
`owned_tails_prepare` / `_owned_one` (history_gather.py:884-966) and the gather engine's `_pack`
(single_gather.py:222-234) do not check it. They are the brief's known gaps (owner remark 5). They make every packed gate unit
(test_packed_fast_tier, test_served_isolation, test_no_rebuild, test_long_paths_*, test_packed_walls) fail on both
A/B sides. The single-request path worked here (8192 and 5120 tokens). This run did not reach the gather engine path
(single_gather, the longest histories), and it packs the same way.

## STEP 1: inventory of today's bf16 ckv rows (code reading, before the stop)

`TtCompressor.__call__` -> `ckv` (bf16 TILE, each chip its SP row's compressed rows, roped) is read only by
`TtCompressor.write` (single path, tt/model.py:676-686, also kv_only for layer 20) and by
`GluedCall._compress` (packed, tt/packed_glued.py:758-800). Under COMPRESS_KV_SERVED=bfp4_rows, STATIC_TABLES=off (the
defaults the gate runs):

| Consumer | What it does with bf16 ckv today | Under the fused op |
|---|---|---|
| single write, start % S == 0, no write_start inside the chunk | SP all_gather + iota mask + to_rm + server-order `ds41.embedding` + `ckv_records` (to_tile + ckv_bfp4) + update_padded_kv_cache | **records as they are**: at start % S == 0 the server's order of SP row r is its own block (`srv_row(0)`, as `TtServedRows.write_local`), so the op's per-chip records go straight to update_padded_kv_cache. That drops the gather, mask, to_rm, embedding and pack |
| single write, unaligned start (follow-up, pulled-back last chunk) | the same, the server order is a cross-chip permutation | needs the server-order row gather. `ds41.embedding` takes BFLOAT16 weights only (embedding_device_operation.cpp:40), so uint8 records cannot take it. The op's latent goes through stock RoPE, then the same pack as off |
| `_write_from` (DECODER_SKIP=decode encoder replay, write_start inside the chunk) | rotation + mask + to_rm on bf16 tiles | the same: latent -> stock RoPE -> as off |
| packed `GluedCall._compress` | SP gather + per-segment keep mask (`_ckeep`) + to_rm + per-segment server-order writes | one `valid` per call (per SP row with a MeshProgramDescriptor) cannot mask per segment, and the writes need the bf16 row gather, so latent -> stock RoPE -> packed after, as off |
| attention table (STATIC_TABLES=on, `append_tiles`, `_write_packed`) | bf16 tiles | not on the gate's path; the switch would refuse it |
| history gathers (HISTORY_FORMAT=bfp4) | read the served slab's records, not ckv | unchanged (they read records) |
| window (0_window_kv) | not ckv (the window KV is TtWindowKv's) | unchanged |
| load_host / to_host / served_bytes / golden tests / decode contract | host rows encoded once / records decoded | unchanged: records |

No consumer needs bf16 ckv *values*. Only the transport of unaligned / replay / packed writes (the bf16-only row
gather, per-segment masks) needs bf16 tiles. That part would compute the op's latent, then the stock RoPE and the pack
after, which is the known gap.

## Design worked out before the stop (not in the tree)

The unvalidated draft is saved outside the repo: `/scratch/dnijemcevic/kc1/kc1_integration_wip.patch` (439 lines: setting
COMPRESSOR_FUSED, `compressor.fused_compress`, `FusedRecords`, `TtServedRows.write_records`, the records path in
`TtCompressor.write`, the reach counters, test (a) in test_compress_kv_served.py). It was never run on the device and
is reverted from the tree. Facts it relies on (code reading):
- **Per-chip `valid`**: the op's entry `ds41_kv_compressor(..., valid=int)` sends ONE ProgramDescriptor to every chip
  (SPMD), but a chunk's complete groups differ per SP row (rows past the end are on the last rows only). generic_op takes
  a `ttnn.MeshProgramDescriptor` (generic_op.hpp:30), and its program hash covers each range + descriptor without runtime-arg
  values (generic_op_device_operation.cpp:52-140). So one range per SP row, each built with the op's own
  `create_program_descriptor(valid=v_k)`, gives one program for any values (rule 20). It uses the op's validate +
  descriptor and leaves the op files unchanged.
- **Core grid**: the op takes the device's whole compute grid (12 x 10). It has no matmul (compute kernel: copy_tile +
  SFPU), so the Galaxy 110-core matmul cap does not apply. The compressor step never runs inside a gather-hide sub-device
  region (regions wrap the attention / indexer / score steps, gather_hide.py:186-215), so the whole grid is free there.
- **Boxes**: the op takes a chip's rows in {256, 512, 640, 1024} and at most 2 of its 8-row units a core. On 8x4 that is
  2048-8192-token chunks. galaxy_4x4 / loudbox_2x4 / quietbox_2x2 at 5120 give 1280 / 2560 / 2560 rows a chip, which
  the op refuses. The switch would refuse to build there (no padding, owner remark 6).
- **Host cost risk (unmeasured)**: the op builds its ProgramDescriptor in Python on every call (per-core runtime args for
  up to 120 cores, three kernels). The draft builds one descriptor per distinct `valid` (usually 1-2 a call). The probe
  should time host enqueue before anything long.

## Known 4-bit gaps (owner remark 5): how the op would change each (not closed)

- single_gather.py:222-234 (`_pack` of the gather engine) and the owned packs (history_gather.owned_prepare /
  owned_tails_prepare / _owned_one, `_pack_targets`): they read the served slab as bf16 rows, so under bfp4_rows they
  fail (above). The op does not touch them: they read the slab, not the compressor's output. They need to skip the pack
  under `_served_records` (as `_full` / `_tail` do) before any bfp4_rows A/B can run packed.
- Packed served writes (`lanes_ok` excludes record caches, compressor.py:839): with the op they would still take bf16
  ckv (latent -> stock RoPE) and pack per segment, so the op saves only pool + norm there.

## Reach per gate unit

Not measured: no unit ran with the switch.

## Probe / numbers

None: the brief's order puts STEP 0 before the probe. The off side of the A/B (stock + bfp4_rows) fails the packed units.

## To go on

1. Close the owned / engine packs under bfp4_rows (a separate task: skip `_pack` / `_pack_targets` when the slab
   holds records, use the slab's records as the gather source). Then re-run STEP 0 (the probe above, KC1_SIDES=off).
2. Then apply the draft patch, run the op probe + model probe (KC1_SIDES=off,on), and only with `pays` the gate.

## Commit hooks

On the op's files the hooks pass, except black: it reformats
`tests/ttnn/unit_tests/operations/ds41_kv_compressor/ds41_kvc_reference.py` (formatting only, 27+/11-). The tree keeps
that file byte-identical to f5bc86643e3 (owner: "change nothing in them"), so the gate commit's hook reformats it. The
repo-wide hook `check-ttnn-tests-do-not-import-shared-helpers` fails on `tests/ttnn/unit_tests/kernel_lib/test_chain_perf.py:27`.
That file is outside this task and was there before it.
