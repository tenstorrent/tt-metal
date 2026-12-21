# PW.1: 4-bit served compressed KV by default; every served write moves the records

OWNER 2026-12-21. COMPRESS_KV_SERVED now defaults to `bfp4_rows`. `bf16` is still a value of the switch, and its path is
unchanged. Each chip encodes its own compressor rows into 320 B records once, right after the compressor. Every served
write then moves those records as rows. No write converts records to bf16 and back, and no write encodes.

## Change
- **Encode once.** `TtCompressor.records(t, valid, first=0)` first masks the chip's own rows with the same bf16 multiply
  by the same 0 / 1 keep that the gathered path used (`tables.mask_local`). For an encoder replay it also zeroes the
  rows that get rotated to the end. It then encodes them with `compressor.own_records` (`ttnn.bringup.ds41.ckv_bfp4`).
  This is the point where KC.1's fused op will hand in its records.
- **The writes move records only:**
  - **Aligned single write** (start % S == 0): `TtServedRows.write_records` writes the chip's own block as it is.
  - **Unaligned single write** (a follow-up chunk): the records are all-gathered over SP (320 B a row instead of 1024 B).
    `compressor.record_rows` then reorders them into the server's order, and `update_padded_kv_cache` writes them.
  - **Replay** (`_write_from`): the records are gathered, rotated by page copies (the offset is a runtime value) and
    written at `lo`.
  - **Packed lanes** (`GluedCall._compress`): the own rows are masked by this SP row's part of the per-segment keep
    (`ttnn.mesh_partition`), encoded once and gathered once. `write_lanes` (multi / window / basic) and the
    per-segment write then move the records. `lanes_ok` now requires both caches of a call to have the same format;
    before, it refused record caches.
  - **Index keys:** unchanged.
- **The server-order reorder of records.** `record_rows` uses `ttnn.bringup.ds41.embedding` with a new option,
  `index_stride` = r (row i = records[idx[r i] / r]), on uint8 [rows, 320]. It reuses the existing token-order index rows
  (`srv_row`, the glued derive's srv), so no second table is needed.
- **Fork change (ds41/embedding).** New option `index_stride`; its default of 1 leaves every existing call on the same
  program. The ROW_MAJOR path also accepts UINT8 weights. Diff vs main:
  - `device/embedding_device_operation_types.hpp`: a new hashed field.
  - `device/embedding_device_operation.cpp`: validation; the output has W / r rows.
  - `device/embeddings_rm_program_factory.cpp`: the reader starts at id position r x its first row; define INDEX_STRIDE.
  - `device/kernels/dataflow/embeddings.cpp`: the reader walks r id positions a row and emits every r-th, with id / r.
  - `embedding.{hpp,cpp}` and `embedding_nanobind.cpp`: the new argument.

  This is data movement only, so there are no matmul cores (rule 18). The same `dm_grid()` is used as before.
- **Docs and contract:** `serving_contract.md`, `tt/runners/kv_contract.py`, `tests/bringup/contract/caches.py` (decode
  reads the records by default) and `DEEPSEEK41_README.md`. `test_kv_layout.py` now also reads the 320 B records
  through the table and compares them byte for byte with the host packer's records.
- **Non-model changes:** none. The only fork changed is the model's own (`ttnn/ttnn/bringup/ds41/embedding`).

## Mesh gate test (`tests/test_compress_kv_served.py`, mesh only, ISOLATION_TEST)
`gate PW.1 --check --unit PW.1#test_compress_kv_served`: PASS (8x4, 9 tests).

Each case below runs at both ratios and in both formats (bfp4_rows and bf16). It checks every chip's whole slab
against HEAD's device path, byte for byte, and checks the served rows against a host model: the packer's records of the
server-order rows at the written positions, and a sentinel everywhere else.

| Case | Writes | Under bfp4_rows |
|---|---|---|
| Single | aligned (end 500 short), aligned whole, follow-ups at 1312 and 2944, last W block | 1 encode a chunk, 0 in the write, moves > 0 |
| Replay (`_write_from`) | rotation 128 and 640 tokens | 1 encode, moves > 0 |
| Packed, 4 segments | starts 0 / 1 chunk + 1312 / 3 chunks / 2 chunks + 64 (a replay from +128); ends 17 / 0 / 300 / 40 rows short of the lane; PACKED_SEG_WRITES multi and per_segment, and the per-segment writes | 1 encode a chunk, `lanes_ok` true on record caches, 1 `write_lanes` call on records |

## Model check by hand (KC.1 probe, KC1_SIDES=off, the stock compressor on the new default)
Setup: the resident runner, layers 0-20, DECODER_SKIP=decode, chunk 8192, the gate's packed env.
COMPRESS_KV_SERVED was not set, so the new default ran. KC1_N=3.

- Log: `resident/logs/20261221-140816.run0.log`
- Output: `/scratch/dnijemcevic/pw1/probe.json`
- Result: 1 passed.

Steady walls only (the probe's kind). Resumed was not measured (OV-115: this step has no ladder or A/B; the next walls
are in KC.1's gate).

| Cell | Sync wall (median of 3) | Device begin->end | RG.1 sync / device (A side, N=1) | Same chunk twice | Builds | Engine chunks | Record copies | PW.1 encodes / moves / lane writes |
|---|---|---|---|---|---|---|---|---|
| single 8192 @131072 | 82.43 ms | 80.49 ms | 82.93 / 81.02 | 0 differ | 0 | 0 | 0 | 16 / 16 / 0 |
| 4x2k packed @1024000 | 105.01 ms | 102.60 ms | 104.67 / 102.36 | 0 differ | 0 | 4 | 96 | 16 / 16 / 16 |
| single 8192 @1024000 | 96.85 ms | 94.41 ms | 97.65 / 95.05 | 0 differ | 0 | 4 | 12 | 16 / 16 / 0 |

Every cell runs, is deterministic and builds no programs after warm-up. Every timing is within 0.8 ms of RG.1's A side.
That is within run-to-run noise: RG.1 had one round, this has the median of three.

The counters cover the determinism runs: 2 runs x 2 chunks x 4 KV sources = 16. Each KV source encodes once a chunk and
moves its records. On 4x2k, every one of those writes went through `write_lanes`, which the previous code refused for
record caches.
