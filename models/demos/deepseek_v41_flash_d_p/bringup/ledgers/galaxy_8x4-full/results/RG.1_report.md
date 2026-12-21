# RG.1: served 4-bit records through the owned / packed history gather and the gather engine

Owner 2026-12-21 (option A). Under COMPRESS_KV_SERVED=bfp4_rows, the served compressed-KV slab holds the 320 B bfloat4_b
row records. The single-request gathers already moved them as they are. The owned (packed) gather and the gather
engine packed the slab as bf16 rows, which failed every packed chunk (DS41-594, KC.1 STEP 0).

## Change (tt/history_gather.py only)
- New `_copy_records(entries)`: every entry (ckv, lo, hi, loc) whose slab holds records (`_served_records`) has slab
  rows [lo//32*32, ceil32(hi)) copied as they are into the same rows of its record buffer `loc`. This is one
  `page_copy_many` for all entries. Source row, destination row and count are runtime values (rule 20: no rebuild).
  `STATS["record_copies"]` counts the entries.
- `_pack`: when the slab holds records, it returns `_copy_records` and does no pack. The gather engine's
  `single_gather._pack` goes through here.
- `_pack_targets` (owned_prepare / owned_tails_prepare / _owned_one): record entries go through `_copy_records`,
  and the rest go through the unchanged pack.
- Off (COMPRESS_KV_SERVED=bf16, the default): every change is guarded on `_served_records`, so the path is the same
  as before. Not touched: packed served writes (lanes_ok), MoE, forks. NON-MODEL CHANGES: none.

## Gate test (tests/test_compress_kv_served.py, mesh only; ISOLATION_TEST, OV-160)
- `test_owned_gather_served`: three segments at histories 2, 0 and 3 chunks, each sent to its own chips, through
  owned_prepare + owned_range + owned_tails_prepare + owned_tails_send. S (records) and U (bf16) get the same writes.
  On every chip the history rows equal that segment's served records byte for byte (isolation), and S equals U.
  S makes 5 record copies; U makes 0.
- `test_engine_gather_served`: SingleEngine at start 3 chunks, then pack and drain. On all 32 chips the record buffer
  and the history buffer of S equal those of U.
- OV-162: the record buffers and the history buffer are zeroed before each side, and S's host rows are read once.
- `gate RG.1 --check --unit RG.1`: PASS (5 passed, 8x4).

## Model check by hand (KC.1 STEP 0 probe, stock compressor, bfp4_rows)
Resident runner: layers 0-20, DECODER_SKIP=decode, chunk 8192, the gate's packed env. Run with KC1_SIDES=off, KC1_N=1,
KC1_EXPECT_ENGINE=4x2k|1024000,single|1024000. The engine and record-copy counts are asserted. Log:
`resident/logs/20261221-114550.run0.log`. Result: 1 passed.

| Cell | Sync wall | Device begin->end | Same chunk twice | Engine chunks | Record copies | Builds |
|---|---|---|---|---|---|---|
| single 8192 @131072 | 82.93 ms | 81.02 ms | 0 differ | 0 | 0 | 0 |
| single5k 5120 @131072 | 92.03 ms | 90.57 ms | 0 differ | 0 | 0 | 0 |
| 4x2k packed @131072 | 88.52 ms | 86.58 ms | 0 differ | 0 | 96 | 0 |
| 4x2k packed @1024000 | 104.67 ms | 102.36 ms | 0 differ | 4 | 96 | 0 |
| single 8192 @1024000 | 97.65 ms | 95.05 ms | 0 differ | 4 | 12 | 0 |

Before this change, 4x2k failed before layer 0. Every cell now runs, is deterministic, and builds no programs after
warm-up. Both gather-engine paths (packed and single) ran and copied the served records. Attempt 1 ran the same model
code with KC1_N=2 and got the same counts (log 20261221-113130.run0.log). Full gating of bfp4_rows on the packed
path is KC.1's gate.
