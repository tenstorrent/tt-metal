# MK.1: the packed 4-bit served write zeroes the padding after the gather (no mesh_partition)

OWNER 2026-12-21. "4-bit" here means COMPRESS_KV_SERVED=bfp4_rows. "Before" is HEAD 97f91b31abd (PW.1), "after" is
HEAD + MK.1.

## Change

`tt/packed_glued.GluedCall._compress` (the 4-bit packed path; the bf16 path and the single path are untouched):

| | before (PW.1) | after (MK.1) |
|---|---|---|
| per KV source layer, before the gather | `ttnn.mesh_partition(keep)` (the SP row's part), `ttnn.multiply(ckv, own_keep)` | none |
| encode | `own_records(masked own rows)` | `own_records(own rows as they are)` |
| SP gather | records, 320 B a row | the same |
| padding | already zero | zeroed in the record move the writes already run: `record_rows(..., keep)`, i.e. `ttnn.bringup.ds41.embedding(..., keep=)` (new fork option) |

- `keep` is the chunk's `_ckeep(n)`: the same [1, 1, n, 1] bf16 column the 16-bit path multiplies its gathered rows
  by. It is device data from the chunk header (the derive's persistent output).
- The move writes an output row as zero bytes when its source record's keep is 0. That is the 320 B record of a zero
  row.
- It costs no extra op, no extra launch and no per-chip mask.

## Byte identity (tests/perf/test_mk1_mask_probe.py, 8x4, all 32 chips)

| gathered rows n | ratio | segments (padding rows) | output rows moved (padding) | old padding records all zero bytes | moved records identical |
|---|---|---|---|---|---|
| 4096 | 2 | 4, ends 2048 / 2047 / 1990 / 1500 | 6816 (494) | yes | yes |
| 2048 | 4 | 8, ends 1024 - 37 j | 3392 (414) | yes | yes |
| 8192 | 1 | 1, end 8115 | 13632 (107) | yes | yes |

- Inputs: random magnitudes 2^-20..2^5, one all-zero row and one row with -0.0 entries.
- The index rows are rotated and include repeated rows, which exercises the reader's equal-token copy.
- "Old" is PW.1's path: mesh_partition and multiply, own_records, gather, then the move without keep.
- "New" is: own_records, gather, then the move with keep.

## _compress before / after (tests/perf/test_mk1_compress.py, SR.2's harness, one load, interleaved)

- Both sides run on bfp4_rows, each with its own KV caches and states, in A B / B A rounds.
- Host: 12 clean rounds. It is `_compress`'s Python wall with its launches, summed over the 4 KV source layers of the
  chunk.
- Device: 8 profiled rounds. It is the slowest chip's program ns over the device operations `_compress` launched.
- Program-cache misses were refused during the measured rounds. The cache stayed at 160 -> 160 and 179 -> 179 entries.

| cell | side | host ms (med [p25, p75]) | device ms | chunk wall ms |
|---|---|---|---|---|
| 4x2k @ 1,024,000 | before | 7.375 [7.231, 7.523] | 1.901 [1.882, 1.936] | 101.65 [101.42, 101.87] |
| 4x2k @ 1,024,000 | after | 6.286 [6.252, 6.362] | 1.882 [1.876, 1.892] | 101.15 [101.07, 101.60] |
| 8x1k @ 1,024,000 | before | 7.716 [7.625, 7.926] | 2.223 [2.218, 2.249] | 106.87 [106.72, 107.04] |
| 8x1k @ 1,024,000 | after | 6.744 [6.615, 6.956] | 2.221 [2.211, 2.230] | 107.23 [106.68, 107.83] |

Paired differences (after minus before, same round):

| cell | host ms | device ms | chunk wall ms |
|---|---|---|---|
| 4x2k @ 1,024,000 | -1.025 [-1.222, -0.972] | -0.007 [-0.041, -0.001] | -0.28 [-0.88, +0.17] |
| 8x1k @ 1,024,000 | -1.058 [-1.159, -0.871] | -0.010 [-0.014, +0.015] | +0.17 [-0.15, +0.83] |

- The host saving is SR.2's 1.02 ms (4 mesh_partition calls) plus the 4 pre-gather multiplies.
- The device time is at parity. The keep costs about +0.006 ms a move (probe below). The multiply it replaces cost
  about as much.
- The chunk wall is at parity: 0 is inside the paired IQR. The host time freed in `_compress` lands where the host
  already waits on the device.

Op-level timings (tests/perf/test_mk1_mask_probe.py, median of 20, ms a call, host / to the device's end):

| n | before: mesh_partition + multiply + move | after: move with keep | move without keep |
|---|---|---|---|
| 4096 | 0.235 / 0.342 | 0.090 / 0.192 | 0.088 / 0.185 |
| 2048 | 0.233 / 0.367 | 0.088 / 0.214 | 0.088 / 0.208 |
| 8192 | 0.242 / 0.393 | 0.095 / 0.237 | 0.092 / 0.232 |

Rejected: a separate mask on the gathered records with stock ops. Stock ops do no uint8 multiply. Typecasting to bf16,
multiplying by keep and typecasting back is byte-identical, but costs 0.27-0.36 ms of host a call. That is more than
the 0.23-0.30 ms it would remove.

## Fork: ttnn.bringup.ds41.embedding `keep` (diff vs main = the earlier deltas + this one)

- device/embedding_device_operation_types.hpp: `EmbeddingInputs.keep` (optional tensor). Its presence is in the hash;
  its values and address are not.
- device/embedding_device_operation.cpp: validation. keep is only for GENERIC with an interleaved ROW_MAJOR output,
  and must be a [.., R, 1] bf16 TILE column with R >= the weight's rows. The prim gains the `keep` argument.
- device/embeddings_rm_program_factory.cpp: when keep is present, 1 tensor parameter and binding, 1 scratchpad
  (2 x the alignment), and the defines KEEP_ROWS / KEEP_ALIGN.
- device/kernels/dataflow/embeddings.cpp (the reader):
  - Per emitted row it reads the KEEP_ALIGN-byte piece of keep's tile w / 32 that holds element (w % 32, 0). The piece
    is cached while consecutive rows share it.
  - A zero row is filled by NoC reads of MEM_ZEROS instead of the weight read.
- embedding.{hpp,cpp}, embedding_nanobind.cpp: pass `keep` through.
- Default None: every existing call keeps its program and hash.
- Core map: unchanged. Data movement only, no matmul.

## Gate and checks

`gate MK.1 --check`: **PASS**. The owner trimmed this task's gate to 3 units (tasks.yaml); all 3 passed:

| unit | result |
|---|---|
| MK.1#test_determinism | PASS, determinism_max_abs_diff = 0 |
| MK.1#test_compress_kv_served | PASS, 9 tests |
| MK.1#test_served_isolation | PASS, the packed 4-bit path |

- Isolation reach (F339): 25 changed functions. The isolation units are test_compress_kv_served and
  test_served_isolation.
- The byte check against today's path is the probe above, on all 32 chips.
- The packed units (fast tier, deep sweep, no-rebuild, walls) run in the next task's gate, per the owner.
- No fork suite was run on the 8x4 (brief). The fork carries no source tests (tests/source.yaml).
