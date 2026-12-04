# ttnn.bringup.ds41.unpack_fp8_rows

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
moved from the native op `ttnn/cpp/ttnn/operations/unpack_fp8_rows` (`ttnn.unpack_fp8_rows`, NC.5) and the Python alias `ttnn/ttnn/bringup/fp8_rows_ttnn`; all deleted with the registration @ `0ecfeeca7c5`. Moved by DS.3 (OWNER 2026-12-03: every custom op of DS41 in ttnn/ttnn/bringup/ds41), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Since NC.5 (2026-11-28) both entries are native C++ ops, `ttnn.bringup.ds41.pack_fp8_rows` and `ttnn.bringup.ds41.unpack_fp8_rows`
(ttnn/cpp/ttnn/operations/{pack,unpack}_fp8_rows; same kernels, cores, options and arguments; program cache: host
~31 vs ~86 us a pack call, ~21 vs ~64 us an unpack call (whole grid, common values) on the 8x4, bit-identical,
device equal; models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/NC.5_layer.md). The pre-port Python prepared routes (`generic/`) were deleted by P1.8 (prepared-program mechanism removed).

New op (Python ProgramDescriptor; deepseek_v41_flash_d_p P.39, INDEX_K_SERVED=fp8_row192). Packs the outputs of the
stock per-token fp8 cast into Blaze decode's 192-byte indexer key cache rows:

    e4m3 [.., M, 128] FP8_E4M3 ROW_MAJOR + scale [.., M, 1] FLOAT32 ROW_MAJOR
      (ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(x, round_scale_to_power_of_two=False))
    -> out [.., M, 192] UINT8 ROW_MAJOR: [e4m3 (128 B) | scale fp32 little endian (4 B) | 60 zero bytes]

The layout of tt-blaze's `DsaIndexerDirectKCacheUpdate` (blaze/ops/dsa_indexer_direct_k_cache_update,
SCALED_ROW_BYTES 192). A row whose 128 values are all +-0 (a zeroed pad row) is written all zero, its scale too (the
cast writes the clamp floor 1e-4 / 448 there). Byte copies only: one data-movement kernel (NoC 0), rows split over
the cores by common runtime args (no per-core args), staged 16 rows at a time at a 64-byte aligned stride (the scale
read lands at row offset 128). Always dispatched through ttnn.bringup.ds41.prepare_program / run_prepared (built once per
shape, memory configs and grid; the three addresses patched a call, OV-23).

## Consider it instead of
- `ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache` (GLM's sparse-MLA rows: 512 B latent | 4 scales |
  64 bf16 RoPE, 656 B) when the row is a 128-value key with one scale padded to 192 B.
- host-side packing of fp8 rows.

## Options
- `output_tensor` (ttnn.Tensor, default None = the op allocates): the caller's buffer, exactly the output's spec
  (uint8 ROW_MAJOR DRAM interleaved [.., M, 192]); returned as is.
- `memory_config` (default None = DRAM interleaved): the allocated output's memory config.
- `max_grid` (ttnn.CoreCoord or (x, y), default None = the whole compute grid): the cores inside (0, 0) ..
  (max_grid - 1) (a Galaxy's 110-core cap, agent rule 18).
- unpack_fp8_rows `whole_grid` (default False): every call on the whole grid, one program for every row count (MB.2).
- unpack_fp8_rows `common_values` (default False): the per-run values as common runtime args (prepare_program's
  common value slots): five patched words a program, not five a core (PB.9X; ~0.33 ms of host a whole-grid call on
  the 8x4 before).
Realistic (use by default): every option (no arithmetic).

## Measured
- 8x4 Galaxy (tests/unit/test_pack_fp8_rows.py): M 320 / 640 / 32 / 96, random keys (a large channel, a tiny row,
  zero / -0 / half-zero rows), bf16 TILE through the stock cast: every byte equal to the cast's raw outputs packed on
  the host; the RM-input cast (tt-blaze's GLM oracle path) writes the same rows; vs tt-blaze's torch recipe
  (_quantize_scaled_keys) the scales are byte-equal and values differ by at most one e4m3 step (~1 % of values: the
  cast lands one step higher and keeps e4m3 subnormals the recipe flushes).
- Cores: ceil(M / 16) up to the grid: 20 / 40 a chip for deepseek_v41_flash_d_p's 320 / 640-row chunk slabs on 8x4.
- Device / host time: not measured by the agent (the orchestrator's A/B of P.39).

## Limits
- e4m3 width 128 and one scale a row only (the indexer key); DRAM interleaved inputs and output.
- The cast itself is the stock op: its TILE path runs one core per 32 x 128 block and takes no grid option (the
  caller keeps M / 32 <= its core cap: tt/compressor.py fp8_rows asserts it).

## How to call
```python
e4m3, scale = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(keys_tile, round_scale_to_power_of_two=False)
rows = ttnn.bringup.ds41.pack_fp8_rows(e4m3, scale, memory_config=ttnn.DRAM_MEMORY_CONFIG, max_grid=ttnn.CoreCoord(11, 10))
# models/demos/deepseek_v41_flash_d_p/tt/compressor.py fp8_rows
```

## Used by
deepseek_v41_flash_d_p only (moved / copied into ttnn/ttnn/bringup/ds41 by DS.3).

## unpack_fp8_rows (deepseek_v41_flash_d_p P.76)
The inverse reader, onto the device's own 8-bit format:

    rows [B, .., R, 192] UINT8 ROW_MAJOR (DRAM, interleaved or ND-sharded: one 192-byte row a page), rows [row_lo,
    row_hi) of batch `batch`  ->  out [.., M, 128] BFLOAT8_B TILE (DRAM interleaved), rows [out_row0, + n) in place:
    e4m3 x scale (fp32, the SFPU), rounded to nearest even onto the bfloat8_b grid (16 values of a row a group)

- Program: per 32-row band, the reader reads the 32 rows and writes 4 FP8_E4M3 tiles (16-byte pieces into face
  order: word copies) and one FLOAT32 tile holding each row's scale in every column; compute copies the fp8 tiles
  into a fp32 DEST (exact), the scale tile UnpackToDestFp32, multiplies on the SFPU and rounds with ckv_bfp4_ttnn's
  `ckv_round_bfp_face<7>` (the pack then only copies bits); the writer writes the 4 tiles. CBs double-buffered.
- Options: `row_lo`, `row_hi`, `out_row0` (default row_lo; multiples of 32), `batch` (default 0: the leading index,
  page = batch x R + row), `max_grid` (as pack_fp8_rows'). Always prepared: one program per (shapes, memory configs,
  core count), the range 5 value slots a core; cores = min(grid, bands) (the per-core slots cost host time a core).
  `whole_grid` (default False; MB.2): every call on the whole grid, one program for every row count (idle cores past
  the band count; a small range then pays the whole grid's per-core value slots in host time, as a large one does).
  Realistic (use by default): the only path.
- Measured (8x4, tests/unit, warm): exact vs float64 RNE on 65536 rows a chip x 32 chips (ttnn's host bfloat8_b
  packer differs on 1.1e-4 of the rows: it rounds an fp32 value just above a tie as a tie). Host a call: 0.096 ms
  (320 rows, 10 cores), 0.118 (640, 20), 0.169 (1280, 40), 0.226 (2048, 64), 0.377 ms (65536 rows, 110 cores); synced
  0.41 ms for 65536 rows a chip (device <= ~0.4 ms: ~19 bands a core). pack_fp8_rows 640 rows: 0.070 ms host.
- Limits: whole tile rows (32) only; width 128 and one fp32 scale a row; zero scale or zero values decode to 0; a
  16-value group whose max is below 2^-120 comes out 0 (the round's limit).
- Option targets (GP.2): `ttnn.bringup.ds41.unpack_fp8_rows_targets(rows, outs, row_los, row_his, batches,
  out_row0s, max_grid=None)`: n decodes (each its own rows tensor of one spec, batch, range, bfloat8_b out buffer and
  out row) in ONE program on the whole grid (common values), their bands split over the grid as one list. The count,
  every address and range are runtime values (32 common-arg slots a kernel): one program a (grid, rows spec) for
  every count and out size. Two targets may write one out at disjoint rows (overlap refused). Bytes equal to the n
  single calls (tests/unit/test_unpack_fp8_rows_targets.py).
- Used by: deepseek_v41_flash_d_p `tt/index_keys.py` (INDEX_K_SOURCE=served, P.76; whole_grid under POS_DYNAMIC=on,
  MB.2; unpack_fp8_rows_targets under PACKED_GLUE_BATCH=multi, GP.2: a glued chunk's prefetches / tail decodes).

## History
CHANGELOG.md
