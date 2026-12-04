# ttnn.bringup.ds41.ckv_bfp4_rows

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
moved from the native op `ttnn/cpp/ttnn/operations/ckv_bfp4_rows` (MB.4 / NC.5) and the Python package `ttnn/ttnn/bringup/ckv_bfp4_ttnn` (its Python ckv_bfp4 / bfp_round are in ../bfp_pack); all deleted with the registration @ `0ecfeeca7c5`. Moved by DS.3 (OWNER 2026-12-03: every custom op of DS41 in ttnn/ttnn/bringup/ds41), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
`ckv_bfp4_rows` is since NC.5 (2026-11-28) the native C++ op `ttnn.bringup.ds41.ckv_bfp4_rows` (ttnn/cpp/ttnn/operations/
ckv_bfp4_rows; same kernels, cores and arguments; program cache: host ~20 vs ~60 us a call on the 8x4,
bit-identical, device equal; models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/NC.5_layer.md); its pre-port Python route (`generic/`) was deleted by P1.8. P1.8 also retired ckv_bfp4 / bfp_round's `prepared` option (accepted, ignored: every call runs its descriptor through main's ttnn.generic_op; `dynamic_row0` needs only `compact`).
`ckv_bfp4` and `bfp_round` remain the Python fork below (kernels/ here).

New op (Python ProgramDescriptor, no TTNN source). bf16 TILE rows `[1, 1, n, 512]` -> 320-byte bfloat4_b row records
written in place into a row table `[1, 1, R, 320]` uint8 ROW_MAJOR at rows `[row0, row0 + n)`; optionally also the
rounded values as a new bf16 TILE tensor (`rounded=True`).
- Rounding: tt-metal's host packer rule (round to nearest even on the significand shifted to the group's max exponent,
  clamp at 7), bit-exact. The device packer alone rounds half away to bfloat8_b and then drops 4 bits (truncation in
  effect, row error 0.20 vs 0.11 on DeepSeek-V4.1's compressed KV), so an SFPU pass rounds onto the bfp4 grid first
  (`kernels/ckv_round_bfp4.hpp`) and the pack only copies bits.
- Row record: 32 shared exponents (one per 16 values), the same 32 again, then 256 bytes of sign-magnitude nibbles
  (value 2i in the low nibble of byte i). The second exponent copy lets a reader's 64 B-aligned NoC read put a row's
  exponents at either half of a 64 B line, so a gathered block of rows is a row-major bfloat4_b tensor the unpacker
  reads (sparse_sdpa ROW_BFP4).
- Program: bands of 32 rows split over the core grid; reader -> compute -> writer. Compute: a band's 16 tiles in a
  full-sync DEST, copy, SFPU round [, pack bf16], then the packer writes the band's 32 records itself: per record, two
  bfloat4_b pack streams over the tile row (strided DEST read as pack untilize does, with BH's DEST remap on), stream A
  at +0 with a 64 B exponent section, stream B at +32 with a 32 B section, both putting the values at +64. The writer
  only NoC-writes the 32 records (and the rounded tiles); no data-movement RISC touches the bytes.

## Options
- `max_grid` (ttnn.CoreCoord or (x, y), default None) on `ttnn.bringup.ds41.ckv_bfp4` and `bfp_round` (prepared and plain dispatch alike): the op's cores inside that rectangle of the grid (FIX.15, a Galaxy's 110-core cap: 11 x 10); default the whole grid.
- `rounded` (default False): also return the rounded values as a new bf16 TILE tensor `[1, 1, n, 512]` (else None).
- `memory_config` (default DRAM): the memory config of the `rounded` output.
- `prepared` (default False: the ProgramDescriptor rebuilt in Python and dispatched through generic_op every
  call, ~1.3 ms host on a 32-chip mesh): the program is built once per (mesh, n, rounded, memory configs) and
  dispatched with ttnn.bringup.ds41.run_prepared (prepared_program), row0 a value slot and every tensor address patched; the
  same program and bytes. Falls back to the generic_op path if a frozen runtime arg collides with an io address (the
  patch count says so).
- `dtype=ttnn.bfloat8_b` (opt-in, default bfloat4_b): 576-byte bfloat8_b records `[32 exponents | the same 32 | 512
  sign-magnitude bytes]` into a `[1, 1, R, 576]` table, rounded to nearest even (the packer alone rounds bfp8 half away
  from zero: a bias at the many exact ties of bf16 inputs). Read by sparse_sdpa as a bfloat8_b window.
- `bfp_round(x, dtype=bfloat4_b | bfloat8_b, out=None, row0=0)`: bf16 TILE (any shape) -> the same tiles on the bfp grid
  by the same rounding, as a new TILE tensor, or in place into `out` (TILE, that dtype, x's width) at tile row `row0` of
  its flattened rows (a key table appended per chunk). Every core, blocks of up to 16 tiles.
- `prefix` (ckv_bfp4, default None; not with `rounded`): a second bf16 TILE input `[1, 1, m, 512]` (m % 32 == 0)
  whose rows go first: one call writes `[prefix | ckv]` at `[row0, row0 + m + n)`, the same records as two calls.
- `dynamic_row0` (ckv_bfp4, default False; with prepared and compact, 2026-11-21): row0 a per-run common value slot
  (prepare_program's common value slots): compact's host cost without a program per row0 (deepseek_v41_flash_d_p PB.9X).
- `compact` (ckv_bfp4 and bfp_round, default False): merged core ranges and no per-core runtime args (the kernels
  split the work by their core index, `kernels/ckv_share.hpp`); row0 / page0 is frozen in the program (with
  `prepared`, one prepared program per row0: for call sites with a fixed row0). Same records and values.
- `ttnn.bringup.ds41.ckv_bfp4_rows(src, rows, src_row0, n, row0, max_grid=None)` (deepseek_v41_flash_d_p MB.4): the records of
  rows [src_row0, src_row0 + n) of a bf16 ROW_MAJOR [.., 512] row tensor (one row a page, interleaved or ND-sharded:
  a served cache slab) at [row0, row0 + n) of `rows`; each core reads its bands' 32 rows, tilizes them on the core
  (cb 18) and packs as ckv_bfp4. Always prepared, one program per (mesh, src / rows geometry, max_grid): src_row0, n and
  row0 are per-run values (no program a row count or offset); every core of the grid, idle past the band count.
- `ttnn.bringup.ds41.ckv_bfp4_rows_targets(srcs, rows, src_row0s, ns, row0s, max_grid=None)` (deepseek_v41_flash_d_p
  PF.4, option targets): n `ckv_bfp4_rows` calls in ONE program, the same records. Every src shares srcs[0]'s spec,
  every record table rows[0]'s (one accessor each; the addresses are per-run values); two targets never write
  overlapping rows of one table (refused); n == 0 targets skipped. One program per target count. Core map: as
  ckv_bfp4_rows (every core of the max_grid rectangle reads / tilizes + packs / writes; no matmul).
- The SFPU round: the group max exponent (two loads, three lane rotations), then |x| + M - M with M = 2^23 x the
  group's LSB (the SFPU adder rounds to nearest even), clamped at the largest code. Equal to the host rule for bf16
  inputs (its alignment shift drops only zero bits).
- Limit: a 16-value group whose max is below 2^-124 (bfloat8_b: 2^-120) comes out 0 (the host rule would keep it); maxima
  above 2^105 are out of range.

## Measured
- One p150b, after the shorter round (2026-10-29): ckv_bfp4 24-27 us a call at n 512 / 1280 (it was ~34 us a band
  before); bfloat8_b records of a 2176-row window 28 us (a bf16 untilize of the same: 13 us); bfp_round of 512 keys x 128
  into a bfloat4_b table 2.1 us, of an index query [1, 32, 512, 128] 16-28 us.
- One p150b: records byte-exact vs the host rule (tests/unit). 2x2 deepseek_v41_flash_d_p rung `last` (chunk 2048):
  0.04 ms a chunk vs 0.006-0.011 ms for the bf16 slice_write it replaces.
- Galaxy 8x4, deepseek_v41_flash_d_p FIX.8 (chunk 5120, 4 KV sources): device 0.209 ms a chunk (4 calls) vs 0.066 ms
  for the bf16 slice_write; HOST 1.33 ms a call (5.3 ms a chunk, of which 1.4 ms the Python `program()` descriptor
  build, the rest generic_op's dispatch of a fresh descriptor) vs 0.12 ms for slice_write. The model is host-bound, so
  this is the op's real cost there (DS41-135).
- prepared=True (P.7, 8x4, chunk 5120): host 1.43 / 1.31 -> 0.50 / 0.51 ms a call in the model (cProfile, two pairs;
  3.4-3.7 ms a chunk); isolated n=1280 0.514 -> 0.133 ms, n=64 0.168 -> 0.094 ms. Same device program.

- prefix + compact (P.12, 8x4, isolated, tt/perf_lowbit_host.py): window blocks [carry 128 | chunk 5120] 160 + 60
  -> 58 us host a layer; bfp_round of an index query [1, 64, 160, 128] 207 -> 61 us (compact into a reused output;
  compact with a new output ~107-175 us: the allocation and a changed address). In the model (cProfile, 5 warm chunks):
  window blocks 0.207 ms x 80 -> 0.123 ms x 40 a chunk, bfp_round 0.419 -> 0.182 ms x 12.
- A block page's gap bytes (between its exponent sections and values) are never written: they hold stale L1 and differ
  between programs; compare pages with `tests/reference.encode_blocks`' mask (DS41-144).

- ckv_bfp4_rows (MB.4, 8x4, deepseek_v41_flash_d_p's history pack, 3 KV sources a chunk, ~8000 rows a chip at a
  1,024,000-token history): see the model's BREADCRUMBS MB.4 for the per-chunk device / host numbers vs the page copy
  + tilize + ckv_bfp4 pieces it replaces.

- ckv_bfp4_rows_targets (PF.4, 8x4, deepseek_v41_flash_d_p packed chunks): history packs 24 / 30 / 48 calls -> 6 a
  chunk (4 x 2k / 4 x 1792s / 8 x 1k); device 0.50 -> 0.16 ms (4 x 2k, 51,200), 3.95 -> 2.51 ms (8 x 1k, 1,024,000):
  one program spreads every target's bands over the grid (results/PF.4_report.md).

## Consider it instead of
- `ttnn.typecast(x, ttnn.bfloat4_b)` / any op with a bfloat4_b output where round-to-nearest matters (they truncate in
  effect), followed by a tile -> row-record reshuffle.

## Limits
- A 16-value group whose max is below 2^-124 comes out 0 (the host rule would keep it).
- ckv must be bf16 TILE `[1, 1, n, 512]` with n % 32 == 0; rows uint8 ROW_MAJOR `[1, 1, R, 320]`, row0 + n <= R. On a
  mesh the same program runs on every chip (row0 is the same everywhere).
- `compact=True`: row0 / page0 is part of the program (ckv_bfp4: unless `dynamic_row0`); a call site whose row0 changes every call builds a new program
  each time (keep compact off there, e.g. a growing table).
- `prepared=True`: the program cache is keyed on (mesh.id(), n, rounded, memory configs), LRU 64 entries; any other
  change (a new shape) builds and prepares a new program (~ms, once).

## How to call
```python
rows = ttnn.zeros([1, 1, R, 320], dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
rounded = ttnn.bringup.ds41.ckv_bfp4(ckv_bf16_tile, rows, row0, rounded=True)  # rows written in place
rounded = ttnn.bringup.ds41.ckv_bfp4(ckv_bf16_tile, rows, row0, rounded=True, prepared=True)  # built once, then patched
```

## Tests
`tests/unit/test_ckv_bfp4.py` (one device, ~10 s): records == `tests/reference.py` (host rule) byte for byte at n = 32 /
64 / 2560 / 5120 (bfloat8_b: 32 / 64 / 2176), other rows untouched, rounded == the records' values, deterministic (A,
B, A x5); prepared=True over 5 calls (other row0, inputs, tables) byte-equal to the generic_op path, prepared once.
test_ckv_bfp8_prefix_compact: prefix / compact (generic and prepared) equal the two-call default path and the host
rule on the defined bytes. test_ckv_bfp4_compact_rounded: compact + rounded on bfloat4_b records (P.11's call).
`tests/unit/test_bfp_round.py`: bfloat4_b / bfloat8_b values == the host rule at 4 shapes, in place at a tile row with
the rest untouched, deterministic, the refusals; compact == the default path (new and in place).
The device rounding facts: `models/demos/deepseek_v41_flash_d_p/tests/test_bfp_packer_rounding.py`.

`tests/unit/test_ckv_bfp4_rows.py` (the bring-up mesh, BATCH_SHARED; run through
`models/demos/deepseek_v41_flash_d_p/tests/test_ckv_bfp4_rows.py` on the resident runner): ckv_bfp4_rows == the host
rule and == the tile path, interleaved and ND-sharded sources, one prepared program, deterministic, refusals.

## Used by
deepseek_v41_flash_d_p only (moved / copied into ttnn/ttnn/bringup/ds41 by DS.3).

## History
CHANGELOG.md
