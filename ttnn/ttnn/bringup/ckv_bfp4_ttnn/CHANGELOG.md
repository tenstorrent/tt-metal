# ckv_bfp4_ttnn changelog

Source: none (new op), deepseek_v41_flash_d_p 4-bit compressed KV (owner 2026-10-28, FIX.8 developed on the 2x2).

## Changes

### Initial op
- What: bf16 TILE rows -> 288 B bfloat4_b row records (SFPU round to nearest even before the pack), optional bf16
  rounded output.
- Why: the attention table of the compressed KV in 4 bits at the reference's width (F208); the device packer alone
  truncates bfp4 in effect (row error 0.20 vs 0.11).
- Needed by: deepseek_v41_flash_d_p FIX.8
- Files: ckv_bfp4.py, kernels/*, tests/*

### The packer writes the row records (320 B, exponents twice)
- What: records grow to 320 B (`[32 exponents | the same 32 | 256 nibble bytes]`) and the packer writes them straight
  from DEST (two bfloat4_b streams per record, strided DEST reads, BH DEST remap); the writer's byte scatter is gone.
  Full-sync DEST (a band's 16 tiles at once), bfp8_pack_precise (the packer reads DEST as bf16).
- Why: owner rule, the data-movement RISCs do no byte work; the second exponent copy makes a gathered block of rows a
  row-major bfloat4_b tensor for the reader's unpacker (BH DRAM reads need 64 B congruence; one copy at 32 B failed).
  Byte-exact vs the host rule (tests/unit, 5 pass; test_bfp_packer_rounding sfpu cases, 4 pass).
- Gotcha: without `llk_math_reconfig_remap(true)` the strided read's second interface reads DEST 8 rows early on BH.
- Needed by: deepseek_v41_flash_d_p FIX.8
- Files: ckv_bfp4.py, kernels/ckv_bfp4_compute.cpp, kernels/ckv_bfp4_writer.cpp, tests/*

### Option prepared: the program built once, row0 patched (2026-10-29)
- What: `ckv_bfp4(..., prepared=True)`: one PreparedProgram per (mesh id, n, rounded, memory configs) (LRU of 64),
  row0 the writer's value slot (prepared_program option value_slots), ckv / rows / out addresses patched; default False
  keeps the per-call descriptor through generic_op.
- Why: DS41-135: 1.33 ms host a call on the 8x4 (4 calls a chunk) in a host-bound model.
- Needed by: deepseek_v41_flash_d_p P.7 (CKV_BFP4_PREPARED)
- Files: ckv_bfp4.py, tests/unit/test_ckv_bfp4.py, README.md
- Tests: tests/unit 8 passed (5 before + 3 prepared); sdpa tests/unit/test_sparse_sdpa_row_bfp4.py passed.

### bfloat8_b records, bfp_round, a shorter SFPU round
- What: `ckv_bfp4(dtype=ttnn.bfloat8_b)` (default bfloat4_b, unchanged program apart from the round below) writes
  576 B bfloat8_b records; new `ttnn.bringup.bfp_round` (bf16 TILE -> bfloat4_b / bfloat8_b TILE, new or in place at a
  tile row); the SFPU round templated on the magnitude bits and shortened to an add / subtract of 2^23 x the group's
  LSB (round to nearest even by the SFPU adder) instead of integer shifts.
- Why: deepseek_v41_flash_d_p lowbit (window KV at fp8 width, index keys / query at fp4 width; owner 2026-10-29).
  The shorter round: bfp_round of 512 keys 32 -> 2.1 us (also every core), an index query 39 -> 16-28 us, the window
  records 38 -> 28 us, ckv_bfp4 ~34 -> 24-27 us a call.
- Exactness: byte / value equal to the host rule (tests/unit 23 pass; test_bfp_packer_rounding sfpu cases 4 pass).
- Needed by: deepseek_v41_flash_d_p DS41-150 (lowbit phase 1)
- Files: ckv_bfp4.py, __init__.py, kernels/ckv_round_bfp4.hpp, kernels/ckv_bfp4_compute.cpp, kernels/bfp_round_*.cpp,
  tests/reference.py, tests/unit/*

### ckv_bfp4 blocks=True: bfloat8_b window blocks of 32 rows a page
- What: `ckv_bfp4(..., dtype=bfloat8_b, blocks=True)` writes [1, 1, R / 32, 18496] pages: a band's 32 rows'
  exponents at 0, again at 1056, their values at 2112 (sparse_sdpa's window blocks). The packer writes a band as one
  stream (two passes, as the records); the writer one NoC write a band. Default (blocks=False) unchanged.
- Why: sparse_sdpa reads a consecutive window in two reads a block instead of two a row (see the sdpa CHANGELOG).
- Exactness: byte-equal to the host rule on the written bytes (tests/unit/test_ckv_bfp4.py::test_ckv_bfp8_blocks),
  other pages untouched, deterministic. Time: 28 us for 2176 rows, as the records.
- Needed by: deepseek_v41_flash_d_p DS41-150 (lowbit)
- Files: ckv_bfp4.py, kernels/ckv_bfp4_{compute,writer}.cpp, tests/reference.py, tests/unit/test_ckv_bfp4.py

### bfp_round prepared=True
- What: `bfp_round(..., prepared=True)` builds the round program once per (mesh, tiles, dtype, memory configs) and
  dispatches it by ttnn.bringup.run_prepared, the table's first page a value slot (as ckv_bfp4's row0). The writer
  takes the core's first tile and the table's first page as two runtime args (was one sum), so the page is one value
  for every core. Default (prepared=False) the same program apart from that argument split; same bytes.
- Why: deepseek_v41_flash_d_p lowbit phase 2 rounds the index keys and query every chunk (INDEX_K_FORMAT /
  INDEX_Q_FORMAT=bfp4): host time per call (DS41-135, P.7's pattern).
- Exactness: tests/unit/test_bfp_round.py::test_bfp_round_prepared (new outputs and in-place writes at other rows /
  tables equal generic_op byte for byte, prepared once); tests/unit 19 pass.
- Needed by: deepseek_v41_flash_d_p DS41-150 (lowbit phase 2)
- Files: ckv_bfp4.py, kernels/bfp_round_writer.cpp, tests/unit/test_bfp_round.py

### Options prefix and compact (2026-10-29)
- What: `ckv_bfp4(..., prefix=t)` (default None; not with `rounded`): a second bf16 TILE input whose rows go first, one
  call writing `[prefix | ckv]` at `[row0, row0 + m + n)` (new fork reader `kernels/ckv_bfp4_reader.cpp`: tile i <
  split from the prefix, else from ckv). `compact=True` on ckv_bfp4 and bfp_round (default False: the program before):
  the cores as merged rectangles (not one range per core), and no per-core runtime args: every arg is a common arg and
  the kernels take their share of bands / tiles from their logical core index (`kernels/ckv_share.hpp`, define
  `CKV_COMMON_GX` = the grid width; the same split as the host's per-core args); row0 / page0 is then a frozen common
  arg (in the prepared key: one prepared program per row0). The default path's programs, kernels and args are unchanged.
- Why: deepseek_v41_flash_d_p P.12 (LOWBIT_HOST, owner 2026-10-29 19:00): FIX.14's window blocks (two calls a layer,
  ~0.21 ms host each) and bfp_round (~0.5 ms) in a host-bound model. Isolated on the 8x4 (32 chips), host a call:
  a program with per-core args costs ~150 us at 120 cores (the command sequence carries them for each of 32 chips) vs
  46 us flat with none at any core count; merged ranges alone ~-40 us.
- Exactness: the same records / values: tests/unit/test_ckv_bfp4.py::test_ckv_bfp8_prefix_compact (one call vs the
  two-call default path and the host rule, on the bytes the block format defines: a block page's gaps are never
  written, stale L1, DS41-144) and test_bfp_round.py::test_bfp_round_compact (new and in place, vs the default path
  and the host rule, generic and prepared). tests/unit 51 passed (35 before, all unchanged + 16 new).
- Needed by: deepseek_v41_flash_d_p P.12
- Files: ckv_bfp4.py, kernels/ckv_bfp4_reader.cpp, kernels/ckv_share.hpp, kernels/ckv_bfp4_{writer,compute}.cpp,
  kernels/bfp_round_{writer,compute}.cpp, tests/unit/test_ckv_bfp4.py, tests/unit/test_bfp_round.py, README.md

### Test: compact with rounded=True on bfloat4_b row records (2026-10-30)
- What: no op change. tests/unit/test_ckv_bfp4.py::test_ckv_bfp4_compact_rounded (n 320 / 640 at row0 0, generic and
  prepared): records == the default path == the host rule, rounded output equal, the program prepares.
- Why: deepseek_v41_flash_d_p P.11 (CKV_PACK_BEFORE_GATHER) calls `ckv_bfp4(rows, local, 0, rounded=True,
  compact=True, prepared=True)` (each chip packs its own compressed rows), a combination no test covered. Fork tests
  tests/unit: 55 passed (51 before, unchanged).
- Needed by: deepseek_v41_flash_d_p P.11
- Files: tests/unit/test_ckv_bfp4.py

### max_grid: the op's cores inside a rectangle (deepseek_v41_flash_d_p FIX.15)
- What: option `max_grid` (ttnn.CoreCoord or (x, y), default None) on `ttnn.bringup.ckv_bfp4` and `bfp_round` (prepared and plain dispatch alike): every program of the op places its cores (and splits its work) inside (0, 0) .. (x - 1, y - 1) of the compute grid. Default: the device's whole grid, the call as before (same program, same hash).
- Why: agent rule 18 (owner 2026-10-30): a Galaxy chassis' power supply trips when a chip's current rises too fast (di/dt); no op may run on more than 110 of a chip's 120 Tensix cores. DeepSeek-V4.1 passes tt/cores.max_grid() = 11 x 10 on a Galaxy, None elsewhere.
- Measured: 8x4 Galaxy, one 5120-token chunk (ckv_bfp4 / bfp_round): 120 -> 110 cores a chip (tests/perf/test_core_audit.py in deepseek_v41_flash_d_p); per-op device time in that model's BREADCRUMBS FIX.15.
- Needed by: deepseek_v41_flash_d_p FIX.15
- Files: ckv_bfp4.py

### ckv_bfp4 `dynamic_row0` (2026-11-21)
- What: `ckv_bfp4(..., prepared=True, compact=True, dynamic_row0=True)`: the compact program's row0 (the writer's
  common arg 3) is a per-run COMMON value slot (prepare_program's common value slots, same date) instead of frozen:
  one program for every row0 with compact's host cost. Default False: the behaviour (and programs) before. The same
  bytes (compact's cores / splits, row0 written as before).
- Why: deepseek_v41_flash_d_p PB.9X: the history pack (tt/history_gather._pack_fixed, POS_DYNAMIC) packs fixed-size
  pieces at a per-chunk row0; prepared non-compact cost ~0.10-0.12 ms of host a call (36 calls a packed glued chunk),
  compact froze row0 (a program per row0: a build on fresh traffic).
- Tests: tests/unit/test_ckv_bfp4.py::test_ckv_bfp4_dynamic_row0 (single device: not run on the 8x4 Galaxy, agent rule
  19); on the 8x4 mesh: models/demos/deepseek_v41_flash_d_p/tests/packed/test_common_values_ops.py (bytes equal to
  the default prepared path at several row0, one program).
- Needed by: deepseek_v41_flash_d_p PB.9X (tt/history_gather._pack_fixed, setting COMMON_VALUE_SLOTS)
- Files: ckv_bfp4.py, tests/unit/test_ckv_bfp4.py, README.md, ../INDEX.md

### ckv_bfp4_rows: records straight from a ROW_MAJOR row tensor, runtime rows (deepseek_v41_flash_d_p MB.4)
- What: new entry point `ttnn.bringup.ckv_bfp4_rows(src, rows, src_row0, n, row0, max_grid=None)`: rows [src_row0,
  src_row0 + n) of a bf16 ROW_MAJOR [.., 512] tensor (one row a page; interleaved or ND-sharded, e.g. a served cache
  slab, its (slot, layer) b at row b R) -> bfloat4_b row records [row0, row0 + n). New reader
  kernels/ckv_bfp4_rows_reader.cpp (a band's 32 rows into cb 0); compute and writer behind the define CKV_ROWS_IN
  (compute: the band tilized into cb 18 by tilize_block, with the packer reconfigured to bf16 first and BH's DEST remap
  off around the tilize, then the existing copy / SFPU round / row-record pack; writer: per-core [rows, nb, row0]).
  Always prepared: one program per (mesh, src geometry incl. an ND-sharded shape, rows geometry, max_grid); src_row0,
  the band count and row0 are value slots (the same on every core), the bands split by the core index as ckv_share
  does, cores past the band count idle. ckv_bfp4 / bfp_round programs, kernels and args are unchanged without the
  define (the default path's sources compile as before).
- Why: deepseek_v41_flash_d_p MB.4 (owner 2026-11-21): the shipped POS_DYNAMIC=on history pack (MB.2) moved the
  served slab's rows by 4-core page copies + tilize + ckv_bfp4 in 2048-row pieces (no program a history length); at a
  1,024,000-token history +1.95 ms device and +5.45 ms host a chunk vs the slice path, growing with the history. One
  call a source reads, tilizes and packs in one program with no per-call build.
- Exactness: tests/unit/test_ckv_bfp4_rows.py (8x4 mesh, both chips checked): records == the host rule byte for byte
  for (src_row0, n, row0) = (0, 32, 0), (2112, 640, 96), (4096, 8192, 0), (1024, 4096, 4096), interleaved and
  ND-sharded sources ([1, 1, 16, 512] shards round-robin over the DRAM banks, as tt/served.alloc_served); == ckv_bfp4
  of to_layout(slice) (the tile path); rows outside untouched; one prepared program for all four calls; deterministic.
- Regression: the fork's tests/unit (test_ckv_bfp4.py, test_bfp_round.py) use the single-device `device` fixture and
  were not run on the Galaxy (agent rule 19: no single-card job on a mesh box); the default path's code is unchanged
  (new define only). Its model use (the compressed-KV pack of tt/compressor, P.11 / P.77) ran in MB.4's ladder.
- Cores: max_grid (110 a Galaxy chip; a data-movement + SFPU op, no matmul).
- Needed by: deepseek_v41_flash_d_p MB.4; brought to the batching branch by PB.MB4 (2026-11-21: every history pack,
  single-request and every packed segment's, through it; the common value slots there are prepared_program's PB.9X
  ones, the same `(k, 1 << 31 | i)` encoding, so no prepared_program change on that branch)
- Files: ckv_bfp4.py, __init__.py, kernels/ckv_bfp4_rows_reader.cpp, kernels/ckv_bfp4_compute.cpp,
  kernels/ckv_bfp4_writer.cpp, tests/unit/test_ckv_bfp4_rows.py, README.md; ttnn/ttnn/bringup/__init__.py (PYTHON_OPS)

### ckv_bfp4_rows as a native C++ op (2026-11-28, deepseek_v41_flash_d_p NC.5)
- What: ttnn.bringup.ckv_bfp4_rows is now the native C++ device op ttnn.ckv_bfp4_rows
  (ttnn/cpp/ttnn/operations/ckv_bfp4_rows; its reader / writer / compute and the shared headers copied to its
  device/kernels with an args header). Same kernels, cores, common runtime args and signature; one cached program per
  (src geometry, rows geometry, grid), a hit rewrites the addresses and src_row0 / n / row0. ckv_bfp4 and bfp_round
  stay the Python fork with their kernels in kernels/ (unchanged; kernels/ckv_round_bfp4.hpp is also included by
  rotary_embedding_indexed and unpack_fp8_rows). The pre-port Python route kept for tests only in generic/.
- Why: OWNER 2026-11-27 C++ port series; the history pack (deepseek tt/history_gather._pack_rows, POS_DYNAMIC=on) is
  the program the shipped path runs (OV-82: the plain ckv_bfp4 runs only in fixed-lane packed chunks and on the
  non-default bfp8 window / bfp4_rows table formats, so it was not ported).
- How: tt_ops_code_gen native_migrate (22.9 min, ported). It moved the whole kernels dir; kernels/ put back from
  8c35cf154d7 for the Python entries (DS41-402) and the C++ op's unused copies (bfp_round_*, ckv_bfp4_reader) dropped.
- Measured (8x4, tests/native/test_native_lowbit.py, models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/NC.5_layer.md): bit-identical to the Python route, 0 cache growth on fresh
  buffers with new rows / batch; host a call 58.7-62.7 -> 20.0-20.2 us; device equal (25.2 / 20.5 us).
- Files: ckv_bfp4.py, ttnn/cpp/ttnn/operations/ckv_bfp4_rows, generic/ (new, test only), README.md; ../INDEX.md;
  ttnn/cpp/ttnn-nanobind/__init__.cpp, ttnn/cpp/ttnn/operations/CMakeLists.txt.

### P1.8: the pre-port Python route removed (2026-12-01)
- What: `generic/` (the pre-port Python prepared route, kept for the NC op tests only) deleted; ckv_bfp4 / bfp_round's `prepared` option retired (accepted and ignored: every call builds its descriptor and runs it through main's ttnn.generic_op; `dynamic_row0` needs only `compact`); `_prepared`, `_prepared_round`, `_PREPARED`, `_mg_key`, `K_WRITER` / `WR_ROW0` / `RW_PAGE0` removed. Neither op runs on deepseek_v41_flash_d_p's shipped paths (P1.8 BREADCRUMBS).
- Why: owner 2026-12-01, deepseek_v41_flash_d_p P1.8: the prepared-program mechanism (ttnn.bringup.prepare_program /
  run_prepared) is removed; that route ran through it. The native C++ op is unchanged.
- Needed by: none (tests that compared against it: deepseek_v41_flash_d_p tests/native/test_native_lowbit.py, tests/woa (NC.1 only)).
- Files: generic/ (deleted), README.md, ckv_bfp4.py

### MN.1: the packer address modes set in the kernel (deepseek_v41_flash_d_p MN.1, 2026-12-02)
- What: `ckv_rows_pack::init` programs ADDR_MOD_0 (Z src +1), ADDR_MOD_1 (Y src +1, Y dst +1, Z src clear) and
  ADDR_MOD_2 (Y src +1, Z src clear) itself (`configure_addrmod`) instead of calling the LLK's
  `_llk_pack_untilize_configure_addrmod_`, whose slots the branch's cherry-pick of #59149 (PACR address modes) set to
  these values and main sets differently (main: ADDR_MOD_0 no Z step, ADDR_MOD_1 Y src only). Same values, so the
  same records. Both copies: this fork's `kernels/ckv_bfp4_compute.cpp` and the native op's
  `ttnn/cpp/ttnn/operations/ckv_bfp4_rows/device/kernels/ckv_bfp4_compute.cpp`.
- Why: OWNER 2026-12-02 (DS4.1 standalone: nothing of the branch's LLK edits; the LLK untouched).
- Behaviour: bit-identical (the MN.1 gate's cross-branch check: 0 diffs).
- Tests: the deepseek_v41_flash_d_p MN.1 gate on the 8x4.
- Files: `kernels/ckv_bfp4_compute.cpp`, `ttnn/cpp/ttnn/operations/ckv_bfp4_rows/device/kernels/ckv_bfp4_compute.cpp`
