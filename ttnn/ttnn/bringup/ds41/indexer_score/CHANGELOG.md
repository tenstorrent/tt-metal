# ttnn.bringup.ds41.indexer_score

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/indexer_score` (it stays for glm53 and hy4); `ring_indexer_score_dsa` is this copy's `ring_indexer_score` @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_indexer_score`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The non-ring `indexer_score_dsa` and `indexer_score_msa` entry points (API + bindings) and their unit tests (fp32_dest, key_stride), other models' cases, tests/source.yaml and its baseline (every carried source test used the non-ring frontend). The model's doc probes of this op (packed_glued, packed_onecall, owned_keys) are deleted: the copy always has lane_ranges / lane_rows / keys_gathered and 8 buffers. Left: the non-ring program factory (the device op's variant still selects it when there is no fused ring) and the tensor-start / index-cache arms (a later cleanup).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/indexer_score`.

### Diagnostic phase timers (IZ.1)
- What: `device/kernels/indexer_score_zones.hpp` (new): per-phase wall-clock cycle sums a RISC (compute: matmul passes,
  relu pack, matmul / mul mode sets, gate MAC, mask, block max, untilize, key / q waits, loop, unit count; reader: ring
  gate, cb_k reserve, DRAM read, multicast send wait / send / receive, fused start, loop; writer: strip, row writes),
  emitted once at each kernel's end as device-profiler timestamped data `IZ-<phase>`. Scopes added in
  compute_indexer_score.cpp, reader_indexer_score.cpp, writer_indexer_score.cpp. The ring factory adds the define
  `INDEXER_SCORE_ZONES` to the three kernels only when env `DS41_INDEXER_SCORE_ZONES=1` (diagnostic; read when the
  program is built), and the timers compile only under the device profiler (`PROFILE_KERNEL`). Off by default: the
  macros expand to nothing, the default program unchanged.
- Why: IZ.1 (overseer, deepseek_v41_flash_d_p): where the score's 22 ms a chunk at 1M goes inside the kernel. A
  per-tile DeviceZoneScopedN would overflow the profiler's 125-zone L1 buffer (~1500 score tiles a core at 1M).
- Default path check: `check_block_max_compute` on the 8x4 held mesh (model test wrapper
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_fork_check.py): 2 passed, scores and block maxes exact on 32
  chips.
- Measured (results/IZ.1_report.md): ~6900-7000 cycles a score tile; math: qk matmul 58 %, gate MAC 19 %, mode sets
  7.4 %, block max 7 % (1M); timers cost +1.3..+1.8 % of the span.
- Files: device/kernels/indexer_score_zones.hpp, device/kernels/{compute,reader,writer}_indexer_score.cpp,
  device/ring_indexer_score_dsa_program_factory.cpp.

### Transposed score tiles, the qk matmul at exact LoFi, bf16 relu tiles (IL.1)
- What: ring op options `qk_transposed`, `qk_lofi`, `qk_bf16` (default False: the program unchanged; hashed).
  qk_transposed: S^T = k q^T tiles (matmul_block in0 = keys -> srcB, in1 = q -> srcA, ct_dim = heads a DEST pass); the
  reader lays a q row out [Dt][heads] (define INDEXER_SCORE_QK_T), expands each gate column into the first row of a
  tile (row-broadcast gate multiply, MAC into DEST as the column form), builds transposed causal masks; compute copies
  each masked fp32 S^T tile to a bf16 [q, k] tile (unpacker transpose into srcA + datacopy + bf16 pack: the untilize's
  conversions) into a new CB (or the block max's bf16 tile CB), which the block max and the untilize read.
  qk_lofi (needs qk_transposed): the qk matmul's LLK init / MOP at LoFi (define INDEXER_SCORE_QK_LOFI), the rest at the
  compute config's fidelity. qk_bf16: cb_qk bf16. Refusals: qk_lofi without qk_transposed; qk_transposed off the fused
  ring DSA score or with k_chunk_size != 32.
- Why: deepseek_v41_flash_d_p IL.1 (overseer, IZ.1 fix 2; owner: scores bit-identical to the HiFi2 path at LoFi
  speed). In the default order the keys sit in srcA, which keeps 4 explicit mantissa bits at LoFi (K-30): plain LoFi
  (IL.0) truncates them (rel 3.9e-2). With q in srcA both operands fit LoFi.
- Bit identity: tests/unit/test_qk_transposed.py (8x4 held mesh via the model's tests/perf/test_il1_fork_check.py,
  bfp4 q / bfp8 keys, ratio 2 q 128 / ratio 2 q 32 / ratio 1 q 64, 4 starts, 32 chips): qk_lofi == HiFi2 transposed bit
  for bit; transposed vs the default call: 0 of 42M scores differ, the same -inf positions; block maxes == torch's max of
  the written scores; deterministic. Model shapes (tests/perf/test_il1_qk_probe.py, 131072 / 1024000): 0 bytes differ
  from the default HiFi2 call, scores and block maxes. FPU note (tests/perf/test_il1_fpu_order_probe.py): with an
  exponent spread the fp32 in-tile sums of the two operand orders differ in the last bit (17347 / 262144, rel 3.3e-8);
  only bf16 outputs are equal.
- Measured: README Measured (qk_transposed). The default path: check_block_max_compute on the 8x4 held mesh, exact.
- Core map (rule 18): unchanged: the score (matmul) cores within max_grid (11 x 10 = 110 on the Galaxy), the gather
  workers past it (or none with keys_gathered); one more bf16 CB of QC x KC tiles a core without block_max_compute.
- Needed by: deepseek_v41_flash_d_p IL.1 (INDEXER_QK_LOFI).
- Files: device/indexer_score_device_operation{.cpp,.hpp,_types.hpp}, device/ring_indexer_score_dsa_program_factory.cpp,
  device/kernels/{compute,reader}_indexer_score.cpp, indexer_score_nanobind.cpp, tests/unit/test_qk_transposed.py.

### Option qk_bf16 removed (LC.1)
- What: the ring op option `qk_bf16` (cb_qk staged bf16 instead of the accumulator format) is gone: the attribute, its
  program hash entry, the API / nanobind argument and its factory branch (cb_qk is the accumulator format again, as
  with qk_bf16 False). No kernel code was specific to it (the compute kernel reconfigures from the CB formats).
  tests/unit/test_qk_transposed.py: the bf16-tile checks removed; the block-max case now runs on the fp32-staged
  transposed path (qk_transposed + qk_lofi).
- Why: OWNER 2026-12-07 (deepseek_v41_flash_d_p LC.1): unused (IL.1 measured no gain: LoFi is unpacker-bound).
- Bit identity: the shipped call (qk_transposed + qk_lofi) and the default HiFi2 call keep their programs (qk_bf16 was
  False on both); results/LC.1_report.md has the byte check at 131072 / 1024000.
- Needed by: deepseek_v41_flash_d_p LC.1.
- Files: device/indexer_score_device_operation{.cpp,.hpp,_types.hpp}, device/ring_indexer_score_dsa_program_factory.cpp,
  indexer_score_nanobind.cpp, tests/unit/test_qk_transposed.py, README.md.

### kernel_lib copies (MT.1)
- What: compute_indexer_score.cpp includes ds41/common/kernel_lib/reduce_helpers_compute.hpp (ds41_compute_kernel_lib::reduce); the reader keeps main's reduce_helpers_dataflow.hpp (the functions it calls are identical on main).
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: device/kernels/compute_indexer_score.cpp

### qk_transposed with the writer epilogues: test case (IL.2)
- What: no op change. tests/unit/test_qk_transposed.py case 6: qk_transposed + qk_lofi with block_keys 8 and
  block_max_out fp32 + block_max_pin (scores unchanged, the maxes = torch's of the written scores, +inf on the own
  block) and with block_bias (0 blocks unchanged, -inf blocks -inf). README: measured numbers and the epilogue note.
- Why: OWNER 2026-12-07 (deepseek_v41_flash_d_p IL.2): the candidate source and the re-index layers call the
  transposed exact-LoFi score with those epilogues (setting INDEXER_QK_LOFI_ALL).
- Needed by: deepseek_v41_flash_d_p IL.2.
- Files: tests/unit/test_qk_transposed.py, README.md.

### Rebased onto main @ 05a10441d31 (IX.4)
- What: the fork's files are main's `ttnn/cpp/ttnn/operations/experimental/indexer_score` @ `05a10441d31`
  (fork_op.py's mechanical rewrite) plus the DS41 deltas, a 3-way merge (base = main @ `d8954a394ca`, the fork's last
  sync, P1.6a). Main's commits since: 97eb17ea4a7 (#67984: one fence write per DRAM bank; the BH bcast-col custom off
  ADDR_MOD_6/7, an LLK change already in the tree), 61fd5d7e541 (#68916: the q.kT pass as one matmul_block_k on the BH
  row MOP, bit-identical), 6deb5cca2b5 (#68623: `block_max_output` / `block_max_from_length`: the compute kernel pools
  each row's 32-key block maxima, block_maxima_pool.hpp; the writer sends them over the NoC to per-core L1 slices
  written as one DRAM run a row; LogicalRuns in the writer), 5a110567cd8 (accessor cleanup).
  Merge decisions: (a) PB.FBM's `block_max_compute` (compute-kernel row maxes, strip-major bf16 output) KEPT next to
  main's `block_max_output` (the same job): measured, main's is +0.7..+0.9 ms a call slower at DeepSeek-V4.1's k chunk
  32 (1M, 8x4; one 2-byte NoC write a query row a unit), so the model's default stays block_max_compute until the
  owner decides (INDEXER_BLOCK_TOPK; results/IX.4_report.md). (b) qk_transposed (IL.1) with block_max_output: main's pool and the untilize read the
  transposed-back bf16 [q, k] tiles (cb_qkt) instead of the fp32 accumulator (exact: the maxima of the written bf16
  scores, DS41-389; the accumulator holds S^T there); with block_max_compute the PB.FBM row reduce runs first, as before. (c) the writer's block epilogue (block_keys 8: fp32 block_max_out
  + pin, block_bias; IL.2) on main's LogicalRuns (EpFragments filled from them); its CT args after main's maxima
  accessor, its common args after main's maxima words (named CT arg `ep_arg0`), the PB.7C range table last.
- Checks: scores byte-identical to the committed fork in every probe form (ring / single / 4x2k at 131072 and
  1024000, candidate / re-index epilogues; tests/perf/test_ix4_probe.py); tests/unit/test_block_max_output.py (new:
  main's maxima exact on the transposed path, within 1 ulp on main's path), test_qk_transposed.py and
  test_block_max_compute.py through the model's tests/perf/test_il1_fork_check.py on the 8x4 held mesh.
  (d) the q.kT matmul: main's matmul_block_k row MOP on the default path; qk_transposed keeps its own LoFi matmul.
- Why: OWNER 2026-12-14 (agent rule 24): every fork of a main op = latest main + a thin diff.
- Needed by: deepseek_v41_flash_d_p IX.4.
- Files: device/indexer_score_device_operation{.cpp,.hpp,_types.hpp}, device/indexer_score_program_factory.cpp,
  device/ring_indexer_score_dsa_program_factory{.cpp,.hpp}, device/indexer_score_host_common.hpp,
  device/kernels/{compute,reader,writer}_indexer_score.cpp, device/kernels/block_maxima_pool.hpp (main's),
  tests/unit/test_block_max_output.py (new), tests/unit/test_held_mesh.py,
  device/kernels/{indexer_ring_schedule,indexer_score_cb,indexer_score_common,indexer_score_runtime_args}.hpp
  (main's), device/kernels/indexer_score_zones.hpp, indexer_score_nanobind.cpp.

### main's block maxima writer sends batched runs; block_max_compute removed (MW.1)
- What: (1) writer_indexer_score.cpp (main's `block_max_output` path): a slice slot holds its maxima entry-major per
  q-row tile, `[q_row][entry][32 rows]` (an entry's 32 row maxima = one 64-byte run); `send_block_maxima` stages a
  unit's runs with 32-bit copies of the pooled rows 0-15 / 16-31 and sends each run of consecutive entries as one
  write a slice core (main: one 2-byte NoC write a query row a unit at k chunk 32); `write_slice` turns the slot into
  row-major rows (`slot_rows_to_stage`: rows r, r + 1 of two entries = two 32-bit loads and stores; 8 rows a stage,
  two stages) and writes main's DRAM rows unchanged; the posted-write fence restages its rows the same way. The
  slices are sized by the runtime valid length (`block_max_slice_entries(min(kv_len, T), lanes)`, every core alike),
  so a short history spreads over every lane instead of the first few. ring factory: the writer scratch sized by
  `indexer_ring_schedule::block_max_scratch_bytes(KC, slice entries)` (CT arg 11, now `block_max_scratch_bytes`);
  indexer_ring_schedule.hpp: `block_max_stage_rows`, `block_max_scratch_bytes`. Output bytes unchanged (DS41-389
  exact under qk_transposed; tests/unit/test_block_max_output.py, test_qk_transposed.py case 4).
  (2) PB.FBM's `block_max_compute` (I2) removed: the compute kernel's row-max reduce, the reader's scaler, the writer's
  strip-major copy, its CBs / defines / validation / hash entry and the `block_max_compute` argument;
  tests/unit/test_block_max_compute.py deleted; test_qk_transposed.py case 4 checks main's `block_max_output` instead;
  test_held_mesh.py runs test_block_max_output's checks only.
- Why: OWNER 2026-12-15 (deepseek_v41_flash_d_p MW.1): one maxima mechanism, main's; the fix is the upstream PR of
  main's writer. Measured (8x4, model shapes, tests/perf/test_mw1_probe.py): the score with main's maxima 6.40-6.55 ->
  5.77-5.94 ms a call at 1M, 1.10-1.16 -> 1.00-1.08 at 131k; score + maxima + block top-k at parity with
  block_max_compute + block_max_bf16 at every shape (-0.05..+0.013 ms a call), so block_max_compute went.
- Needed by: deepseek_v41_flash_d_p MW.1.
- Files: device/kernels/writer_indexer_score.cpp, device/kernels/compute_indexer_score.cpp,
  device/kernels/reader_indexer_score.cpp, device/kernels/indexer_ring_schedule.hpp,
  device/kernels/indexer_score_common.hpp, device/ring_indexer_score_dsa_program_factory.cpp,
  device/indexer_score_device_operation{.cpp,.hpp,_types.hpp}, indexer_score_nanobind.cpp, README.md,
  tests/unit/{test_block_max_compute.py (deleted), test_qk_transposed.py, test_held_mesh.py, test_block_max_output.py}.

### The transposed score's gate MAC as one blocked call a score tile (IX.7; from IX.6)
- What: with `qk_transposed` (define INDEXER_SCORE_QK_T) the compute kernel's `mul_accum_chunk` does a score tile's gate
  MAC through `device/kernels/indexer_gate_mac_rows.hpp` instead of one `mul_tiles_bcast_rows` a head: one unpack context
  for every head, a head's fp32 relu tile unpacked whole into SrcA, the gate tile's first row of faces into SrcB, and the
  same ELWMUL row-broadcast instructions in the same head and fidelity order. Always on (no option, no attribute, no
  hash entry); the non-transposed path is unchanged.
- Why: OWNER 2026-12-16 (deepseek_v41_flash_d_p IX.7): removes work by construction with identical bytes.
- Measured (IX.6, 8x4, the model's dynamic glued call, 256 rows, q 128): 0 score / block-maxima bytes differ on every
  chip; -2.3 / -1.5 % a call at 1M (steady / resumed), 0 at 131k / 262k (the gate MAC is FPU-bound).
- Needed by: deepseek_v41_flash_d_p IX.7.
- Files: device/kernels/indexer_gate_mac_rows.hpp (new), device/kernels/compute_indexer_score.cpp, README.md.
