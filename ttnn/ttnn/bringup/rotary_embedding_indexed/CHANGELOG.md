# rotary_embedding_indexed (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/rotary_embedding_indexed`
- Source SHA: `d2dc8639a5fa9c21c60a52cfd3f01619ceb1d592`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.deepseek_prefill.*`)
- Forked for: deepseek_v41_flash_d_p P.5
- Used by: deepseek_v41_flash_d_p

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_rotary_embedding_indexed`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### uniform: one program for the mesh
- What: new argument `uniform` (scalar form, default False = the source's one program per mesh coordinate). When it
  is True, `create_mesh_workload` builds one program per coordinate range, at the range's first coordinate. It is in
  `compute_program_hash`. `validate_runtime_args` (miss and hit) refuses it with a metadata tensor, with
  kv_actual_global != 0, or with seq_subshard_axis. Kernels unchanged.
- Why: the stock op builds 32 programs on an 8x4 mesh (`my_sp_coord` is a compile-time arg), and every hit updates
  all 32. With per-chip pre-sliced cos / sin and kv_actual_global 0, update_idxt is 0 on every chip, so the programs
  are identical. Host time on 8x4 goes from 101 to 52 us a call. DeepSeek-V4.1 makes 136 calls a chunk: warm wall
  438.6 -> 399.7 ms (median of 6, same process). Output byte-identical.
- Needed by: deepseek_v41_flash_d_p P.5 (ROPE_UNIFORM_PROGRAM)
- Files: device/rotary_embedding_indexed_device_operation.{hpp,cpp}, rotary_embedding_indexed.{hpp,cpp},
  rotary_embedding_indexed_nanobind.cpp, tests/unit/test_uniform.py, tests/source.yaml, tests/source_baseline.json

### output_tensor: write a caller's output buffer (2026-10-30)
- What: `output_tensor=` (scalar form only, default None = the op allocates its output, unchanged): the op writes that tensor, whose spec must be exactly the output spec (checked on every call, miss and hit), and returns a tensor of its buffer. Not the input. Kernels and programs unchanged; outputs byte-identical to the allocating call.
- Why: each call allocated its output (~35 us of host). The model passes load-time buffers at the call sites whose
  output is read and dropped inside the layer. Measured: rotary_embedding_indexed 69.1 -> 50.8 us of host a call (8x4, 136 calls a chunk).
- Tests: `tests/unit/test_output_tensor.py` passed on the 8x4 (with the fork's uniform tests: 14 passed). Regression: unit 22 passed / 44 skipped, source 9 passed.
- Needed by: deepseek_v41_flash_d_p P.16 (FORK_OUT_BUFFERS, 2026-10-30)
- Files: `rotary_embedding_indexed.{hpp,cpp}`, `rotary_embedding_indexed_nanobind.cpp`, `device/rotary_embedding_indexed_device_operation.{hpp,cpp}`, `tests/unit/test_output_tensor.py`

### max_grid: the op's cores inside a rectangle (deepseek_v41_flash_d_p FIX.15)
- What: option `max_grid` (ttnn.CoreCoord, default None) on `ttnn.bringup.rotary_embedding_indexed`: every program of the op places its cores (and splits its work) inside (0, 0) .. (x - 1, y - 1) of the compute grid. Default: the device's whole grid, the call as before (same program, same hash).
- Why: agent rule 18 (owner 2026-10-30): a Galaxy chassis' power supply trips when a chip's current rises too fast (di/dt); no op may run on more than 110 of a chip's 120 Tensix cores. DeepSeek-V4.1 passes tt/cores.max_grid() = 11 x 10 on a Galaxy, None elsewhere.
- Measured: 8x4 Galaxy, one 5120-token chunk (rotary_embedding_indexed): 120 -> 110 cores a chip (tests/perf/test_core_audit.py in deepseek_v41_flash_d_p); per-op device time in that model's BREADCRUMBS FIX.15.
- Needed by: deepseek_v41_flash_d_p FIX.15
- Files: device/rotary_embedding_indexed_device_operation.cpp, device/rotary_embedding_indexed_device_operation.hpp, rotary_embedding_indexed.cpp, rotary_embedding_indexed.hpp, rotary_embedding_indexed_nanobind.cpp

### chain mode: input_heads, ROW_MAJOR in / out, output_dtype, group_heads (deepseek_v41_flash_d_p P.22)
- What: new scalar-form options `input_heads`, `output_layout`, `output_dtype`, `group_heads`, and a ROW_MAJOR input;
  any of them selects a second device operation (`device/rope_chain_device_operation.{hpp,cpp}`, a ProgramDescriptor
  factory, one program per mesh range, common runtime args only, addresses patched on hits) with its own kernels
  (`device/kernels/chain/`: reader, writer, compute). Heads read in place from a [B, 1, S, H W] TILE input; a
  ROW_MAJOR input tilized in compute; the RoPE region by rotary_embedding_llama's arithmetic step for step; the head's
  tiles assembled in the output format (bfloat8_b with bfp8_pack_precise = ttnn.typecast; bfloat4_b after the
  bfp_round SFPU round to nearest even); ROW_MAJOR output untilized in compute; grouped output pages for wo_a. Default
  (no option, TILE input): the existing program, unchanged.
- Why: DeepSeek-V4.1's three RoPE chains (attention q: nlp_create_q_heads_split -> rope -> untilize; attention output:
  to_layout -> inverse rope -> nlp_concat_heads -> typecast bfp8; indexer q: split -> rope -> bfp_round) were 2-3
  extra launches each over the same data (opportunities report #2, #4: ~7.7 ms device / ~15 ms host a chunk).
- Measured: bit-identical to the unfused chains on 8x4 (every chip, miss and hit); q chain host 259.9 -> 61.4 us a
  call; model warm wall 273.8 -> 250.1 ms a chunk (median of 3, same process, bit-identical output).
- Tests: `tests/unit/test_chain.py` (8 passed on the 8x4, 2026-10-31). Fork regression not run (OV-25: task F.1).
- Needed by: deepseek_v41_flash_d_p P.22 (ROPE_CHAINS)
- Files: `device/rope_chain_device_operation.{hpp,cpp}`, `device/kernels/chain/{reader_rope_chain,writer_rope_chain,
  compute_rope_chain}.cpp`, `device/kernels/chain/chain_share.hpp`, `rotary_embedding_indexed.{hpp,cpp}`,
  `rotary_embedding_indexed_nanobind.cpp`, `CMakeLists.txt`, `tests/unit/test_chain.py`

### Upstream sync to source @ `107f838f379` (2026-11-05): full sync, row_major_output (#63498)
- What: a 3-way merge per file (base = fork_op.py's mechanical copy of the source @ `6b80daf43e3`, the fork point:
  the fork was taken @ `d2dc8639a5f`, a bring-up branch commit whose source equals `6b80daf43e3`'s; upstream = the same
  copy @ `107f838f379`; ours = this fork). 2 files merged clean, 5 had conflicts. Taken:
  - `c86eb2dc690` #63498 (feature, default off): `row_major_output` (bool) on both forms: `[concat_prefix | rotated]`
    written row-major, untilized by the shared rotary_embedding_llama compute kernel under `ROW_MAJOR_OUTPUT` (reader
    fetches the prefix tiles, writer writes 32 rows a tile row; new prefix / rows DFBs; validation: concat_prefix,
    rotary_offset 0 over the whole width, prefix width a multiple of rotary_dim, bf16, unpadded, interleaved);
  - `19da1202a49` #62567: `buffer() != nullptr` -> `is_allocated()` in validation;
  - `63d3999b542` #55962 (deferred spec-factory compile): already in the fork (the source at `6b80daf43e3` had the same
    lines), nothing to take.
- Conflicts (5), all API-shaped (upstream appended `row_major_output` where the fork had appended its options),
  resolved as upstream's code with the fork's options kept:
  - `rotary_embedding_indexed.{hpp,cpp}` (scalar form) and `rotary_embedding_indexed_nanobind.cpp`: `row_major_output`
    goes last, after the fork's `uniform, output_tensor, max_grid, input_heads, output_layout, output_dtype,
    group_heads` (their C++ positions unchanged); keyword `row_major_output` in Python. The tensor form merged clean
    (it has no fork options). Chain mode refuses `row_major_output` (it already refuses concat_prefix, which
    row_major_output needs; chain mode's `output_layout=ROW_MAJOR` is the no-prefix row-major output).
  - `device/rotary_embedding_indexed_device_operation.{hpp,cpp}`: attribute `row_major_output` after the fork's
    `uniform` / `max_grid`; both `uniform` and `row_major_output` in the program hash; the prim takes
    `concat_prefix, row_major_output, uniform, output_tensor, max_grid`.
- Behaviour: none with the option off (the define ROW_MAJOR_OUTPUT=0 is new in the reader / writer / compute
  defines; the compiled code is the same: the shared rotary_embedding_llama compute kernel reads `prefix_Wt` only
  under it). Untested: row_major_output with the fork's `uniform` / `max_grid`.
- Files: rotary_embedding_indexed.{hpp,cpp}, rotary_embedding_indexed_nanobind.cpp,
  device/rotary_embedding_indexed_device_operation.{hpp,cpp}, device/kernels/dataflow/{reader_rotary_embedding_indexed_interleaved_start_id,writer_rotary_embedding_indexed}.cpp; README.md (option)

### 2026-12-01: `uniform` option removed, its one program automatic (deepseek_v41_flash_d_p P1.4)
- What: the opt-in `uniform` (bool) is gone from the scalar form's signature (C++ and Python). The prim sets the
  attribute itself: `uniform = !metadata && kv_actual_global == 0 && !seq_subshard_axis` (the exact condition the
  option required), so those calls build one program per mesh coordinate range and every other call keeps the
  per-coordinate programs. The attribute stays in the program hash (a kv_actual_global != 0 call never hits a
  one-program workload; kv_actual_global itself is a patched runtime value) and the miss / hit validation stays.
- Why: OWNER 2026-11-30 Phase 1 step 4 ("drop RoPE's uniform option: main #64703, one program per mesh, covers it").
  This fork is not re-synced with #64703 yet (that is Phase 1 step 5): dropping the option with no replacement
  would put every DeepSeek-V4.1 rope_stock call back on 32 programs (~101 vs ~52 us of host a call, 136 calls a
  chunk, README Measured). Automatic gives #64703's API (no option) and keeps the host cost until the re-sync.
- Behaviour: same programs and bytes for every former `uniform=True` call; a former `uniform=False` call with
  kv_actual_global 0 (scalar, no subshard) now gets one program instead of 32 (same kernels and args; the programs
  were identical, test_uniform_matches_stock).
- `max_grid` stays (deepseek_v41_flash_d_p passes it only inside its gather-hide sub-device regions since P1.4).
- Tests: tests/unit/test_uniform.py (refusal test removed: nothing to refuse; the option arg dropped),
  tests/unit/test_output_tensor.py (uniform parametrization dropped), tests/unit/test_chain.py (uniform=True dropped;
  the retired forks' nlp_create_q_heads_split / nlp_concat_heads -> the stock ttnn.experimental ops). Run on the 8x4:
  see deepseek_v41_flash_d_p BREADCRUMBS P1.4.
- Files: rotary_embedding_indexed.{hpp,cpp}, rotary_embedding_indexed_nanobind.cpp,
  device/rotary_embedding_indexed_device_operation.{hpp,cpp}, tests/unit/{test_uniform,test_output_tensor,
  test_chain}.py, README.md, ../INDEX.md.

### Upstream sync to source @ `d8954a394ca` (2026-12-01, deepseek_v41_flash_d_p P1.5c): full sync, #64703
- Method (rebase-bringup skill section 3): base = fork_op.py's mechanical copy (rewrite + isolate_namespaces on a
  `git archive`, DS41-419) of the source @ `107f838f379` (the last sync, no skipped commits); upstream = the same copy
  of the source @ the rebased HEAD = `d8954a394ca` + the branch's carried #55962 cherry-pick (`b684f532c7d`: main lost
  the up-front-compile defer when #65553 rewrote the call; the branch re-applies it, and the fork already had it).
  `107f838f379` is not an ancestor of main; its only source commit main lacks is that #55962. 3 files changed upstream.
- Taken: `9e451790929` #64703 (one program for the whole mesh: the reader's SP / subshard index from a compile-time
  chip table indexed by the fabric chip id, `chip_position.hpp`; `chip_lookup_table` / `chip_mapping_hash` in
  create_mesh_workload and the hash; `override_runtime_arguments` skips the patch when the addresses and
  kv_actual_global repeat, kept on the first program's SharedVariables::applied_run_args, never while recording a
  command list); `738fbb8b221` #65553 (Metal 2.0 program API stable: `Program(mesh, spec, defer)`,
  `update_program_run_args(ValidationMode)`, already ported by hand in P1.1); `7c5d6b064ea` #63424 / `eaaac823501`
  #67012 (header moves; already in the fork by hand, the merge added `workload/mesh_workload.hpp`).
- Merge: reader kernel and device_operation.hpp clean; device_operation.cpp 4 conflicts, resolved: includes (both),
  hash (the fork's max_grid term and upstream's chip_mapping_hash), create_mesh_workload (upstream's chip table in place
  of the fork's `uniform` branch), a comment (upstream's).
- Dropped: the fork's `uniform` attribute (automatic since P1.4) and its validation / hash term: #64703 covers every
  call (also metadata / kv_actual_global != 0 / seq_subshard_axis) with one program when fabric is up. Without fabric
  routing tables, one program per chip (upstream's rule).
- By hand (DS41-419): `chip_lookup_table` / `chip_mapping_hash` qualified `::ttnn::operations::experimental::
  deepseek_prefill::` (fork_op moves the op's namespace). Grep after the merge: no new `prim::bringup::` (the 3 hits are
  the fork's own `ttnn::prim::bringup` prims, as before) and no `bringup::bringup`; no fork `#ifdef` in the merged
  reader (DS41-420 checked).
- Kept: chain mode (rope_chain_device_operation + device/kernels/chain/, untouched: its own descriptor op, one program
  per range, no chip-dependent args), `output_tensor`, `max_grid` (the model passes it inside gather-hide regions,
  DS41-382), `row_major_output`.
- Behaviour: values unchanged (my_sp_coord only offsets the cos / sin rows when kv_actual_global != 0; the model passes
  0). Calls that had per-chip programs (kv_actual_global != 0, metadata, subshard) now get one; no model call does.
- Tests: deepseek_v41_flash_d_p tests/test_rope_resync.py on the 8x4 (the unit tests' bodies at chunk 8192 / 5120 rows):
  every rope_stock site == the stock op and the torch reference, repeats / max_grid 11 x 10 / output_tensor
  bit-identical, chain mode == the unfused chains; host a cached call 40.1 us (P1.4's automatic uniform: ~52 us).
- Files: device/rotary_embedding_indexed_device_operation.{hpp,cpp},
  device/kernels/dataflow/reader_rotary_embedding_indexed_interleaved_start_id.cpp, README.md, ../INDEX.md.

### Brought to model_bringup (2026-12-01, deepseek_v41_flash_d_p MB.P9)
- What: the batching branch's Phase 1 step 5c for this fork (580b475f177), brought to model_bringup in MB.P9's one
  batch (OWNER 2026-11-30 Phase 1 step 9): the entries above taken as is (the `uniform` option is gone: one program a mesh automatically).
- Why: one fork state on both branches (op maintenance only; the single-request path runs the same op code at 8192).
- Needed by: deepseek_v41_flash_d_p MB.P9 (model_bringup)
- Checked: tests/test_rope_resync.py on the held mesh; the MB.P9 gate.
