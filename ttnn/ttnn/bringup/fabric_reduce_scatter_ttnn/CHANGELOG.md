# fabric_reduce_scatter_ttnn (ttnn.bringup.fabric_reduce_scatter, Python op)

- Source: `ttnn/ttnn/operations/examples/fabric_reduce_scatter` on `mstaletovic/mimo-v2-dp` @ `b45a923d73c`. New op: no
  TTNN source on this tree (no upstream tests to carry).
- Python: `ttnn.bringup.fabric_reduce_scatter` (PYTHON_OPS in `ttnn/ttnn/bringup/__init__.py`), planned with
  the Python fabric_all_gather's `plan()` (`fabric_all_gather_py.py`, in this folder since 2026-11-06).
- Used by: glm53_flash_d_p (tt/common.py:scatter_rows, tt/kda_attention.py, tt/experts_ag.py); deepseek_v41_flash_d_p (tt/ccl.py, CCL_IMPL=fabric, P.5)
- Tests: `tests/unit/` (the op's own suite); model cases `tests/test_fabric_reduce_scatter_ttnn.py`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Tests: fork test suite with glm53_flash_d_p cases (O.1, 2026-10-13)
- Model-case suite `tests/cases.py`, `tests/reference.py`, `tests/test_fabric_reduce_scatter_ttnn.py`: GLM's two calls (full-mesh snake ring, and axis 1), vs a float64 sum, plus determinism. No op change.

### Exact fp32 adds, column blocks, a load-time prepare and a descriptor cache (deepseek_v41_flash_d_p P.5, 2026-10-18)
- What: four opt-in additions, every default = the previous program and behaviour (the off path builds the same kernel
  sources, compile-time / runtime arguments, CBs and compute config as before):
  - `exact_fp32_add=False`: True = FLOAT32 partials only; the port and final cores' compute kernel
    (`_EXACT_ADD_COMPUTE`) unpacks every operand straight into an fp32 DEST (UnpackToDestFp32 on c_0 / c_1 / c_2,
    fp32_dest_acc_en) and adds on the SFPU (`add_binary_tile`), so each add is one IEEE fp32 rounding; the ring
    pass-through copy is exact too. Same chunk schedule and runtime arguments as `_ADD_COMPUTE`.
  - `dim=2`: 3 = blocks of columns (input [1, 1, S, G Wb], chip p gets columns [p Wb, (p+1) Wb) of the sum, as
    ttnn.reduce_scatter(dim=3)); only the readers' input reads are remapped (`_col_reader`: block-local page
    q = r Wb + c -> input page r Wt + j Wb + c, read page by page); scratch, output and counters stay block-local.
  - `prepare(mesh, cluster_axis=, topology=, num_links=, scheme=, placement=)`: builds (and caches) the plan and the
    global semaphores, incl. the one-time `synchronize_device`, so a model can do it at load time instead of in its
    first forward pass (fabric_reduce_scatter calls it; same caches as before).
  - `cache_descriptors=False`: True = an LRU (512) of mesh program descriptors keyed by the group configuration, dim,
    exact_fp32_add, the counters' addresses, dtype, page size, padded shapes and the input / scratch / output buffer
    addresses: the Python descriptor build (0.655 ms of 0.85 ms host per call, 2x2, [1024, 5120] fp32) is skipped
    when a steady-state loop's allocations repeat; generic_op ~0.1 ms.
- Why: the default adds use the FPU (`add_tiles`) at the default compute config (fp32 DEST off): on fp32 partials the
  sum is rel 3.3e-3 off the float64 sum (randn x 2^U[-12, 12], 2x2, tests/unit/test_fabric_rs_exact_fp32.py),
  bf16-level, not even TF32 (K-30). DeepSeek-V4.1's TP partial sums must be exact fp32 (today: all_gather + SFPU
  ttnn.add, then mesh_partition to the chip's hidden columns); with both options one call replaces that chain:
  [1024, 5120] fp32 over axis 1 of 2x2, device 0.150 ms at 4 links (0.235 at 2) vs 0.668 ms for the stock chain,
  bit-identical to it.
- Tests: `tests/unit/test_fabric_rs_exact_fp32.py` (7 cases, 2x2): pairs on axis 0 / 1 x rows / columns bit-identical
  to torch's fp32 a + b and to all_gather + ttnn.add (rel vs float64 2.5e-8), the default FPU path on the same inputs
  not bit-exact (rel 3.3e-3; the negative control of the checker); the whole mesh (snake line of 4, three adds) within
  3 fp32 roundings of the float64 sum (worst 0.95 / 0.93 of the bound; FPU path 8.2e4 x the bound); refusals (bf16
  with exact_fp32_add; 32 columns over 2 chips with dim=3).
- Needed by: deepseek_v41_flash_d_p P.5 (tt/ccl.py, CCL_IMPL=fabric: sum_cols = dim 3 + exact; tp_sum = dim 2 +
  exact + fabric_all_gather; prepare at load; cache_descriptors=True)
- Files: fabric_reduce_scatter.py, __init__.py (exports prepare), tests/unit/test_fabric_rs_exact_fp32.py

### program_hash: a custom program hash on the cached descriptors (deepseek_v41_flash_d_p P.19, 2026-10-22)
- What: opt-in `program_hash=False` (needs `cache_descriptors=True`). True: `_fast()` = the same checks, scratch,
  descriptor (create_mesh_program_descriptor, new keyword `hash_key=None`) and generic_op call, but each chip's
  ProgramDescriptor carries `custom_program_hash = hash(salt, key, chip)`, key = everything the program depends on
  except the buffer addresses (group configuration, dim, exact_fp32_add, counters, dtype, page size, padded shapes;
  addresses are runtime arguments, which generic_op patches on a program-cache hit either way), so generic_op skips
  hashing the inline kernel sources, CBs and semaphores of 4 programs on every call; the plan lookup is one dict hit
  (`_FAST_PREP`), and its descriptors are cache entries of their own (dkey + "hashed"). Default False: unchanged.
- Why: host cost per call. 2x2 p150, [1024, 10240] bf16 dim 3 (300 calls, host only, steady state): 0.179 -> 0.134
  ms; generic_op alone on the cached descriptor 0.106 -> 0.083 ms. In the DeepSeek-V4.1 model (33 calls a chunk under
  GLUE_FOLD): 0.305 -> 0.271 ms a call (the model's own host profile, generated/ds41_p19/test_hostsec.py).
- Tests: `tests/unit/test_fabric_rs_program_hash.py` (2x2: both axes x rows / columns x bf16 / exact fp32:
  bit-identical to the default and cache_descriptors paths, deterministic, every hashed program has a custom hash, an
  input in fresh buffers gives 2x the output exactly on the reused program; program_hash without cache_descriptors
  refused). Regression, option off (2026-10-22, 2x2): tests/unit 19 passed / 13 skipped (the 2x4-only files; 9 of the
  passes new), model cases 2 passed (no earlier full-suite count recorded).
- Needed by: deepseek_v41_flash_d_p P.19 (tt/ccl.py, setting GLUE_FOLD).
- Files: fabric_reduce_scatter.py, tests/unit/test_fabric_rs_program_hash.py

### Tests: deepseek_v41_flash_d_p cases (O.1, 2026-10-23)
- What: 6 random-input cases for the calls deepseek_v41_flash_d_p makes (tt/ccl.py sum_cols / tp_sum, 2x2 mesh-row
  groups, num_links 4, cache_descriptors + program_hash, dim 2 and dim 3, bf16 FPU adds and one exact_fp32_add fp32
  call); the test passes dim / exact_fp32_add / cache_descriptors / program_hash, a `noise` case checks rel L2 against
  fork_cases.noise_limit (F139; measured 1.80e-3 vs limit 3.6e-3: one bf16 rounding), the exact case bit for bit vs
  torch's fp32 a + b (0 differences). reference.py: `dim`, `blocks`. No op change.
- Why: task O.1, every call a model makes to a fork gets a case.
- Needed by: deepseek_v41_flash_d_p O.1
- Files: tests/cases.py, tests/reference.py, tests/test_fabric_reduce_scatter_ttnn.py

### Rebase onto llk_helper_library 6b80daf43e3: kernel API port (2026-10-27)
- What: the inline default bf16 add kernel: `binary_op_init_common` -> `compute_kernel_hw_startup`, `add_tiles_init`
  -> `add_init` (#57797, 1:1); the inline port sender includes `hostdev/fabric_edm_packet_header.hpp` (#60172). The
  exact-fp32 kernel is unchanged. Kernel source changes, so cached descriptors and `program_hash` values change.
- Why: both kernels no longer compiled on the new base.
- Needed by: rebase 2026-10-27
- Files: `fabric_reduce_scatter.py`

### prepared: cached descriptors dispatched as prepared programs (deepseek_v41_flash_d_p P.1, galaxy 8x4, 2026-10-28)
- What: option `prepared=False` (needs `program_hash=True`). True = `_fast` keeps each cached descriptor with a
  `ttnn.bringup.prepare_program(desc, [input, scratch, output])` in its LRU entry (dkey + `"prepared"`, an entry of its
  own) and dispatches with `ttnn.bringup.run_prepared` instead of `ttnn.generic_op` (looked up on `ttnn.bringup` per
  call, so the bring-up capture sees them, F201). False = unchanged (the same key tuple and generic_op call).
- Why: the Galaxy model is host-dispatch bound; generic_op re-applies every runtime arg of 32 programs per call
  (~760 us a call, 92 calls a chunk). Measured: warm chunk wall 692.7 (X.1) -> 594.3 ms with it on, chunk output
  bit-identical.
- Tests: `tests/unit/test_fabric_rs_prepared.py` (bit-identity vs generic_op, the same and fresh buffers, patched back,
  determinism, refusal without program_hash): 9 passed on 8x4. Regression with the option off, 8x4, whole `tests/unit/`:
  21 passed, 3 failed + 13 errors; the 3 failures reproduce on the unchanged file (2x2-sized full-mesh tests), the
  errors are fabric router sync timeouts opening 2x4 sub-meshes on the Galaxy. `tests/test_fabric_reduce_scatter_ttnn.py`
  passes `prepared` through when a case sets it.
- Needed by: deepseek_v41_flash_d_p P.1 (tt/ccl.py, setting GENERIC_OP_PREPARED)
- Files: fabric_reduce_scatter.py, tests/unit/test_fabric_rs_prepared.py, tests/test_fabric_reduce_scatter_ttnn.py

### The Python all-gather prototype moves here (fabric_all_gather_ttnn retired, 2026-11-06)
- What: `fabric_all_gather_py.py` (the planner this op imports; unchanged but one docstring), its worklogs
  (`README_python.md` -> `fabric_all_gather_py.md`, `report_python.md` -> `fabric_all_gather_py_report.md`), its sweep
  (`tests/unit/test_fabric_all_gather_py.py`) and CLI (`__main__.py` -> `fabric_all_gather_cli.py`) moved here from
  fabric_all_gather_ttnn when that C++ fork was retired (stock `ttnn.experimental.high_bw_all_gather` is the same
  program, #61387). Import it as `ttnn.bringup.fabric_reduce_scatter_ttnn.fabric_all_gather_py`; its earlier history
  (incl. "Direct hops only") is in fabric_all_gather_ttnn/CHANGELOG.md before the retiring commit.
  `tests/unit/test_fabric_rs_vs_ag.py` times stock high_bw_all_gather in place of the C++ fork. No op change.
- Why: the C++ fork was retired; this op still plans with the prototype.
- Needed by: the retirement of fabric_all_gather_ttnn
- Files: fabric_all_gather_py.py, fabric_all_gather_py.md, fabric_all_gather_py_report.md, fabric_all_gather_cli.py,
  fabric_reduce_scatter.py, __init__.py, tests/unit/test_fabric_all_gather_py.py, tests/unit/test_fabric_rs_vs_ag.py

### Native C++ op (deepseek_v41_flash_d_p NC.2, 2026-11-28)
- What: `ttnn.bringup.fabric_reduce_scatter` is now the native C++ device op `ttnn.fabric_reduce_scatter`
  (`ttnn/cpp/ttnn/operations/fabric_reduce_scatter`: planner, ProgramDescriptor factory, the same kernels moved out of
  the Python strings into `device/kernels/`, nanobind), ported with tt_ops_code_gen native_migrate (branch
  port/fabric_reduce_scatter-nm-20261127T224650Z @ e9daca39766, round 4) and taken as is but for one change: the scratch
  is cached per (mesh, group size, input rows / columns, dtype, dim) in C++ (`cached_scratch`, as the Python
  `_SCRATCH_CACHE`), where the port allocated one each call (host 63-66 -> 46 us a call). Same arguments;
  `cache_descriptors` / `program_hash` / `prepared` keep only their refusals (the C++ program cache serves every
  call); `_DESC_CACHE` is a read-only view of the C++ op's record of program_hash calls. `prepare()` calls the C++
  planner. `fabric_all_gather_py.py` unchanged (the flow would have deleted it as a "generic route": the state was
  edited to keep it).
- Why: host time (OWNER 2026-11-27 C++ port series): no Python key, LRU or run_prepared patching a call.
- Measured (8x4 BH Galaxy, FABRIC_2D_TORUS_XY, the model's calls; deepseek results/NC.2_layer.md): bit-identical to
  the Python prepared route on every chip (bf16 FPU and fp32 exact, rows and columns, Linear and Ring); host a warm
  call 45.8-47.5 us vs 72.5-74.4 (bf16), 73.5 vs 116.9 (fp32 exact); device equal (attn_out 181.9 vs 182.0 us) or
  lower (moe rows, Ring 145.9 vs 164.4). The port's acceptance suite (tests/ttnn/unit_tests/operations/
  fabric_reduce_scatter/pre_migration, TT_PRE_MIGRATION_MODE=native TT_PRE_MIGRATION_ENTRY=ttnn:fabric_reduce_scatter,
  BRINGUP_TEST_MESH=8x4): 43 passed, 1 failed (test_bf16_full_mesh_golden, red on the untouched op too). The flow
  ended not_ported on one case: test_refusal[prepared_needs_hash]'s valid call (axis 0, [256, 64]) 38.9 -> 46.8 us on
  the device, cause not found (no model call uses axis 0).
- Needed by: deepseek_v41_flash_d_p NC.2
- Files: `fabric_reduce_scatter.py`, `__init__.py`, `generic/` (the pre-port Python route, test only),
  `ttnn/cpp/ttnn/operations/fabric_reduce_scatter/`, `ttnn/cpp/ttnn-nanobind/__init__.cpp`,
  `ttnn/cpp/ttnn/operations/CMakeLists.txt`, `tests/ttnn/unit_tests/operations/fabric_reduce_scatter/pre_migration/`.

### Brought to model_bringup (2026-11-28, deepseek_v41_flash_d_p MB.NC)
- What: the native C++ ttnn.fabric_reduce_scatter (NC.2), taken as is from dnijemcevic/model_bringup_batching (the entries above); the pre-port Python route stays
  in `generic/` for the op test only.
- Why: OWNER 2026-11-27, one batch of the batching branch's C++ ports on model_bringup (no packed path here).
- Measured (8x4, 5120 chunk shapes, models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/MB.NC_layer.md):
  native == the Python prepared route bit for bit, repeats 0, no program-cache growth on fresh buffers.
- Files: as the entries above; tests models/demos/deepseek_v41_flash_d_p/tests/native/, tests/woa/test_gmm_native_layer.py.

### P1.8: the pre-port Python route removed (2026-12-01)
- What: `generic/` (the pre-port Python prepared route, kept for the NC op tests only) deleted.
- Why: owner 2026-12-01, deepseek_v41_flash_d_p P1.8: the prepared-program mechanism (ttnn.bringup.prepare_program /
  run_prepared) is removed; that route ran through it. The native C++ op is unchanged.
- Needed by: none (tests that compared against it: deepseek_v41_flash_d_p tests/native/test_native_reduce_scatter.py, tests/woa (NC.1 only)).
- Files: generic/ (deleted), README.md

### Brought to model_bringup (2026-12-01, deepseek_v41_flash_d_p MB.P9)
- What: the batching branch's Phase 1 step 8 for this fork (afa3196b270), brought to model_bringup in MB.P9's one
  batch (OWNER 2026-11-30 Phase 1 step 9): generic/ deleted.
- Why: one fork state on both branches (op maintenance only; the single-request path runs the same op code at 8192).
- Needed by: deepseek_v41_flash_d_p MB.P9 (model_bringup)
- Checked: the MB.P9 gate.

### CL.1: a test's one-tensor generic_op call (2026-12-02)
- What: tests/unit/test_fabric_all_gather_py.py's delay program passes its tensor twice to `ttnn.generic_op`
  (`[tensor, tensor]`). The op is unchanged.
- Why: owner 2026-12-01, deepseek_v41_flash_d_p CL.1: this branch's one-element io_tensors relaxation of the stock
  generic_op was reverted to main's check (at least one input and the output).
- Files: tests/unit/test_fabric_all_gather_py.py
