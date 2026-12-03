# DS.2: the ds41 op folder, batch B0 + B1

Four DS41-only legacy C++ forks now live in `ttnn/ttnn/bringup/ds41/` as `ttnn.bringup.ds41.*`, each cleaned to what
DS41 calls. The legacy folders and their binds are deleted, and the model and its tests call the ds41 names. The tree
this started from is `d952ddb31f3`.

## B0: the fork-call capture (on the tree before any change)

| capture | run | distinct calls | result |
|---|---|---|---|
| 5120 shipped | `BRINGUP_CHUNK=5120 CROSS_LABEL=ds2_pre_5120 CROSS_REF_LABEL=bt_cc1_5120 test_cross_branch.py -p ...fork_capture` | 191 | PASS; vs bt_cc1_5120 **0 of 91 entries differ** (the baseline still holds) |
| packed 8192 | CC.1P's packed switches + `DS41_DECODER_SKIP=decode`, `test_packed_fast_tier.py -p ...fork_capture` | 1123 | every isolation / bit check 0, no fallback, 0 builds after warm-up; only the 330 s wall assert failed (370 s with the plugin) |

Both captures ran on the safe runner directly under devjob, because the resident runner refuses `-p` (DS41-469).
`bringup/results/fork_calls.json` merges the two runs. Calls that differ only in integer scalars are folded into one
entry: 267 entries, with every captured sig kept in `sigs`. The unfolded merge was 2.1 MB, over the commit hook's
500 KB limit (DS41-470). The full captures are in `/scratch/dnijemcevic/ds2/fork_calls_{5120,8192}.json`.

What the capture shows DS41 calling, for the four ops:

| op | calls (5120 / 8192) | inputs and options reached |
|---|---|---|
| embedding | 18 / 648 | ids always uint32 ROW_MAJOR, table bf16 ROW_MAJOR. Output TILE (the fused program) or ROW_MAJOR (the rm program); `server_start` / `server_valid` / `clamp_max` (server order) at 8192. Never `runtime_rows`, never TILE ids, never `pad_token`. |
| topk_large_indices | 18 / 360 | `k`, `sub_core_grids`, and `valid_length` or `valid_length_tensor` (8192) or neither. Never `subdevice_id`, `valid_end_tensor`, `dram_read_noc` or `valid_length_offset`. |
| update_padded_kv_cache | 144 / 1504 | the scalar form (ratio-1 window caches) and the tensor form (compressed caches), with `input_row_offset` / `input_rows` at 8192, `tp_axis`, bf16 and uint8 rows. Never `rope` or `scales`. |
| rotary_embedding_indexed | 272 / 5112 | the scalar form only (`kv_actual_global` 0); plain mode, and chain mode with `input_heads` / `output_layout` / `output_dtype` / `group_heads` / `output_tensor`. Never `row_major_output`, never `concat_prefix` other than None, never the tensor form. |

## B1: the moves

`fork_op.py --from ttnn/ttnn/bringup/<op> --model ds41 --task DS.2`, once per op. The first copy created
`ds41/__init__.py`, `ds41/namespace_nanobind.cpp`, `ds41/CMakeLists.txt`, the `ds41` submodule in
`bringup_nanobind.cpp` and the INDEX.md section.

| op | lines before -> after (all files; C++ / CMake) | removed (legacy file:line at HEAD) |
|---|---|---|
| topk_large_indices | 5272 -> 5169; 2607 -> 2607 | Nothing in the code. The options DS41 does not pass are the stock op's own, kept so the copy stays diffable to main's op. The line count fell only in the README and CHANGELOG. |
| update_padded_kv_cache | 3444 -> 3359; 2205 -> 2205 | Nothing in the code. DS41 calls both forms (and the input row window). The unused `rope` / `scales` inputs are upstream's split-latent and scaled-fp8 paths, threaded through the kernels' compile-time arg positions; left for a later cleanup (CHANGELOG). |
| embedding | 3724 -> 2481; 3636 -> 2410 | `runtime_rows`: embedding.cpp:13, 27, 52-56, 93; device/embedding_device_operation.cpp:19-31 (`row_free_configuration`), 42-44, 159-214 (the cache-hit validation and the custom program hash), 253, 265; device/embedding_device_operation_types.hpp:20-23, 39, 42; the factory `device/embeddings_fused_runtime_rows_program_factory.{cpp,hpp}` (405 + 31) and its 3 kernels (`embeddings_tilize_{reader,writer}_runtime_rows.cpp` 127 + 42, `compute/tilize_chunked_runtime_rows.cpp` 75). The tilized-indices program: `device/embeddings_tilized_indices_program_factory.{cpp,hpp}` (294 + 18) and `kernels/dataflow/embedding_ind_tilized.cpp` (134); a TILE ids tensor is now refused at the factory choice. |
| rotary_embedding_indexed | 3785 -> 3499; 2945 -> 2785 | `row_major_output`: rotary_embedding_indexed.hpp:63, 81; the .cpp wrapper; rotary_embedding_indexed_nanobind.cpp:99-101, 146, 175; device op .cpp:65-67, 324-355, 386, 426, 582-600, 659-664, 708-712, 782-790, 1004, 1031; writer kernel:33-57 (the `#if ROW_MAJOR_OUTPUT` arm); reader kernel:124-131, 222-237. The define stays `"0"` because the reused llama compute kernel reads it. The up_front_compile guard: device op .cpp:29-36 and 882-890 (this tree has no `ttnn/up_front_compile.hpp`, so the 2-argument `Program` constructor stays, as before). |

Other changes:
- The shared kernel header now has a copy at `ds41/common/kernels/ckv_round_bfp4.hpp`, and the rotary chain compute
  kernel includes it from there. The legacy ckv_bfp4_ttnn header and its other two includers are unchanged until
  their batch.
- The 4 legacy folders are deleted, and `bringup_nanobind.cpp` loses their 4 declarations and 4 bind calls.
- INDEX.md: the 4 legacy entries moved to the ds41 section, rewritten for the copies.
- Each copy's README.md comes from the legacy README (removed options dropped, Origin added). Its CHANGELOG.md has
  one DS.2 entry.
- The model and its tests now call `ttnn.bringup.ds41.*`:
  - `tt/`: rope.py, indexer.py, compressor.py, model.py, page_copy.py; docstrings in attention.py, cores.py,
    settings.py.
  - tests: test_topk_resync, test_upkv_resync, test_rope_resync, test_emb_resync, test_p16d_grids,
    test_cwrite_window_ops, perf/test_gather_engine_ab. Their reference paths now point into `ds41/`.
  - `bringup/repo_map.md` rows 65, 72 and 124.
- Doc-string probes (DS41-466): none of the six names one of these four ops, so nothing to fix in this batch.
- `tests/perf/test_core_audit.py` `_MM_FUSED`: dropped the dead `"combine_rf"` (DS41-468).
- `tests/perf/c12_idle_column.py` keeps `"bringup.rotary_embedding_indexed"` / `"bringup.topk_large_indices"`: it
  classifies the November X.7 / X.8 profile records, which carry the old names. A new profile names the ops
  `bringup.ds41.*`. `test_core_audit.matmul_kind` still classifies the ds41 rotary as matmul ("bringup" in the name,
  base `rotary_embedding_indexed`).

## Build and tests

- `./build_metal.sh`: rc 0. 45 steps; the 4 ds41 targets compiled, `_ttnn.so` relinked, warnings as errors on.
  Import check (CPU): `ttnn.bringup.ds41.{topk_large_indices, update_padded_kv_cache, embedding,
  rotary_embedding_indexed}` are FastOperations; the legacy names are gone; neither removed option is in the docs.
- DS41-shape op tests on the ds41 ops, resident runner, mesh only (0 opens, 0 loads): test_topk_resync,
  test_upkv_resync, test_rope_resync and test_emb_resync, **4 passed** (146 s).
- The forks' own tests, safe runner (one open; the resident runner shares only `models/` tests):
  - rotary `tests/unit/test_{chain,output_tensor,uniform}.py` and upkv `tests/unit/test_row_stripes.py`: 25 passed on
    8x4.
  - 109 skipped. Every skip is a seed 2x2 / 2x4 case that needs exactly that device count: the topk and upkv
    `cases.py` entries (2x2, from the seed) and row_stripes' 2x2 / 2x4. On this box the resync tests above cover
    DS41's 8x4 shapes.
- No fork regression suites were run (owner, this box). The `tests/source_baseline.json` files are carried unchanged.
- pre-commit on every changed file: pass, after folding fork_calls.json (DS41-470).

## fork_scope

`python -m models.demos.common.bringup.testing.fork_scope --spec <spec>`: **203 refusals before, 180 after**. The 23
lines that named the four ops are gone (tt/ 11, tests/ 12), and no refusal names a moved op.

## Gate (DS.2 --check)

`gate DS.2 --check`, one device open and one model load. The 7 model units ran in one process on the resident runner.

| unit | result |
|---|---|
| test_ladder (5120, rung last) | PASS: every err_layer / err_state within its noise floor; err_final_hidden 0.135 <= 0.242; top5_overlap 1.0 |
| test_determinism, test_determinism.3.0 | PASS: every determinism_max_abs_diff* = 0 (code, novel, on, decoder_skip) |
| test_decoder_skip_decode | PASS |
| test_contract | PASS: contract_checks_failed* = 0 |
| test_outside_history | PASS: 0 |
| test_cross_branch vs bt_cc1_5120 | PASS: **cross_branch_mismatch_5120 = 0** of 91 compared, repeat mismatch 0 (**bit-identical**) |
| test_tree_imports | tree_import_errors = 0 (1659 modules), prepared refs 0 / 0, dead_moe_refs_bt 0. **FAIL rc 1** on `dead_moe_refs_mb = 1` only |

The tree-imports failure: the `_mb` side reads the `dnijemcevic/model_bringup` ref. That ref is this checkout's own
branch, so the side reads the committed HEAD `d952ddb31f3`, where test_core_audit.py:75 still names `combine_rf`. The
working tree (`_bt`) has 0 such references. The unit passes once this change is committed. Nothing in the step can
change that: the test is frozen, and agents do not commit (DS41-472, which contradicts DS41-468's Fix).

## Left for later

- `tests/ttnn/unit_tests/operations/ds41_topk/test_profile_topk.py:18` still names `ttnn.bringup.topk_large_indices`
  at import. Its folder is outside DS.2's paths (DS41-471).
- `update_padded_kv_cache`'s `rope` / `scales` paths and `rotary_embedding_indexed`'s tensor (metadata) form are
  unused by DS41 but still in the copies. Removing them reshapes the kernels' compile-time args, so it is a separate
  cleanup.
- `topk_large_indices`: the stock options DS41 does not pass are kept (see above).
- The bit check at 8192 (bt_cc1_8192, bt_cc1_8192_decode) is DS.2P's.
