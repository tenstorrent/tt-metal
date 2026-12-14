# MG.1: merged tree (main 05a10441d31 in d51c8e8e72d): build + one case vs the pre-merge records

**Result: the merged tree reproduces the pre-merge outputs exactly.** All 148 error / top-5 values of the 8192-chunk
golden check (from0 and last: every `err_layer_L*`, `err_final_hidden_*`, `err_chunk*`, `top5_overlap_*`) are
bit-identical to MO.1 (identical error values = identical outputs). The 4x2k cell at 1,024,000 is 2.4 ms (2.2 %)
faster back to back (106.8 vs 109.2 ms) with 0 new programs. Every gate metric passed.

**Gate verdict: FAIL, on the F339 isolation-reach check only** ("the task changes model code
(ds41/sparse_sdpa/.../sparse_sdpa_compute.cpp, sparse_sdpa_fused_dequant.hpp) and the gate runs no isolation
test"). The owner reduced MG.1's gate to the two units, so it holds no isolation test. Not fixed here (tasks.yaml /
spec are not mine to change). Owner decision needed: an `isolation_waivers: MG.1` entry (as for MO.1: a pure
enumerator rename, same encoding values, outputs bit-identical) or add `tests/packed/test_served_isolation.py` to the
gate (it runs then with MG.2's full gate anyway).

## Build
- `git submodule update --init --recursive` (attempt 1): umd 16c7199c2, tt-cluster-descriptors aa1c279a5 = the
  merge commit's gitlinks.
- ONE `./build_metal.sh` (attempt 1, log /tmp/mg1/build1.log, 1180 lines): `EXIT 0`, no `error:` and no `FAILED`
  line; `build_Release/ttnn/_ttnn.so` 2026-12-14 14:10:00 (merge commit 14:03:52), libtt_metal.so 14:08.
- Deprecations from main (#66116 TensorAccessorArgs::create_*, #66282 mesh_command_queue(), #67593 / #67595 /
  #68630 alignment from the op's device, e.g. `hal::get_dram_alignment()` in ttnn/ttnn/bringup/sdpa) are warnings
  only (CMakeLists.txt:205 `-Wno-error=deprecated-declarations`): no build break, not changed (only what the build
  or a gate test needs). #67738 (TT_ASSERT -> TT_FATAL) and the media_stub move broke nothing we compile.

## Fixes
| File | Cause (main) | Fix | Validation |
|---|---|---|---|
| `ttnn/ttnn/bringup/ds41/sparse_sdpa/device/kernels/compute/sparse_sdpa_compute.cpp` | 6d5c6dca6d6 #65815: LLK `enum Srcs` -> `struct p_srcs` scoped constants; bare `SrcA` / `SrcB` no longer name anything (JIT kernel compile error) | `SrcA` / `SrcB` -> `p_srcs::SrcA` / `p_srcs::SrcB` in the three `TT_OP_UNPACR(_NOP)` constants of `init()` (clang-format re-wrapped one) | same values (0 / 1); the gate's 8192 golden check and 4x2k cell run this kernel: outputs bit-identical to MO.1 |
| `ttnn/ttnn/bringup/ds41/sparse_sdpa/device/kernels/compute/sparse_sdpa_fused_dequant.hpp` | same | 8 `TTI_UNPACR(SrcA/SrcB, ...)` -> `p_srcs::` (main's own port of the stock kernel, same lines) | same |
| `ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp` (legacy flat fork, legacy_fork_edits) | same | same as ds41 | build only; not run here (DS41 calls ds41.sparse_sdpa; glm53 / xing40 use this fork; no fork suites on the 8x4) |
| `ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_fused_dequant.hpp` (legacy) | same | same | same |

CHANGELOG entries added in both forks ("API port after the merge of main 05a10441d31").

## One case vs the pre-merge records (same model code)
Golden check, BRINGUP_CHUNK=8192 (MO.1 = pre-merge, same model code since: no tt / fork change between MO.1 and
20bac00bffe):

| metric | MO.1 | MG.1 | limit |
|---|---|---|---|
| err_final_hidden_c8192_from0 | 0.1387470026021835 | 0.1387470026021835 | 0.2586 |
| err_final_hidden_c8192_last | 0.13377364837023156 | 0.13377364837023156 | 0.2422 |
| top5_overlap_c8192_from0 / _last | 1.0 / 1.0 | 1.0 / 1.0 | >= 0.9943 |
| err_layer_L00..L20, err_chunk*_rows (from0, last) | | 148 of 148 keys identical | |
| determinism_max_abs_diff (3 runs) | 0.0 | 0.0 | == 0 |

4x2k at 1,024,000 (agentic_cc, DECODER_SKIP=decode, ENGRAM_TABLE=resident):

| metric | PL.13 (20bac00bffe) | MO.1 | MG.1 (merged) |
|---|---|---|---|
| steady / b2b wall ms (median) | 109.7 | 109.2 | 106.8 |
| b2b wall ms q25 | 109.1 | 108.8 | 106.4 |
| b2b tok/s | 74,676 | 75,018 | 76,704 |
| b2b new programs | 0 | 0 | 0 |
| steady device ms | 99.98 | 95.94 | 95.74 |
| resumed wall ms | 107.9 | 107.5 | 103.9 |
| resumed tok/s | 71,177 | 71,442 | 73,917 |
| resumed b2b wall ms / tok/s | 107.3 / 71,575 | 108.3 / 70,914 | 104.1 / 73,775 |
| resumed b2b pair wall ms | 218.4 | 219.9 | 212.2 |
| resumed b2b new programs | 0 | 0 | 0 |
| resumed device ms | 97.86 | 97.14 | 95.02 |
| host exposed ms | 9.7 | 13.3 | 11.1 |
| steady wall spread ms | 5.4 | 6.6 | 15.3 |

Steady device sections (ms, PL.13 / MO.1 / MG.1): attention 29.05 / 29.13 / 29.54, experts 35.07 / 34.18 / 34.25,
indexer 16.70 / 17.56 / 17.03, attn_residual 5.78 / 5.39 / 6.30, attn_region 2.52 / 2.05 / 2.72, history_gather
4.87 / 1.02 / 0.96; the rest within 0.05 ms. Device is flat vs MO.1 (-0.2 ms); the wall gain is host / dispatch side
(main's dispatch changes), and the spread is wider this run (one or more slow runs; median and q25 both lower).

## NON-MODEL CHANGES
- NON-MODEL CHANGE: ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp,
  ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_fused_dequant.hpp (+ its CHANGELOG.md): `SrcA`/`SrcB`
  -> `p_srcs::` for main #65815; legacy flat fork, allowed by the task's legacy_fork_edits; upstream PR: none (a
  bring-up fork). Listed in results/NONMODEL_inventory.md.

## Not done here (MG.2)
The kernel-library sanity group ('llk helper library tests') and the model's full gate: MG.2 (held for the owner).
No sanity-group counts in this report (not run in MG.1 by the owner's reduction).

## Re-run
`PYTHONPATH=$PWD python -m models.demos.common.bringup gate MG.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`
(log: run1/logs/MG.1.check.log; 1025 s, 2 resident-runner model loads).
