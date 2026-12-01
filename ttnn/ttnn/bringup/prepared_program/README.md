# prepared_program: RETIRED (2026-12-01)

`ttnn.bringup.prepare_program` / `run_prepared` (a generic_op program prepared once and dispatched with its io
addresses and value slots patched; Marko Staletovic's, imported 2026-10-27) were removed by deepseek_v41_flash_d_p
P1.8 (owner 2026-12-01: "no time on prepared programs; migrate everything to C++"). The C++ op, its binding in
`bringup_nanobind.cpp`, its tests and every caller on this branch's bring-up paths are gone; the Python-built
programs that ran through it are native C++ ops now (ttnn.grouped_matmul, ttnn.fabric_reduce_scatter,
ttnn.layer_send, ttnn.pair_pool / pack_fp8_rows / unpack_fp8_rows / ckv_bfp4_rows, ttnn.block_*,
ttnn.chunk_program; NC.1-NC.9, P1.8) or run on main's plain `ttnn.generic_op` where they are off the shipped paths.

Left on purpose:
- `ttnn.bringup.prepared_program.generic_op`: an alias of main's `ttnn.generic_op` (no prepared dispatch), because
  modules outside the bring-up's paths import it at module load (models/demos/deepseek_v3_d_p/tt/moe/
  tt_k3_token_split_moe.py, models/demos/moe_block/tt/tail_a2a.py). Delete the folder when they import
  `ttnn.generic_op`.
- `ttnn.bringup.prepare_program` / `run_prepared` (ttnn/ttnn/bringup/__init__.py): tombstones that raise, so a stray
  caller fails with this pointer and the bring-up instruments that wrap them (deepseek_v41_flash_d_p
  tests/fresh_common.PrepCount, models/demos/common/bringup/testing/fork_capture.py) still install; they count 0.

Callers that now raise (outside the bring-up's allowed paths, not on any shipped path): models/demos/moe_block/tt/
fused_head.py, tail_engine.py, tail_a2a.py with `prepared=True` (deepseek_v41_flash_d_p MOE_BLOCK_SRC=carried
only; its TAIL_A2A_PREPARED is retired to off), ttnn/ttnn/bringup/flat_routed_expert_ttnn/tests/weighted_case.py and
tests/microbench/test_gu_matmul_bench.py. History: git log of this folder; CHANGELOG.md.
