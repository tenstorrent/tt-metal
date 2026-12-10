# Task 1686 notes (run 6488, started 2026-12-09 22:41 EST)

## Done
- Step 0: `tt-project/t1686/RULE.md` + `ALLOW-rule.json`, commit b4bbcd9295a0, before any device job.
- `ttp obligation progress o569` recorded (22:58 EST).
- No device job, build, lock or code change yet (22:58 EST).

## Findings (code read)
- minimax_h3 reads no `LTX_TRACED`. Denoise tracing = `pipeline.trace_denoise` (pipeline_minimax_h3.py:1010); block_stack
  traced with key (pad_to, tile_map?, selector?, _sol_dense_step, _balanced_rows_pins) at transformer_minimax_h3.py:711-717.
- Per-forward variant pattern to copy: `transformer.set_sol_dense_step` (transformer_minimax_h3.py:988-995), called in the
  denoise loop pipeline_minimax_h3.py:5136; hook `_before_step(transformer, i)` at :5137. Flash uses the base loop (:5121).
- Warm-up runs the base 2-step schedule (flash.py:415-416): only steps 0, 1; a LoFi variant must be compiled/captured there.
- Fidelity is baked in attention caches: `_sdpa_program_configs` key (attention_minimax_h3.py:529, used :560),
  `_sol_program_config` (:361-367), `_ring_sdpa_configs` (:316-325, dynamic length only). exp ring path
  (`_exp_sdpa_program_configs` :653) passes no fidelity.
- Kernel: sdpa_streaming_common.hpp:19-80 (`sdpa_mm_init`, `sdpa_mm_reinit`, `sdpa_pv_mm_setup`, `sdpa_matmul_block_no_mop`);
  QK sites compute_streaming.hpp:1019, 1091; PV sites :194, 240-256, 1320, 1506. Define set in
  ring_joint_sdpa_program_factory.cpp:2514-2525; config field sdpa_config.hpp:25-27; binding transformer_nanobind.cpp:40-76.
- Toolkit to adapt: worktrees/t1656/tt-project/t1656/ (job1656.sh, chain1656.sh, drive_flash1656.py, qual1656.sh, ...),
  pinned to build a29b7b89691c; a C++ change needs its own staged build (job L27/L88, chain L98/L144-147).

## Next step
1. Arm (a): `set_sdpa_matmul_fidelity` on transformer + per-forward env value, cache keys, CPU test failing on base.
2. Arm (b): V-only fidelity field/define/kernel; build via `ttp detach ... fasth3-build --tree <commit>`.
3. Toolkit in tt-project/t1686/, preamble checks for yyz2-c21u08, job 1 detached, hand off `waiting`.
