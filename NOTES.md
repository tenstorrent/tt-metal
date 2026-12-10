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

## State 23:03 EST 12-09 (after the kernel read; no code changed yet)

Design, arm (a) (host only):
- attention_minimax_h3.py: keep the build's value, add `set_sdpa_matmul_fidelity(f)` (None = the build's value),
  key `_sdpa_program_configs` on (seq_local, ring, windowed, fidelity). Sol and dynamic-length configs stay as built.
- transformer_minimax_h3.py: `set_sdpa_matmul_fidelity(f)` loops `block.attn`, like `set_sol_dense_step`.
- pipeline_minimax_h3_flash.py: `_before_step(transformer, step)` override reading `MINIMAX_H3_SDPA_LOFI_FORWARDS`
  (comma list of 1-based forwards; unset or 0 = off). While `self._warming`: LoFi on step 0 when any forward is
  listed, so the warm-up (steps 0 and 1) compiles both programs. Arms: `=1` (a-first), `=6` (a-last).
- The lane's 4x8 Flash run is bucketed and eager (H3 ignores LTX_TRACED; trace only on the 4x32 preset), so no
  second trace is needed.

Design, arm (b) (C++): new optional SDPAProgramConfig field `pv_math_fidelity` (+ nanobind) -> factory define
`SDPA_PV_MATMUL_FIDELITY` -> sdpa_streaming_common.hpp: PV setup does a full `mm_no_mop_init_short_fidelity<PV>`,
the PV block call uses `matmul_block_no_mop_fidelity<PV>`, and the QK re-init at compute_streaming.hpp:1091 becomes
a full init (a plain reinit only restores addrmods and would replay the LoFi PV image for QK: the LoFi image ends
in CLR_A/CLR_B by shape, the HiFi one in CLR_NONE). Python: env `MINIMAX_H3_SDPA_PV_FIDELITY=lofi` passed when ring.
Sparse-ring and gemma4 kernels unchanged when the define is absent. Needs its own build (`fasth3-build --tree`).

Loop structure of compute_streaming.hpp (QK init 1019, QK reinit 1091, PV setups 1320 and 1506; helper PV setups at
240/247, block call 194 and 256).

Next step: write arm (a) + CPU test (models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py), commit; write arm (b),
commit, start its build detached; copy 1656's toolkit (worktree t1656/tt-project/t1656/) into tt-project/t1686/ with
arms stock | lofi-first | lofi-last | v-only; device preamble for yyz2-c21u08; job 1 detached; hand off waiting.
