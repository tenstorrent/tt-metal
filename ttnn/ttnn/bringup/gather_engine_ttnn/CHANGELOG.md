# Changelog: gather_engine_ttnn

## 2026-12-01: new op (deepseek_v41_flash_d_p GE.1)
- What: the gather engine (engine + signal programs, device/kernels/engine_common.hpp, engine_home.cpp,
  engine_port.cpp, engine_signal.cpp; the device op, program factory and binding), registered as
  `ttnn.bringup.gather_engine` / `gather_engine_plan`.
- Why: OWNER 2026-12-01: a packed chunk's history gathers paced on the device (one launch a region, a static
  deadline-sorted table, semaphore pacing) instead of host-planned, host-launched pieces.
- Model and task: deepseek_v41_flash_d_p, GE.1 (perf).
- Files: everything in this folder; ttnn/ttnn/bringup/bringup_nanobind.cpp (the binding call); INDEX.md.
- Tests: models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py (bit-identity on every chip:
  drains, regions stopped at once / after a chain, back-off, a ready mask, two placements, no program after the first
  chunk), tests/unit/test_gather_engine.py here (the same test, from this folder).
