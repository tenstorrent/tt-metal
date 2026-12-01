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

## 2026-12-01: F_MCAST, whole-mesh pieces as 2D multicast branches (deepseek_v41_flash_d_p GS.1)
- What: a piece flag `F_MCAST` (table word W_FLAGS bit 1; Python `Engine.piece(..., mcast=True)`, guarded by
  `Engine.mcast_ok`: axis 0, every chip a destination of the same entry, a 2D torus). The port kernel then sends its
  runs ONCE as its direction's branch of a 2D multicast anchored at its chip (`fabric_set_mcast_route`: N ny = Y / 2
  rows with E / W teeth, S sy = Y - 1 - ny rows with teeth, E ex = X / 2 and W wx = X - 1 - ex columns of its row)
  instead of one unicast a destination; the last packet a (quantum, branch, link) carries the fused page-count
  increment to every chip of the branch. Home core, drain and the arrival count unchanged. Default off (a piece
  without the flag runs the unicast path, bit for bit as before).
- Why: a single request's history all-gather (every chip needs every owner's rows) by unicasts crosses ~3.1 links a
  byte on the 8x4 torus: 31 MB/ms a chip vs 140 for the serial ring gather it replaces (16000 rows, 155 MB a chip).
  Multicast trees cross each link once a byte: 60 MB/ms (the N / S spines carry E / W teeth, so 24 of 31 crossings
  ride X links: X-link bound).
- Model and task: deepseek_v41_flash_d_p, GS.1 (perf; SINGLE_GATHER_MCAST).
- Files: device/kernels/engine_common.hpp (F_MCAST), device/kernels/engine_port.cpp (the branch, `send` shared by both
  modes); the model's tt/gather_engine.py (`mcast`, `mcast_ok`, MCAST_BYTES_US). No host C++ change.
- Tests: models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py (unicast and mcast, 64 / 2176 rows, three
  chunks in a row with regions and drains, byte for byte on all 32 chips; at 16000 rows both equal to
  high_bw_all_gather's output). GE.1's op test (unicast pieces, the flag off) is unchanged in what it runs.

## 2026-12-01: ported to model_bringup (deepseek_v41_flash_d_p GS.1)
- What: the op as on the batching branch (GE.1 + F_MCAST), registered in bringup_nanobind.cpp; tests/unit runs
  models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py (model_bringup has no packed path).
- Why: OWNER 2026-12-01, GS.1: the same single-request change on model_bringup.

## 2026-12-01: tests/unit path fix (deepseek_v41_flash_d_p GS.1)
- What: tests/unit/test_gather_engine.py resolved the repo root one level short (`parents[5]`: <repo>/ttnn); now
  `parents[6]`. GE.1's unit test could not have been collected from this folder before.
- Files: tests/unit/test_gather_engine.py.
