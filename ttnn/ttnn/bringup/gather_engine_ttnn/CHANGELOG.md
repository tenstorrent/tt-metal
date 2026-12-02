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

## 2026-12-01: tests/unit path fix (deepseek_v41_flash_d_p GS.1)
- What: tests/unit/test_gather_engine.py resolved the repo root one level short (`parents[5]`: <repo>/ttnn); now
  `parents[6]`. GE.1's unit test could not have been collected from this folder before.
- Files: tests/unit/test_gather_engine.py.

## 2026-12-02: lookahead past a not-ready piece; per-piece progress pages (deepseek_v41_flash_d_p GZ.1)
- What: the walk keeps each core's quanta sent a piece (replacing GE.1's one cursor word a core) in a progress page of
  the table buffer (page `pbase + ci`; ci: home 0, port i 1 + i, a new runtime arg of each kernel; read at the launch's
  start, written back at its end; the host's table write zeroes them a chunk). Every quantum goes to the first piece
  in table order that is not done and (region) ready. New launch value 8 `lookahead`: 1 = a piece whose ready bit is
  not in the mask is passed over (the next ready one walked); 0 = the walk stops there (GE.1's behaviour). Launch
  value 9: the first progress page. The op now takes 10 launch values (was 8). The walk's per-piece arrays sit in
  512 B more of the CB (L1), not on the RISC stack.
- Why: OV-108 (owner 2026-12-01): deadline order is the priority, not an exclusion; with the keys of a source first in
  the table (GZ.1's per-consumer deadlines) the engine would otherwise idle until the keys are decoded.
- Model and task: deepseek_v41_flash_d_p, GZ.1 (perf; GATHER_ENGINE_LOOKAHEAD, GATHER_ENGINE_ORDER).
- Files: device/kernels/engine_common.hpp (walk), engine_home.cpp / engine_port.cpp (ci, scratch), device/
  gather_engine_program_factory.cpp (ci args, CB +512 B), device/gather_engine_device_operation.cpp (10 values); the
  model's tt/gather_engine.py (PROGP, NSLOT 12, `region(look=)`).
- Tests: models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py with two new scenarios
  (lookahead: K walked ahead of a not-ready H over two regions, then H; lookahead with nothing ready): every chip
  byte-exact at 64 / 2176 rows, no program after the first row count; regression with lookahead off (the old
  scenarios): all pass, the 1M drain 2.734 ms (recorded 2.75). tests/test_single_gather_op.py (GS.1, unicast and
  F_MCAST): all pass, 5.067 / 2.594 ms (recorded 5.05 / 2.62).

## 2026-12-02: device ready word (deepseek_v41_flash_d_p GZ.1)
- What: launch value 8 bit 1 (`dyn`): the walk reads the plan's second semaphore (sems[1], GE.1's unused cursor word)
  before each quantum and ORs its low 8 bits into the launch's ready mask when its top 24 bits equal the launch's
  generation. A second signal plan on that semaphore (the model's `Engine.rplan`, `Engine.ready_bits`) writes it as
  a step of the region's compute. A first version waited on the word when nothing was ready: it hung once in the op
  test (SPIN 2^28; not reproduced in ~40 diagnostic runs, data correct); removed: the walk ends when nothing is
  selectable.
- Why: GZ.1 step 2: the first source's index keys become ready inside the decodes' region, source by source
  (GATHER_ENGINE_KEYS_EARLY), not only at the next region.
- Files: device/kernels/engine_common.hpp (ready_now), engine_home.cpp / engine_port.cpp (rdy arg); the model's
  tt/gather_engine.py (rplan, region(dyn=), ready_bits), tt/gather_hide.py (decodes_src).
- Tests: test_gather_engine_op.py scenario `ready_word` (a piece made ready mid-region by the word): byte-exact;
  the whole file passes (drain 2.745 ms at 1M); test_single_gather_op.py passes.

## 2026-12-02: SELECT, the selective history fetch (deepseek_v41_flash_d_p IX.2)
- What: a third program kind `SELECT = 2` (`gather_engine_plan(2, ...)`, `gather_engine([pos, out, scratch], plan,
  values)`; device/kernels/select_common.hpp, select_home.cpp, select_worker.cpp, select_port.cpp). One launch after a
  KV source's indexer top-k: W worker cores turn the chip's top-k rows (history-buffer rows q R + l) into one request
  bitmap an owner and the rank bases; the port cores exchange the requests (one packet an owner, fused +1 on the
  owner's request counter); each owner reads the rows each requester named from that requester's segment entry
  (record buffers A / B split at h) and sends them, ascending, 19 records a packet (one destination DRAM bank class a
  packet, <= 6208 B) into the requester's buffer at [me R, me R + count), the last packet carrying the count as a fused
  increment; the workers remap the top-k rows in place to the compact rows (q R + selected rows of q below l). The home
  core leads the phases (a go word gen << 2 | phase in every core), copies the chip's own rows locally and waits for
  every arrival; every counter is taken back. Engine and signal kinds unchanged.
- Why: OWNER 2026-12-02: index first, then a bulk fetch of only the selected history rows (the MoE dispatch's logic)
  instead of gathering every segment's whole history ahead (IX.1: ~6-7.5 % of layer 2's history is selected a chip).
- Model and task: deepseek_v41_flash_d_p, IX.2 (perf; PACKED_SELECTIVE_FETCH).
- Files: device/gather_engine_device_operation_types.hpp (EngineKind::SELECT, the args' layout),
  gather_engine_device_operation.cpp (SELECT's checks), gather_engine_program_factory.cpp (`select`: cores, CBs,
  runtime args, fabric connections of the ports), gather_engine.cpp (kind check), the four kernels; the model's
  tt/selective_fetch.py.
- Tests: models/demos/deepseek_v41_flash_d_p/tests/packed/test_selective_fetch_op.py (every chip byte-exact: the
  remapped ids and the compact buffer, R 64 / 2176 / 8192 / 16384, 3 launches in a row each, no program after the
  first launch of a shape); tests/unit/test_select.py here (the same test). The engine's own tests unchanged (no
  engine / signal source changed).

## 2026-12-02: SELECT kind removed (deepseek_v41_flash_d_p FIX.47, OWNER)
- SELECT (the IX.2 selective history fetch) removed as an exact revert of 7fd694c2b9e (history keeps it; results in models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/IX.2_report.md): no model-level gain; engine and signal kinds unchanged.
