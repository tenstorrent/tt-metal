# Task 1906: one device parameter set for the serving worker and FastH3's proofs

Answer to message id 5987 (09:51 PST 12-14). Code read at origin/ltx-rt c1386094baad. Run 7455.

## 1. Who opens the mesh with what (4x8 Blackhole Galaxy unless said)

| caller | fabric | payload | l1_small | trace region | exact devices | where |
|---|---|---|---|---|---|---|
| tree's H3 row `MESH_4X8_RING` (pipeline, transformer, perf gates; every FastH3 bench driver uses `GALAXY_MESHES[:1]`) | FABRIC_1D_RING | 8192 B | 65536 | none (0: traces go into normal DRAM, top-down) | yes | models/tt_dit/tests/models/minimax_h3/common.py:125-127,147; models/tt_dit/utils/test.py:10-13,31-33 |
| tree's `4x8_audio_trace` row | ring | 8192 B | 65536 | 640 MiB | yes | test_pipeline_minimax_h3.py:496-498 |
| tree's 4x32 traced row | ring | 8192 B | 65536 | 1,175,000,000 B | yes | common.py:128,150 |
| tree's Wormhole 4x8 row | ring | 4096 B | 32768 | none | yes | common.py:138-139,152 |
| tree's ref2va gate and perf rows | ring | 8192 B | 16384 | as the row | yes | test_pipeline_ref2va_minimax_h3.py:54-61; test_performance_minimax_h3.py:155-157 |
| tree's references, VAE perf, mock-OOM tests | ring | 4352 B (fabric default) | 16384 | none | yes | test_references_minimax_h3.py:652-658; test_performance_vae_minimax_h3.py:340-347; test_mock_oom_minimax_h3.py:76-78 |
| tree's text encoder, vision conditioner tests | FABRIC_1D | 4352 B | 32768 | none | no | test_text_encoder_minimax_h3.py:54; test_vision_conditioner_minimax_h3.py:192-198 |
| bench kit templates/broker-box | sets nothing: the driver's row | | | | | 32 drivers t18xx-t19xx use `GALAXY_MESHES[:1]`; only t1901/drive1901.py:517-530 (`T1901_MESH=serving`) and t1897/fix1897.py set others |
| serving worker `open_mesh` | FABRIC_1D_RING | 4352 B (no router config, fabric default) | 32768 | 640 MiB x resident slots x shapes (H3 Galaxy: 640 MiB) | no | /home/smarton/sulphur/ltx-server/ltx_server/worker.py:833-884,929-952 (l1_small line 943) |

- The `mesh_device` fixture (conftest.py:556-664) passes the row's values through `get_updated_device_params`
  (adds the dispatch core config, tt_py_test_utils_common/device_params.py:8-35), `set_fabric`, then
  `ttnn.open_mesh_device`. No trace region in the row and no HF_MODEL: none is set (0).
- Fabric default payload: 4 Bfp8 tiles = 4352 B; Blackhole maximum 14 tiles = 15232 B
  (tt_metal/fabric/erisc_datamover_builder.hpp:384-407; fabric_context.cpp:133-135,171-180).
- The H3 pipeline and transformer modules open no mesh themselves.
- **The tree's own H3 default for the served box: 4x8, FABRIC_1D_RING, payload 8192 B, l1_small 65536,
  no trace region, exact device count.** It differs from serving in three values, not one: payload,
  l1_small and the trace region.

## 2. What the values cost in L1 (from code, calculated; nothing run)

- Fabric router buffers sit in the ethernet cores' own L1 and have a fixed buffering space (362,688 B by
  the builder's arithmetic, erisc_datamover_builder.cpp:438-444). A slot is 48 B header + payload:
  4400 B -> 82 slots (25/25/32); 8240 B -> 44 slots (14/14/16). **8192 B costs no router L1 bytes; it
  halves the number of packets a router can hold.** (fabric_slot_allocator.cpp:71;
  fabric_static_sized_channels_allocator.cpp:678-684,770-787)
- Worker cores: ops that build their own mux size it by the channel buffer. The H3 ring attention
  (exp ring joint SDPA, the served 4x8 path: attention_minimax_h3.py:338-346,901-902) asks for 160
  buffers on each mux core: 48 + 160 x 112 + 160 x slot = **704,608 B at 4352 B, 1,319,008 B at
  8192 B, per mux core, of 1,460,288 B usable L1** (exp_ring_joint_sdpa_program_factory.cpp:1480-1496;
  fabric_mux_config.cpp:437-470). That is program-local L1 (a circular buffer region), held only while
  the attention program runs: +614,400 B, about 141 KB left on a mux core at 8192 B.
- Other ops scale too, smaller: all_gather_async sender CBs 12,288 -> 24,576 B and ring attention
  all-gather CBs 32,768 -> 65,536 B for a 2048 B page; the halo exchange mux holds 4 buffers.
  Page sizes and buffer counts are runtime values: these are the code's formulas, not readings.
- l1_small 65536 against 32768: 32,768 B more reserved at the top of L1 on every tensix core, always
  (l1_banking_allocator.cpp:46,94-110,171-194).
- Trace region 640 MiB: 83,886,080 B reserved at the top of each of a chip's 8 DRAM banks (allocator.cpp:55-68,87-96).
  The tree's row reserves none and allocates trace buffers in normal DRAM.
- What needed 8192 B: the split voice encoder's halo exchange (one halo row is 8192 B) hung at 4352 B;
  split is off in the 4x8 preset since c1386094baad. Wan's 4x32 rows use 8192 B too.
- Open: the tree's ref2va and reference gates open with l1_small 16384 (comment: the taps=3 video VAE
  encoder clashes above it), serving runs references at 32768 and FastH3's reference cells ran at 65536.

## 3. Timing jobs (step 3)

Not sent yet at 10:25 PST: box yyz2-d30u08 runs task 1891's job 274 (f1), tasks 1899's 275/276 wait.
Plan: three jobs, each with both sets of one kind, one process per set, same plan and seeds:
(A) Flash Fast first + last, (B) ErosMax stream recipe 4 small + 2 full, (C) LightX2V first + last + voice.
Driver: copy of tt-project/t1901/drive1901.py and box/r1901.sh (T1901_MESH unset, then `serving`).

## 5. How a spec opens the mesh with serving's set

Until this task's driver lands: tt-project/t1901/drive1901.py with `T1901_MESH=serving` (last argument
`serving` of t1901/box/r1901.sh): `pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20,
"l1_small_size": 32768}, id="4x8_serving")`.
