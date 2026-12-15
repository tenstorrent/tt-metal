# ttnn.bringup.ds41.high_bw_all_gather

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
forked from stock TTNN `ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather` @ `31ede48ef96f78f0daca0da7d6bae30504e9d0ae`. Entered as: a fork of the stock op.
Synced to main `05a10441d31` by deepseek_v41_flash_d_p FK.1 (OWNER 2026-12-14: main's files + a thin diff): main's #68624
(`gathered_active_below`), #67595 (programs bound to the op's device) and #66944 (multi-host link-worker placement) are
the base; the fork's deltas (`send_noc`, `output_rank_stride`) sit on top as options (CHANGELOG.md, results/FK.1_report.md).

## What it does
What `ttnn.experimental.high_bw_all_gather` does (the stock README: ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather/README.md), plus
`send_noc`: the NoC its senders and local-copy writers use. The readers take the other NoC, and the link workers are
placed by hops on the senders' NoC to their Ethernet core. For link workers in a column far from the Ethernet row
(deepseek_v41_flash_d_p's gather-hide sub-device, grid column 11 on the Galaxy): NoC0 sends fan out along the
workers' rows, while the stock NoC1 sends funnel up that column and along the Ethernet row.

## Consider it instead of
`ttnn.experimental.high_bw_all_gather`, when its link workers sit far from the Ethernet row (a sub-device column) and
the NoC route matters (`send_noc=0`). With `send_noc=1` it is the stock op.

## Options
- `send_noc` (default 1): 1 = senders and local-copy writers on NoC1, readers on NoC0, placement by NoC1 hops (stock);
  0 = senders and writers on NoC0, readers on NoC1, placement by NoC0 hops. Hashed. The output is the same either way.
- `output_rank_stride` (default None = the input's length along dim, stock): rank r's slot starts at r x stride
  along dim of the output; the output must hold num_devices x stride along dim (it may be longer; bytes outside the
  ranks' prefixes are left alone). A runtime value (not hashed): one program for every stride. Not with the trace-safe
  prefix metadata. deepseek_v41_flash_d_p PF.2: the gathered history's owner slots of R + 256 rows (SDPA_HIST_READ).
- Every other argument is main's, unchanged (since FK.1 the whole stock Python API, the trace-safe metadata tensors,
  `gathered_active_below` and `full_mesh_outer_axis` included; deepseek_v41_flash_d_p passes cluster_axis, subdevice_id,
  sub_core_grids, num_links, input_batch_index, gathered_dim_size and the two semaphores).

## Measured
output_rank_stride: models/demos/deepseek_v41_flash_d_p/tests/test_hbag_rank_stride.py (byte for byte); the reason
for it: tests/perf/test_pf2_sdpa_capacity.py (sparse_sdpa 0.70 -> 0.557 ms a layer at 51,200 with owner slots of
16384 + 256 rows). Op level: models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py (8x4 Galaxy, the gather sub-device = grid
column 11, both NoCs; see BREADCRUMBS NB.1). Model level: results/NB.1_report.md (the orchestrator's A/B).

## Limits
The stock op's limits. `output_rank_stride` is refused with the trace-safe `gathered_prefix_tensor`.
`send_noc=0` is tested on the Galaxy 8x4 only. The source-test baseline (tests/source.yaml) is not recorded yet.

## How to call
```
ttnn.bringup.ds41.high_bw_all_gather(x, 2, out, cluster_axis=None, ready_semaphore=s0, data_valid_semaphore=s1,
                                     subdevice_id=ttnn.SubDeviceId(1), sub_core_grids=col11, send_noc=0)
```
Model caller: models/demos/deepseek_v41_flash_d_p/tt/ccl.py `hbag` (HBAG_SEND_NOC). Test:
models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py.

## Used by
deepseek_v41_flash_d_p (NB.1): every high_bw_all_gather of the model (tt/ccl.hbag); `send_noc` only on the gather-hide
sub-device calls, per HBAG_SEND_NOC; `output_rank_stride` (PF.2) on every gather into a history buffer
(tt/history_gather._gather_full).

## History
CHANGELOG.md
