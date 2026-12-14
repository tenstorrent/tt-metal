# MO.2: main's MoE head (#68566) and the #66734 / #66282 parts ported into ttnn.bringup.ds41.moe_block

Owner 2026-12-14. The fork's files only (ttnn/ttnn/bringup/ds41/moe_block), its CHANGELOG / README, INDEX.md, a probe
test (tests/perf/test_mo2_head_probe.py) and docs. No change outside the ds41 fork and the model: **no NON-MODEL
CHANGE**. Method and commands: BREADCRUMBS.md "MO.2"; fork history: ds41/moe_block/CHANGELOG.md (last entry).

## 1. What was taken from main (git log 0ca592301f0..05a10441d31 -- .../experimental/moe_block)

| Commit | Taken | Notes |
|---|---|---|
| 09ef5b5c508 (#68566, Pavle Josipovic) MoE head: half-sync DEST, deferred relays, port groups, full logits payloads | yes | merged; the deferred relay finishes stay on for the rows scatter only (section 2, new delta) |
| 0b4017db0ce (#66282) explicit-id mesh_command_queue | yes (its one moe_block hunk) | common/args_table.cpp writes through ttnn::core::current_mesh_command_queue; MG.1 had not adapted the fork's file (it built on the deprecated no-arg overload) |
| 6b3b3383965 (#66734 Mistral Large 4) moe_block parts | yes | RouterScoreFunc::Softmax (router_compute ROUTER_SOFTMAX), the flat planner's 1-expert gate/up ring and 1.25 / 1-expert down ring fallbacks: they apply only where the old plan does not fit; DeepSeek-V4.1's plan and packing are unchanged |
| 5a110567cd8 (#66116) | no (as MO.1) | reverted from both mechanical copies; not in this task |

Method (MO.1's, DS41-559): mechanical copies of main's moe_block at 0ca592301f0 (base = MO.1's synced state) and
05a10441d31 (theirs), #66116 reverted from both, through fork_op.rewrite + isolate_namespaces + the namespace fixes +
clang-format 19.1.4. The base copy equals the fork up to its deltas (649 changed lines; MO.1 counted 645). git
merge-file per changed file: 24 files, 18 clean, 6 conflicted (head_gather_program.cpp, head_model.cpp, head_plan.cpp,
head_sizing.hpp / .cpp, router_compute.cpp), each resolved by hand.

## 2. Delta table after MO.2 (fork vs main 05a10441d31 less #66116)

Changed lines against main's file after the mechanical rewrite and clang-format: 641 + the new deferral rule (649 before).

| Delta | Status | Why |
|---|---|---|
| The head's fp32-tile payload check (head_gather_program.cpp) | **retired: main took it over (#68566)** | main's router logits stream splits a sub-block by bytes into whole 64 B-aligned payloads (6208 B at DS41), so a payload below an fp32 tile no longer overruns the router's slot |
| `FlatLayoutOptions.weights_nk` | stays | untouched by these commits |
| `FlatLayoutOptions.x_min_piece_bytes` | stays (option, no-op at DS41's shapes, DS41-558) | untouched |
| `FlatLayoutOptions.down_banks_nearest` (MOE_DOWN_BANKS) | stays | #66734's down-ring fallback is a ring size, not a bank layout; packing key unchanged |
| `MoEBlockConfig.shared_scatter_columns` (column_halves) | stays, merged with main's new ReduceScatterPlan argument | both callers pass main's defer_relay_finishes and the fork's column_halves |
| `MoEBlockConfig.router_canonical_sum` | stays | #68566 changes only how the logits travel (byte packets), not the slot layout (unit_slot x the sub-block's bytes) nor main's reduction order; the canonical sum reads the same slots. Measured: 0 moved routing rows differ (2048 / 8192) |
| `MoEBlockConfig.shared_owner_tail` (MX.1) | stays | moe_tail untouched by these commits |
| MOE_HEAD_ORDER=source | stays (a setting; the rows scatter, main's path) | - |
| common/mesh_chip_exchange stand-in | stays | DS41-429 |
| MT.1 kernel_lib includes (shared_expert_row_dataflow.cpp McastArgs) | stays | re-applied by the merge on main's rewritten file |
| **New**: no deferred relay finishes with column_halves (head_sizing.cpp, ReduceScatterPlan ctor) | added | main's deferral measured +9 % moe_head on the columns scatter (0.264 -> 0.289 ms), -0.8 % without it (0.262); the rows scatter keeps main's deferral (-4.6 %). DS41-565 |

## 3. Weight cache

Unchanged: tests/test_p17_moe_plan.py on the new build, packing key pe43c82f09b5 and full plan key 101f3992dbfe at
chunk 8192 and 5120 (= MO.1). Every cached .moe_blk file is reused; nothing rebuilt.

## 4. Probe (F340) and checks

Op level (tests/perf/test_mo2_head_probe.py: resident runner, mesh only, 0 model loads; moe_head at DS41's dims, 8192
tokens, seeded weights; 100 calls, real-time profiler, slowest chip; off = the committed fork, built and run in its own
process with the same test - a C++ sync cannot switch in one build):

| case | committed | MO.2 with main's deferral everywhere | MO.2 shipped |
|---|---|---|---|
| 8192 rows scatter (MOE_HEAD_ORDER source: single requests) | 0.2860 / 0.2867 ms | 0.2718 / 0.2741 | 0.2729 / 0.2730 (-4.6 %) |
| 8192 columns scatter + canonical sum (packed chunks, 4x2k) | 0.2643 / 0.2646 ms | 0.2895 / 0.2875 (+9 %) | 0.2625 / 0.2617 (-0.8 %) |

(two runs of 100 calls a side.) Every output and routing row bit-identical to the committed fork, deterministic, PCC
0.99961 vs the fp32 torch shared expert. tests/test_moe_head_scatter_columns.py (PB.7's regression) on the shipped
build: columns scatter 0 moved rows / 0 routing rows differ at 2048 and 8192, determinism 0, padded real rows 0, PCC
0.99956; the rows scatter still reproduces (1024 rows differ, as before). No hang (smallest chunk first, the safe
runner's bounded waits; payload 6208 B).

Model level (tests/perf/test_wd1_chunk_time.py, layers 0-20 under DECODER_SKIP=decode, the gate's packed env, 4x2k
steady, WD1_PROF=2; off = SP.1's on-side record, the committed code, not re-measured; raw on:
/scratch/dnijemcevic/mo2/mo2_on.json.gz):

| cell | plain wall off -> on (median of 7) | device off -> on (ladder) | builds |
|---|---|---|---|
| 4x2k steady @ 131,072 | 88.2 -> 90.5 (runs 86.7..121.5, q25 87.2: stall-heavy, DS41-550 / DS41-552) | 79.26 -> 79.08 | 0 |
| 4x2k steady @ 1,024,000 | 104.1 -> 103.5 | 96.01 -> 95.68 | 0 |

Expected from the op probe: packed chunks ~-0.05 ms device (20 heads x ~0.002 ms); measured -0.18 / -0.33 ms, inside
the +-0.5 ms device noise of a cell. Walls within noise. Probe record: results/probes/MO.2.json (pays).

## 5. Core map (rule 18)

Unchanged: the head's shared expert 11 x 8 = 88 matmul cores (8192, 2 row chunks) / 11 x 10 = 110 (5120); routed experts
48 gate/up + 32 down = 80; ports, relays, injectors, accumulators, movers: the whole grid as main places them.

## 6. Per-chunk values (rule 20)

None touched on the host. The port group size, packet bytes of the logits stream and the deferred-relay flags are
compile-time / plan values from the payload and the layout fixed at open; no new program-cache key per chunk.

## 7. Switch

No run-time switch for the old behaviour: a C++ sync; the A/B's off side is the committed code (as MO.1). The new
deferral rule has no option (it is the plan's choice per scatter kind, as main's own K3 rule).

## 8. Gate

`gate MO.2 --check`: **PASS**, all 11 units, 319 metrics ok (4457 s; the shared process 2869 s, the deep sweep 1919 s).
err_final_hidden_c8192 from0 0.1387470026021835, last 0.13377364837023156, top5 1.0 (= MG.1 / MG.2 / SP.1);
determinism_max_abs_diff 0.0; 0 program builds after warm-up on every cell; isolation reach (F339) met by
test_packed_fast_tier / test_packed_deep_sweep / test_served_isolation.

Ladder vs SP.1 (the committed code's gate): device time over the 48 ladder_lanes*_device_ms cells -0.07 ms a cell on
average (27 of 48 lower, each within the ladder's +-1 ms noise; the head saves ~0.05 ms a packed chunk); walls -0.08 ms
on average over 112 wall cells (noise).

**An output changed (owner rule 2026-12-05: reported, the change left in the tree).** 291 of the 294 err / top5 values
are bit-identical to SP.1; three differ, all in test_chunk8192_reference's 40-layer state check, the re-index layers'
top-k index lists:

| metric | SP.1 (= MG.2) | MO.2 | MO.2 re-run (same build, scratch results) |
|---|---|---|---|
| err_state_topk_idx_L28 | 0.13317501544952393 | 0.1331745982170105 | 0.1331745982170105 |
| err_state_topk_idx_L32 | 0.13470971584320068 | 0.13471472263336182 | 0.13471472263336182 |
| err_state_topk_idx_L36 | 0.12271195650100708 | 0.12271660566329956 | 0.12271660566329956 |

(limits 0.364 / 0.346 / 0.319.) Deterministic (the re-run gives the same values). Every other state (window KV L0-L39,
compressed KV, index keys, candidates L20, top-k L2 / L8 / L14 / L20 / L24), every err_layer_L* and the final hidden
are bit-identical, and the moe_head op's outputs are bit-identical at 8192 tokens in both orders, so the inputs of those
top-k calls look unchanged while a few picks (~2-21 a layer) move. Not isolated. Candidates: state a new head kernel
leaves on its cores for the next program (K-82's pattern; #68566's half-sync DEST / packer L1 accumulation), or tied
picks whose order changed. Reach: the shipped serving path never runs the re-index layers (DECODER_SKIP=decode,
DS41-556). The walls, isolation, skip-positions and determinism units are unaffected. DS41-566.
