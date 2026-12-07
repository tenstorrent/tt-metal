# MO.1: main's latest MoE (#67451, #68418) ported into ttnn.bringup.ds41.moe_block

Owner 2026-12-07. No main rebase: the fork's files only (ttnn/ttnn/bringup/ds41/moe_block, ds41/host/moe_weights.py),
plus the model's settings text, a stale test fix and docs. No change outside the ds41 fork and the model (no
NON-MODEL CHANGE). Method and commands: BREADCRUMBS.md "MO.1"; fork history: ds41/moe_block/CHANGELOG.md (last entry).

## 1. What was taken from main (git log df3639eede3..origin/main -- .../experimental/moe_block)

| Commit | Taken | Notes |
|---|---|---|
| f5150b88a56 (#67451) flat_routed_expert: gate/up compile-time rows + matmul_block_k, row passes, x split per row pass, forwarder depth 6 / 3, VC 3 for x, weight-stream start-up cap, 1 read in flight, combine hand-off trailers by turns | yes | merged; weights_nk re-applied on main's new matmul_x_block (transpose = kWT). DS41 (12 experts a chip, half-width units, 20 K blocks): the start-up cap and "1 read in flight" do not apply; the rest does |
| e2f4dec3817 (#68418) combine + sparse_dispatch_2d rows at any fabric payload; cheaper combine port-writer loop; 16 headers when split | yes | replaces the fork's split rows (below) |
| 8d386b87371 (#67593) alignments from the op's device (flat_routed_expert plan / factory) | yes | get_device_properties exists in this tree; builds |
| 0ca592301f0 (#67595) CCL alignments / Program(device, desc) (moe_block factories) | yes | builds |
| 5a110567cd8 (#66116) deprecate TensorAccessorArgs::create_*_interleaved | **no** | needs ttnn/tensor/tensor_utils.hpp, absent in this tree; no behaviour (placeholder accessors). Reverted from the "theirs" copy before the merge |

Method (P1.7's): mechanical copies of main's moe_block at df3639eede3 (base) and origin/main less #66116 (theirs) through
fork_op.rewrite + isolate_namespaces + the fork's namespace fixes + clang-format 19.1.4; the base copy equals the fork
up to its deltas (checked first, DS41-559). Then git merge-file per changed file: 25 clean, 7 conflicted (resolved by
hand: the stand-in include, x pieces, gate_up_compute's two matmul loops, and the split-rows files taken from main);
Not taken either: #67451's Python-only FLAT_PACKING_FIELDS / same_packing (the standalone FlatRoutedExpert wrapper in
ds41/host/moe_weights.py): DS41 never builds FlatRoutedExpert from packed weights (tt/moe_block_v2_adapter's
_ROUTED_PACKING keys the same fields), and the first gate --check failed F339's isolation reach on it (every metric
passed): left out, the gate re-ran.

## 2. Delta table after MO.1 (fork vs main 0ca592301f0 less #66116)

Changed lines against main's file after the mechanical rewrite and clang-format: 645 (before MO.1, vs df3639eede3: 731;
registration prefixes / namespaces / CMake target included in both).

| Delta | Status | Why |
|---|---|---|
| Split rows (`row_pieces`, dispatch + combine, ~89 lines) | **retired: main took it over (#68418)** | main sends DS41's 10240 B rows at the 6208 B payload as 2 pieces of 5120 B, the combine's 32 B trailer with the last: the same split. Our code in combine_program.{hpp,cpp}, combine_names.hpp, combine_port_writer.cpp, sparse_dispatch_2d_{plan.hpp, device_operation.cpp, program_factory.cpp, names.hpp, port_writer.cpp} is now main's text (only the dispatch error string names the fork) |
| The head's fp32-tile payload check (head_gather_program.cpp) | stays | main does not check that the router logits stream's payload holds an fp32 tile |
| `FlatLayoutOptions.weights_nk` | stays | DS41's [N, K] e2m1 groups along K (DS41-35); re-applied on #67451's matmul_block_k calls |
| `FlatLayoutOptions.x_min_piece_bytes` | stays (option), **no-op at DS41's shapes** | #67451 moves x a row pass's rows (XR 1 of MT 2: 8704 B) as one piece a row tile; min8k picks the same 1 x 8704 B (DS41-558). Measured: flat op 0 vs 8192 within 0.08 %, bit-identical. Retire with the EXPERT_X_PIECES setting (owner) |
| `FlatLayoutOptions.down_banks_nearest` (MOE_DOWN_BANKS) | stays | the weight cache's layout (DS41-430); #67451 did not change the packing facts |
| `MoEBlockConfig.shared_scatter_columns`, `router_canonical_sum` | stays | untouched by main's commits |
| `MoEBlockConfig.shared_owner_tail` (MX.1) | stays | untouched by main's commits (moe_tail_program_factory.cpp merged cleanly with #67595) |
| common/mesh_chip_exchange stand-in | stays | #66944's API needs MeshDevice::coowner_context() (DS41-429) |
| MT.1 kernel_lib includes | stays | untouched files |

## 3. Weight cache

The routed-weight packing facts are unchanged: tests/test_p17_moe_plan.py on the new build, packing key pe43c82f09b5 at
chunk 8192 and 5120 (as P1.7): every cached .moe_blk file is reused, nothing rebuilt. (The full plan key moved to
101f3992dbfe; the adapter keys files on the packing key.)

## 4. Probe (F340) and checks

Op level (resident runner, mesh only, 0 model loads; a C++ change cannot switch inside one load, so the off side is
the committed code's record on the same tests):

| check | before (record) | after |
|---|---|---|
| flat routed expert, 12 experts x M a chip, shipped x_min_piece_bytes (test_p17_x_pieces) M 64 / 256 / 512 / 1024 | 0.545 / 0.764 / 1.434 / 2.748 ms (P1.7) | 0.541 / 0.721 / 1.337 / 2.571 ms (-0.7 / -5.6 / -6.8 / -6.4 %) |
| x_min_piece_bytes 0 vs 8192 | -1.2..-15.3 % (P1.7) | within 0.08 %, bit-identical (both 1 piece) |
| the MoE block, dsv41_flash case vs fp32 host reference, chunk 2048 / 5120 / 8192 (test_p17_moe_block_fork), 6208 B payload, rows in 2 pieces | PCC 0.99419 / 0.99415 / 0.99415 | PCC 0.99419 / 0.99415 / 0.99415; 5 / 5 / 5 repeats bit-identical; no hang |
| plan (test_p17_moe_plan) | routed 80 matmul cores, head 88 / 110 | same |

Model level (tests/perf/test_wd1_chunk_time.py, layers 0-20 under DECODER_SKIP=decode, the gate's packed env, 4x2k
steady; off = WD.3's record of the same probe and cells; raw on: /scratch/dnijemcevic/mo1/mo1_on.json.gz):

| cell | wall off -> on (median of 7) | device off -> on (ladder) | routed_experts_combine device | MoE ops' spans |
|---|---|---|---|---|
| 131,072 | 89.42 -> 89.55 | 80.79 -> 79.76 | 20.94 -> 20.04 (-0.90) | 39.95 -> 38.85 |
| 1,024,000 | 105.25 -> 105.65 | 96.00 -> 95.60 | 19.48 -> 18.70 (-0.78) | 36.34 -> 35.58 |

The combine (experts + combine in one program) is -0.8..-0.9 ms a chunk at both positions; moe_head +0.16..+0.28
(its program did not change: a wait), dispatch and tail flat. Wall flat within noise. Host enqueue is not comparable:
the held process now runs without TT_METAL_SHM_TRACKING_DISABLED (DS41-553; WD.3 had it), +5 ms on both cells; the MoE
ops' own host times are unchanged. 0 program builds after warm-up. Probe record: results/probes/MO.1.json (pays).

## 5. Core map (rule 18)

Unchanged: routed experts 48 gate/up + 32 down = 80 matmul cores; the head's shared expert 11 x 8 = 88 (8192) / 11 x 10
= 110 (5120); ports, relays, injectors, accumulators, movers: the whole grid as main places them.

## 6. Per-chunk values (rule 20)

None touched on the host. Row pieces and the header count are compile-time args from the payload the mesh opened
with (fixed at open); the forwarder depth is per schedule entry on the device; no new program-cache key per chunk.

## 7. Gate

See section 8 (filled after the gate).
