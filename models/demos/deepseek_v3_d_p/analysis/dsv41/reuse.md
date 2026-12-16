# Estimator reuse for DeepSeek V4.1 Flash prefill

**Start with GLM’s four MoE calls and the valid-pair SDPA helper.** The former give us execution boundaries and resource checks. The latter supplies a compute term. Neither gives the elapsed time of the fused prefill graph.

Paths below use these fixed roots. Line numbers refer to the named revisions.

| Name | Revision | Repository path |
|---|---|---|
| Main | `c2ef87409a1` | `models/demos/deepseek_v3_d_p` |
| Ops | same | `ttnn/cpp/ttnn/operations` |
| DJ | `554541d6bae` | `models/demos/deepseek_v41_flash_d_p` |
| Results | same | under DJ, `bringup/ledgers/galaxy_8x4-full/results` |

Scope is single and packed serving with decoder skip set to decode. Count 20 transformer blocks and a conditional L20 compressor head. The prefill load omits unused decoder weights but retains served slabs and protocol entries (DJ `tt/model.py:1161`, `tt/settings.py` serving load). Keep embedding and handoff costs outside the repeating blocks.

## GLM reuse boundary

Main `tt/runners/adapters/glm_5_3.py:57` selects the block. Main `tt/moe_block/moe_block.py:331–365` invokes the four programs below. DJ `tt/moe_block_v2_adapter.py` uses a fork with whole token rows. Compare the two at identical input and output boundaries, including rearrangements. Main `tests/moe_block/block_cases.py:37–50,382–386` supplies synthetic GLM and V4.1 cases. Use the real checkpoint and captured routes for load distributions.

Main `tt/moe_block/moe_block.py:134–149` calls `moe_block_plan` and `plan_moe_head` for fit. Ops `experimental/moe_block/moe_head/device/head_model.hpp` describes resources and routes. Use those facts to reject impossible layouts and describe the actual schedule. No direct fused time estimator was identified there. The separate `models/demos/glm53_flash/tt/roofline.py` models decode. GLM’s prefill manifest `tt/runners/manifests/glm53_4x4.json` sets SP4 × TP4 and chunk 2,560. Re-evaluate for DeepSeek dimensions and both chunk sizes.

In the following tables **R** means Results `RA.1_roofline.py`, function `roofline(sec, op, shape, pos, cores)`. It returns named per-call estimates in ms or `None`. **Adapt** means retain the indicated work terms after checking semantics. **Missing** means the surveyed sources lack a sufficient term. Keep it explicit until derived.

| Fused call | Reuse decision | Work to resolve |
|---|---|---|
| `moe_head` | Adapt R87–91 | Shared expert and router GEMMs, input gather and reduction. Add routing exchange, selection, planner and dispatch preparation. Trace whether FFN feed already placed inputs on peers before charging the gather. |
| `sparse_dispatch_2d` | Adapt R44,92–93 | Replace uniform 31/32 remote share with actual source-to-destination routes, local hits, payload splitting and bottleneck link. Include mandatory input reads and remote output writes. |
| `routed_experts_combine` | Adapt R94–97 | R assumes 1,536 assignments per chip and 12 experts at chunk 8,192. For 5,120 × 6 / 32 the mean is 960. Use busiest-chip counts, active weight sets, padding, activation, combine arithmetic and return links. Avoid a second combine transfer. |
| `moe_tail` | Adapt R98–100 | Verify shared contribution movement, accumulation and final layout. Count output conversion and residual work only where the target returns or consumes those tensors. |

For changed expert parallelism specify replication and intermediate sharding separately. Check memory fit, dispatch fan-out and the shared expert partition even when whole-token dense work uses TP1. Treat ideal work, actual scheduled core allocations and measured time as distinct outputs.

## Other serving operations

Ops paths below name the operation directory. Profiler hooks are `create_op_performance_model` in its device operation source. They may require live tensors. Host estimators need explicit dimensions and hardware inputs.

| Family | Reuse decision and evidence | Required specialization or gap |
|---|---|---|
| Dense, grouped and fused projections | Adapt R45–58 and Ops `matmul/device/matmul_device_operation.cpp:3767` | Replace shape-string matches with dimensions, batch/group multiplicity, physical padding and precision. Count the fused 1,280 + 512 projection once. Charge TP reductions only for split contractions. Include reads missing from R56 and verify accumulator/output widths. |
| mHC, residual, RMS and Engram add | Adapt traffic only from R70–75. Missing arithmetic. DJ `tt/model.py`, `tt/mhc.py` | Trace pre, post, collapse and embedded normalization. Count four streams, coefficient generation, reductions, SFPU work and external results. Persistent streams remain live even when intermediate writes disappear. |
| Embedding and Engram at L1,14 | Adapt R76–79 for device projection and exchange. Host lookup and upload missing at R130–132. DJ `tt/engram.py` | Distinguish embedding from table lookups in compressor calls. Include host hash, random reads, conversion, PCIe path, device row exchange and exposed wait. No GPU or device-copy duration as proxy for host transfer. |
| RoPE, window KV and compressor | Adapt R57–63,128–129. Missing pair pooling, norm and cache updates. DJ `tt/compressor.py`, `tt/attention.py` | Count tables, rotated suffix, window carry and writes. Charge ratio-2 gate and pair mixing at L2,8,14 only. L20 writes ratio-1 rows for new history, without scoring or MoE. |
| Index keys and selection | Adapt R101–111 and Ops `experimental/indexer_score/device/indexer_score_device_operation.cpp:846–912` | Reuse causal tile counting for compatible aligned inputs. The hook uses a scheduled grid and reserves ring workers. Separately account for valid lengths, shard starts, key exchange, ReLU weighting, maxima and two-level selection. R’s hardcoded valid width cannot cover arbitrary positions. |
| Window and sparse SDPA | Reuse Ops `transformer/sdpa/device/sdpa_perf_model.cpp:18` function `compute_sdpa_ideal_cycles_for_valid_pairs` for QK and PV cycles. Adapt R64–69 for traffic. | Supply valid pairs per batch member, 64 heads, 512-wide K=V, fidelity and cores. Sum each query’s causal window and valid selected rows. No second causal halving. Include sink, softmax, index reads and format conversion. Bracket DRAM traffic between unique selected rows retained and no cross-query reuse. |
| Cast, pack, unpack and served state | Adapt R116–123. Missing scale computation, packing and padded updates. DJ `tt/runners/kv_contract.py`, `tt/index_keys.py` | Separate served FP8 192-byte rows from decoded working storage. Reconcile R117 and R120 output byte assumptions. Count new rows, replay, prefetch and batched targets from actual ranges. |
| Gather, exchange, stage and serving transfers | Adapt Ops `ccl/all_gather/device/all_gather_device_operation.cpp:130` and R80–86,124–129. Missing partial-range engine schedule and stage transport. | Use receiver demand, diameter and DRAM terms for compatible gathers. Model topology, deduplication, multicast and actual transmitted rows. DJ `tt/single_gather.py` and `tt/gather_hide.py` identify eligible phases and deadlines. Count each byte once per required movement and charge exposed waits at first use. Include snapshot sends and acknowledgements. |
| Other calls and execution gaps | Missing unless covered by the fused boundary. Results `RA.1_rows_wd4.json` | Classify pointwise operations, clones, slices, layout changes and partitions as actual transfers, computation or views using implementation evidence. Keep host dispatch, contention and uncovered calls visible. |

## Reconciliation checks

Results `RA.1_report.md` identifies historical WD.4 packed 4 × 2,048 serving data at `aae21931bb4`. Use `RA.1_rows_wd4.json` and select one key per history. Do not sum the ordinary and `|serving` variants. Per `RA.1_extract_wd4.py` the call count is from the first run and measured ms already aggregate the matching calls before taking the median. Multiply a per-call estimate by count, never the recorded ms. Summed profiler rows alone cannot establish overlap or end-to-end latency.

| Ordinary steady key suffix | Rows | Calls | Distinct op names | MoE calls | Gather engine calls |
|---|---:|---:|---:|---:|---:|
| 131072 | 663 | 696 | 43 | 80 | 0 |
| 1024000 | 675 | 746 | 47 | 80 | 44 |

The long case still records `block_max_bf16`, `block_gather` and `block_keys` at L2,8,14. DJ `tt/indexer.py:201–204` records their replacement with two-level selection. Preserve them only for historical reconciliation. Similarly, R has no gather-engine case. Confirm the current execution trace and loader settings before comparing with new results.

First validate one L8 → L9 pair and the L20 head. Require one source search across that pair, per-layer attention, and no decoder search at L20. Repeat with short history, uneven expert routes and a long case exercising the engine. For each layout report missing work and exact graph differences alongside any measured residual.
