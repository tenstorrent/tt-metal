# GLM-5.4 G2 performance recovery

**Goal.** Keep the shared window’s DRAM savings and recover the performance of the original four-chunk ring on every affected workload. Keep the ring enabled by default until all release gates in section 5 of `SHARED_WINDOW_PLAN.md` pass. This plan covers two experiments. Neither changes migration or the layer completion contract.

## Recovery gate

Use the four-chunk path at [e3686315f16](https://github.com/tenstorrent/tt-metal/tree/e3686315f16eb2c00cf5388d18960b8b6e4b92c4) as the reference. The measurements below used the ring and serial shared paths in the working tree based on `c2ef87409a1`. The intervening commit only touched Quasar. Confirm that the flag-off path still matches the frozen ring before using it for paired runs.

| Workload | Four-chunk ring | Serial shared | Recovery target |
|---|---:|---:|---|
| G2 median per 5,120-token chunk | 128.526 ms | 130.340 ms | Recover 1.815 ms per chunk |
| G2 p95 per chunk | 128.579 ms | 130.429 ms | Recover 1.851 ms per chunk |
| Window update, aligned / rotated / short | 107.47 / 107.39 / 107.32 µs | 146.56 / 139.60 / 139.25 µs | Match each shape separately |
| SC1 throughput, 1M request | 13,693 tokens/s | 13,654 tokens/s | At least ring throughput |
| SC1 time to first token | 69.78 s | 70.11 s | At most ring TTFT |
| SC4, 33 slots | Unmeasured | Unmeasured | Measure both layouts on four Galaxies |

The numbers are historical anchors. Use a fresh matched ring run for acceptance. The G2 figures come from an isolated 28-layer replay without interstage traffic. Window figures are medians of 20-replay batch means. SC1 has only two requests per layout. See the [measurement report](https://glm54-window-review-1612.tenstorrent-9495.chatgpt.site/#timings) for the original distributions and limitations.

**Pass** when the candidate matches or beats the ring on median and p95 latency for each affected operation, MLA and transformer-block case, G2 chunk time and TTFT, and matches or beats throughput on SC1 and SC4. Keep the existing CI bands and explicit runner checks. A faster pipeline cannot offset a slower component. In particular, hiding a slower window update behind attention leaves the standalone window gate open.

**Decide ties using measured noise.** Before comparing candidates, repeat ring versus ring under the same conditions to record per-workload variability. Target zero regression. Repeat any small or inconsistent loss in reverse order. A reproducible slowdown fails even if it falls inside a CI band. Missing, unstable or inconclusive measurements block release. Retain raw samples, run order, revision, placement, median, p95, range, sample count and tokens/s. Claim a speedup only beyond measured noise.

## Ordering both tasks must preserve

1. Finish dispatch for layer N. Sparse SDPA reads its own compact buffer. The window workspace is now available to the transfers.
2. SAVE N must finish all remote writes before signaling completion for N. Keep the existing block order of MLA including output projection, pass-specific KV acknowledgment, residual, then FFN. Do not move the acknowledgment or defer SAVE to the FFN.
3. RESTORE N+1 must finish before the next workspace write. An early restore requires a consecutive pass-2 layer on the same stage, chunk and slot with exclusive workspace ownership. Keep this decision separate from bank A pre-send eligibility, which also requires a shared top-k set.
4. Restore the first layer normally and save the last layer without looking ahead. Fall back to the serial path when the successor is unknown. Never carry a prepared workspace across a chunk, slot, pass or trace boundary without a matching producer.

## Task 1 — Overlap the existing transfers with sparse SDPA

**Change.** Use the stage schedule in [transformer.py](transformer.py) to identify the next eligible layer. In [mla.py](mla.py), start attention after compact dispatch. Reuse the [sub-device manager](../mla/mla.py) to enqueue SAVE N, RESTORE N+1 and then the optional bank A prefix send on the dispatch sub-device. Join both sub-devices before leaving attention. Skip exactly one redundant RESTORE in the receiving layer. Keep the two existing transfer calls distinct for this task.

| Case | First placement to test | L14 serial → overlap | L62 serial → overlap |
|---|---|---:|---:|
| With pre-send | 80 attention cores, 36 dispatch cores | 603.1 → 511.2 µs | 998.3 → 935.6 µs |
| Without pre-send | 108 attention cores, transfer worker on the remaining row | 490.7 → 392.9 µs | 609.4 → 514.5 µs |

These are isolated schedule medians on 32 Blackhole chips with 33-slot history, 24 batches of 20 replays per case and the same grid within each comparison. L14 and L62 identify the two 1M top-k captures. The probes used a prefilled compact buffer. The standard 80-core split gave no benefit for L14 without pre-send. Running independent history traffic and pre-send simultaneously on three sub-devices stalled. Keep fabric work ordered.

**Validate.** Exercise all 21 pre-send and six group-crossing transitions in the 28-layer schedule, then disable pre-send throughout. Cover eager and traced execution, changing device metadata and the receiver actually consuming the prepared rows. Check the changed attention grid against the original numerical reference. Delay a peer and verify that the pass-2 acknowledgment waits for the correct history, still precedes the FFN, and no workspace is overwritten early.

**Task checkpoint.** Demonstrate lower integrated G2 latency than serial shared, with no reproducible regression in either pre-send mode. Record each remaining gap to the ring. If overlap alone recovers performance, keep it as the simpler candidate while evaluating fusion independently.

## Task 2 — Fuse SAVE N and RESTORE N+1

**Change.** Add a paired mode to `window_history_transfer` in the [dispatch operation](../../../../../ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device) and its fabric kernel. Reuse both single modes at the edges. For 28 consecutive layers this gives one initial RESTORE, 27 paired calls and one final SAVE, reducing launches from 56 to 29.

Share fabric setup and test one entry and exit barrier per pair. SAVE reads up to 128 current rows for N. RESTORE reads up to 127 older rows from N+1’s distinct history. Preserve separate addresses, receiver readiness and completion counts when peers coincide. Prove staging-buffer lifetimes before sharing storage. Handle request-start clearing, short chunks, rotation, wrap and idle peers. Account for all persistent and transient L1.

**Validate.** First compare fused versus two separate calls at the same execution point with overlap disabled. Then compare fusion plus overlap against Task 1 alone. Use byte-tagged histories, poisoned scratch and delayed peers. Check exact payloads, inactive slots, bank A, cached replay and the same acknowledgment ordering. A pair measured 94–96 µs and an empty SAVE 35–36 µs. The latter includes setup and synchronization. It cannot predict the fused saving.

**Task checkpoint.** Require a measurable reduction in standalone paired transfer time. Retain fusion only if it closes a remaining gate or improves integrated latency beyond noise without introducing another regression. Never add the isolated fusion saving to time already hidden by overlap.

## Final comparison and release decision

- Compare the frozen ring, serial shared, overlap only, fusion only and both together. Use matched hardware, power, cache inputs, slot count, context, trace settings and warmup. Interleave ring and candidate in both orders. Start with five warmups and 30 timed G2 replays per run. Report the gap to the ring at each checkpoint.
- Extend `test_glm54_window_perf.py` to time a whole 28-layer update sequence. Include metadata, the initial restore, every write and transfer, the final save and all waits. Compare against 56 ring writes including their metadata. Report the total and divide by 28 for per-layer cost. Keep the single-layer and batch tests, including rotated and short chunks. Do not count hidden work as free in the standalone comparison.
- Run the [original CI matrix](https://github.com/tenstorrent/tt-metal/blob/e3686315f16eb2c00cf5388d18960b8b6e4b92c4/tests/pipeline_reorg/blaze_models_prefill_tests.yaml#L1001-L1090), the two-bank transformer-block benchmark, packed writer and single- and dual-input dispatch regressions. Keep scaled FP8 and BF16, stage handoff, wrong-history and slot-reuse checks. Preserve all thresholds, references and expected failures. New failures, unexpected skips or non-finite outputs block rollout.
- Run the [1M prefill jobs](https://github.com/tenstorrent/tt-metal/blob/e3686315f16eb2c00cf5388d18960b8b6e4b92c4/tests/pipeline_reorg/blaze_models_prefill_tests.yaml#L1757-L1810) on SC1 at five slots and SC4 at 33. Record explicit throughput, TTFT and finite-output verdicts separately from numerical accuracy. Measure real G2 stage times independently.
- Recheck the measured 394.08 MiB/chip window DRAM saving. Require net G2 savings, no increase in peak memory or worst-bank occupancy on any stage, no new OOMs and unchanged supported slots and context. Resolve the extra 64 bytes per regular L1 bank. Capture per-bank snapshots around trace capture and at peak load.
- Select the simplest candidate that clears every gate. If none qualifies, leave the four-chunk ring as the default, keep migration disabled and report remaining gaps by workload.
