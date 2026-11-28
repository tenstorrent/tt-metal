# Self-Reflection: all_gather_rms_norm (reiterate `73e2c368790d`)

## Summary
- **Blind pass:** clean. Golden had 1512 passes, 128 expected failures (`xfail_expected`) and 10 `INFEASIBLE_L1` skips. Regression passed 32/32, the 128 ring-mock cells were skipped (they run only in the exhaustive tier), and there were 0 translated cells. `verifier_report.json` reports `supported_fail` 0 and `xpass_drift` 0.
- **Perf:** the target went from 25.58/25.95 µs to 9.28/9.86 µs (fastest/slowest chip). Refinements 2–4 and Perf 1–2 account for all of it.
- **Most important finding (framework level):** the harness reverted 2 of the 5 queued refinements on failures that it never attributed to the op.
  - **R1** was reverted for 137 "regressions". Every one of them was a host-side `Cannot create file …` error from the kernel JIT cache.
  - **R5** was reverted for a single first-cell hang right after fabric init. That cell is on a path R5 says it did not change.
  - Perf 1 then rebuilt both ideas and graduated them, so the two refinement runs were wasted work.
- The remaining findings are helper-doc corrections from the perf bypass tables, and one blind spot in golden coverage around the new, narrow-domain perf paths. No op-level correctness problem is visible.

## 1. Golden coverage (`eval/golden_tests/all_gather_rms_norm/feature_spec.py`)

There were no blind failures, so there are no failure clusters to work from. The one finding below is about coverage of new code paths.

**G1. The perf-graduated `gather_first` path is exercised by one golden shape only, and the facets that select it are invisible to the axes.**
- **What:** Perf 2 graduated `gather_first` behind a gate of mostly shape-derived conditions:
  - `not balance`, i.e. `R·W_local_tiles < BALANCE_MIN_TILES = 64`
  - `geo.R >= L`
  - `G·n_active <= Nw` (the breadcrumb gives this as "R<=26")
  - `k == 1` and `gather_tiles == 1`

  No `INPUT_TAGGERS` axis captures R, R·W_local_tiles or the BALANCE_MIN_TILES threshold. Among the INPUTS, only `(1,1,640,32)` (R=20, 20 tiles) lands in this path. All 73 passing LN × `fp32_dest_acc_en=False` × interleaved × Ring/2-link cells are on 4 shapes. Only the 640x32 cells (19 of them) take `gather_first`; 640×384 and 1×640×1792 fall into `balance`. Perf 2 itself says "Wide shapes are untested".

  The cw>1 combination (gather_first with the leftover R1 chain) and both R-boundaries have no golden cell.
- **Evidence:**
  - `all_gather_rms_norm_program_descriptor.py:927`: `balance = ring and G % 2 == 0 and G >= 4 and geo.R * geo.Wlt >= BALANCE_MIN_TILES`
  - `all_gather_rms_norm_program_descriptor.py:946-964`: the `gf = bool(... and not balance ... and G * split.n_active <= Nw ... and geo.R >= L ...)` gate
  - `perf-coordinator_breadcrumbs.jsonl` (reit_p2 gather_first verdict): "2 links, R<=26"
  - `changelog.md:770`: "Wide shapes are untested"
- **Recommendation:** propose three `LOOSE_CASES` built on the LN base (`norm_type=layer_norm, beta_mode=beta, fp32_dest_acc_en=False, bf16, INTERLEAVED, dram_interleaved, Ring, num_links=2, cluster_axis=1`):
  - `(1,1,64,32)`: R = L = 2, the minimum. This is the `R >= L` edge.
  - `(1,1,64,64)`: R=2 with 2 W tiles, so `cw > 1`. gather_first runs with the R1 chain rather than `comb_norm_chain`.
  - `(1,1,832,32)` and `(1,1,864,32)`: R=26 and R=27, either side of the worker-count bound.

  Don't add a tagger: nothing failed. If a future blind fails on one of these, consider a `slot_tiles` tagger (`R·⌈W_local/32⌉` vs 64).
- **Confidence:** med. I read the gate off the descriptor but did not evaluate the `batch_chunks·run_pages` term for every case.

## 2. SUPPORTED honesty (`all_gather_rms_norm.py` SUPPORTED / EXCLUSIONS)

No findings; SUPPORTED is honest at blind.
- Blind counts: `supported_fail` 0, `xpass_drift` 0, `xfail_wrong_mode` 0.
- The 128 xfails match the two EXCLUSIONS exactly: 92 × `{float32, fp32_dest_acc_en=False}` and 36 × `{bfloat8_b, w_non_aligned}`.
- The 10 `INFEASIBLE_L1` skips are all HEIGHT_SHARDED, bf16, `cluster_axis=1` and W_local ≥ 4096. All 10 fail with an output-shard `bank_manager.cpp:495`, not a CB error, so they are correctly uncharged.
- The previous run's lone `supported_fail` (128×8192 bf8b HEIGHT_SHARDED LN, `cluster_axis=0`) now passes.

## 3. Helper / reference docs

**H1. The mcast pipe *has* a counted signal. The bypass row claims it doesn't. What is actually missing is a *linked* count.**
- **What:** Perf 2's row says the linked flag is one-shot and "there is no counted variant (value i + 1 after slot i)". In fact `DataReadySignal::Counter` exists: it is monotonic and `receive_signal(round)` returns `round + 1`. Its one real limitation is that Counter is not linked: the payload is written, then a write barrier, then an atomic. The raw code avoids that per-slot barrier by multicasting a linked payload followed by a Flag write whose value is `i + 1`. Flag mode's `send()` always signals `VALID`.
- **Evidence:**
  - `mcast_common.hpp:16-17`: "Counter is monotonic and uses absolute work rounds"
  - `mcast_pipe.hpp:148`
  - `mcast_pipe.inl:235-247`: the Counter path is unlinked and runs `async_write_barrier`
  - raw site: `all_gather_rms_norm_port_reader.cpp:203-215`
- **Recommendation:** in the `mcast_pipe.hpp` header, document the Counter/Flag trade-off: "Counter = progressive multi-slot consumption at one write barrier per round; Flag = linked, one-shot". Consider a Flag `send(src, dst, size, value)` overload (sketch below).
- **Confidence:** high on the doc. Med on whether the overload is worth adding.

**H2. The fabric bypasses (Perf 1 `far_copy`, Perf 2 raw scatter) come from one gap: a `FabricStream` binds one route at `open()`. Scatter itself is already in the helper.**
- **What:**
  - `arm_scatter_write` / `write_scatter(dst_noc_addrs, n, src)` already scatter up to 4 chunks to arbitrary peer NoC addresses, which is exactly the "one chunk per destination worker" packet that gather_first needs.
  - `line_unicast_route_info_t` already carries a 2D `dst_chip_id`, which `fabric_set_line_unicast_route` uses for HybridMesh headers.
  - What neither row could express is sending from one port CB on **two routes** (the peer, and the 2-hop far chip) over one connection.
  - The reference says this library is "[unmeasured]: no example here uses it", and documents routes as 1D hop counts only.
- **Evidence:**
  - `ccl_helpers_dataflow.hpp:343,430` (the scatter API)
  - `worker_routing_utils.hpp:15-20,63-64` (the route_info union and its 2D use)
  - in-code reason at `all_gather_rms_norm_port_sender.cpp:322`: "no … helper scatters one-tile chunks … on two routes (peer, 2-hop far) from one port CB"
  - `.claude/references/blackhole-ccl-kernels.md:426,450`
- **Recommendation:**
  - Doc: in `ccl_helpers_dataflow.hpp` and in §12 of the reference, state that the 2D route is set through `route_info.dst_chip_id` (not `unicast_route(num_hops)`) and that scatter targets arbitrary cores.
  - Capability: allow a route override per `arm_*` (sketch below).
- **Confidence:** med. The 2D `dst_chip_id` path through the helper is unverified on hardware.

**H3. Minor: Perf 2 probed the fabric NoC-multicast write even though the reference already says the router asserts on it.**
- **Evidence:** breadcrumb (stats_round_v2): "Fabric NoC-multicast write: router ASSERT(false), inexpressible"; `blackhole-ccl-kernels.md:131` already documents "the router asserts on both".
- **Recommendation:** none for the docs. See P3.
- **Confidence:** low.

#### Helper gaps (perf)
| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `noc.async_write_zeros` / `dataflow_kernel_lib::zero_tile` (gather-tile zeroing) | capability | **too-hard / undocumented**. The replicate half already exists: `local_copy_helpers_dataflow.hpp:60-95` `set_read_state`/`read_with_state` is the self-aimed copy loop that was written raw at `reader.cpp:213-221`. Only "zero 1, replicate N" is missing (`l1_helpers.hpp:50-54` zeroes one tile only). **Both ns are ~equal at whole-op level ("whole op flat"), so all of the cost went into avoiding the API.** | Perf 2 row 3; `all_gather_rms_norm_reader.cpp:208-221` | Add `zero_tiles(dfb, n)` that zeroes one tile and replicates it with `read_with_state`. Cross-reference `local_copy_helpers` from `l1_helpers.hpp`. |
| kernel_lib mcast pipe (progressive slot count) | capability ("no counted variant") | **undocumented** for the count itself (Counter mode exists); **missing** for the linked count | H1 | Document the Counter vs Flag trade-off; add a Flag `send(..., value)` overload. |
| ccl `FabricStream` (far duplicate, Perf 1; raw scatter to workers, Perf 2) | capability | **undocumented** for scatter-to-cores and the 2D chip-id route; **missing** for multiple routes on one connection | H2 | Per-arm route override. |
| eltwise_chain: one SFPU body over several DEST slots, and row-sum + in-register column broadcast (`LnCombTerms16`, `LnCombFinalize16`, `cnc_body`) | capability | **missing**, but mostly *not* a bypass. `LnCombTerms16`/`LnCombFinalize16`/`LnLocalStats16`/`SfpuRowSum` are custom elements on the chain's own `UnaryOp`/`BinaryOp`/`TernaryOp` bases (`compute.cpp:398-470,569`). The true raw window is `ln_cnc` (`compute.cpp:1317-1345`): 7 DEST slots preloaded from 5 CBs *before* the gather CB wait, which the chain cannot hold. | Perf 1 row 1, Perf 2 rows 1/2/6 | Promote the op-local `SfpuRowSum` element (`compute.cpp:428`) to kernel_lib; 3 graduated ideas use it. Consider letting the chain pre-load slots before a mid-window `cb_wait_front` (sketch below). |
| eltwise_chain `LnLocalStats16` (local stats) | capability | **too-hard, near-equal**. The helper-only reorder reached 14420 ns against 14261 ns raw. It recovered ~67 % of the 487 ns win, so the raw body bought only ~0.16 µs (~1 %). | Perf 2 row 2 | Keep it, but log it as a candidate for a helper-side "mean + centred square-sum in one window" element rather than more raw SFPI. |
| eltwise_chain one-hot column pick / fp32 held across a CB wait in 16-bit DEST | capability | **missing**. confidence: low, from a single site. | Perf 2 row 6; `compute.cpp:243,361` | None proposed; too op-specific. |

Unrecorded-bypass check: the perf-phase raw NoC/fabric calls are all covered by the rows above. The remaining raw sites (`transpose_gathered`, the trid pipeline, `stage_dist_block`) predate this run's perf phase; `stage_dist_block` was already reported in the previous self-reflection.

```cpp
// H1 — confidence: med (derived from port_reader.cpp:203-215)
template <SourceL1Guard G = SourceL1Guard::Guard>
void SenderPipe<..., DataReadySignal::Flag, ...>::send(uint32_t src_l1, uint32_t dst_l1, uint32_t size, uint32_t value);
// call site:   for (i...) { wait_complete(i); pipe.send(slot_src(i), slot_src(i), slot_bytes, /*value=*/i + 1); }
// receiver:    ReceiverPipe<...>::wait_at_least(uint32_t value);   // noc_semaphore_wait_min, no reset

// H2 — confidence: low (two call sites, one op)
ScatterWriteChannel<ConnT> FabricStream<ConnT>::arm_scatter_write(uint32_t chunk_bytes, uint32_t n,
                                                                  const line_unicast_route_info_t& route_override);
// call site:   auto near = s.arm_scatter_write(page, 4);  auto far = s.arm_scatter_write(page, 4, far_route);
//              near.write_scatter(d_near, nt, src); far.write_scatter(d_far, nt, src);

// chain pre-load — confidence: low (one site, ln_cnc)
eltwise_chain(Preload<CopyTile<cb_xs, D4>, BcastRow<cb_gamma, D5>, ...>{}, WaitThen<cb_gather_rows>{}, CnCBody{});
```

## 4. Agent prompts / harness

**P1. The completion gate counts host infrastructure errors as op regressions. A correct R1 was reverted, then rebuilt by Perf 1.**
- **What:**
  - All 137 R1 "regressions" carry the same error: `Failed to generate binaries for … Cannot create file …/chlkc_descriptors.h`. It hits non-op kernels too: `reader_unary_pad_dims_split_rows_multicore` (27) and `writer_unary_interleaved_start_id_wh` (18), which run in `from_torch` setup.
  - The failures fall inside one time window (result indices 961–1283), interleaved with 155 passes.
  - The implementer had already reported a host limit: "the host's 512-process user limit was hit".
  - Perf 1 then measured R1's exact lever ("option a, gate-only: 18.249 / 18.534") and graduated it.
  - Cost of the lost R1 run: $2.86 and ~1.9 h.
- **Evidence:**
  - `golden_refinement_1/test_results.json`: 137/137 failed with "Cannot create file"
  - queue file R1 Outcome: "reverted by the harness — Bullet 3 FAIL … 1379/1522"
  - `refinement_1_output.json` result text
  - `changelog.md:687`
- **Recommendation:** in `eval/run_refinements.py` Bullet 3, classify JIT-cache / host I/O errors as `infra` and re-run those cells once before declaring a regression. Signals include `Failed to generate binaries … Cannot create file`, `Resource temporarily unavailable`, and any failure inside a non-op kernel's build. Also put the failure-category histogram in the `**Outcome**:` line.
- **Confidence:** high.

**P2. R5 was reverted on one ambiguous first-cell hang. The implementer had already seen and dismissed the same symptom. The triage report was not archived.**
- **What:**
  - The harness hung on its *first* cell (640×384 fp32 RMS) ~6 s after a fresh `FABRIC_2D_TORUS_XY` init.
  - That cell has R·Wlt = 240 ≥ 64, which R5 says "keep[s] the old relay path".
  - Everything after it was cascade-skipped (1645 × "previous parametrization … hung"), or read zeros from the dead device (30 × pcc=1/rel_rms=1). Yet the Outcome line reads "1518 SUPPORTED cell(s) hang".
  - The R5 implementer reported "one run … timed out on its first call … the same startup glitch Refinements 2–4 saw, and the rerun passed".
  - The perf subagents later logged 3 first-test hangs on this board, all of which they attributed to board transients ("TilizeWithValPadding first op", "erisc .text integrity mismatch").
  - Whether R5's hang was real is therefore undetermined. Perf 1 graduated the same idea (`bulk_far_direct`) with an added far fence.
- **Evidence:**
  - `golden_refinement_5/golden_results.txt`: `HANGS=1648`, of which 1 is a real hang
  - `golden_refinement_5/pytest_stdout.log:51-54`
  - triage was written to `/tmp/tt-eval-triage-*.log` and is not in the phase dir
  - `perf-part-optimizer_breadcrumbs.jsonl` "hang"/"infra" events
- **Recommendation:**
  - Harness: copy the triage report into `golden_<phase>/`. When a hang is the suite's first cell and the callstack shows no op kernel (or it is in the fabric/erisc init), reset and re-run once. Report hung cells and cascade-skipped cells separately.
  - `ttnn-implementer.md` (hang section, ~l.359): "Never dismiss a hang as a board transient without a triage report showing no `all_gather_rms_norm_*`-style op kernel in a non-DONE state. Quote that line in the Outcome."
- **Confidence:** med on the attribution; high on the archiving and reporting gap.

**P3. Reverted refinements stay ticked `[x]`.**
- **What:** after the harness reverts a refinement, the queue still reads `### [x] Refinement N` above `**Outcome**: reverted by the harness`. Commit `829d6d25391` even flipped R5 from `[ ]` to `[x]`. The checkbox protocol defines `[x]` as "complete and all tests pass", so the dashboard shows 5/5 done when 2 were rolled back.
- **Evidence:** `queues/reiterate_73e2c368790d_2026_11_27_1147.md` R1 and R5 headers; `git show 829d6d25391`.
- **Recommendation:** have the harness write a distinct reverted marker (e.g. `[-]`, or keep `[ ]`) and have the queue parser treat it as not done.
- **Confidence:** high.

**P4. Minor: the perf part-optimizer re-tested a fabric behaviour the reference already rules out (H3).**
- **Recommendation:** consider adding to `perf-part-optimizer.md`: "Before probing a fabric primitive, check the 'Not available to workers' list in `blackhole-ccl-kernels.md` §3.2."
- **Confidence:** low.
