# Self-Reflection: matmul_reduce_scatter

## Summary

- **Final blind pass: 1260/1260 passed.** That is 1158 test_golden, 72 test_ring_mock, 24 test_fabric_configs and 6 test_regression cells. verify_supported reports 1254 supported_pass, 0 supported_fail, 0 xpass_drift, and 6 no_axes_found (regression tests, untagged by design). No translated tests ran. All 4 refinements are `[x]`. Two perf rounds ran: the focus stand-in went from 156.9 to 135.0 µs, which is 2.18× SOL.
- There are no blind failures to cluster. The findings come from the trajectory:
  - **Phase 0 shipped 334 supported_fail.** The verifier fixed them in `e8a4bf2f479`: 330 L1-capture underflows and 4 cases of fp32 spill shrink.
  - **Ring is tested only on a mock.** Ring is SUPPORTED, but test_golden ran 0 Ring cells on this box, and 15 of the 21 LOOSE_CASES (every Ring one, including `perf_focus`) were dropped silently.
- **Most important finding:** the `matmul_block` helper reloads its fp32 K-block spill through SrcA (TF32). Neither the helper nor its precision section says the spill CB must be `UnpackToDestFp32`.
- **Level:** the problems are mostly framework-level (helper docs, references, the acceptance gate, the test universe), not op-level.

## 1. Golden coverage

**G1. The Ring topology is SUPPORTED but almost untested here: no golden cells, and the mock is narrow.** · confidence: high
- **What:**
  - This box is a LoudBox 2×4 with no wrap links, so `topology_feasible` prunes every Ring cell in test_golden. 0 of 1158 cells are Ring.
  - Ring evidence comes only from test_ring_mock: 36 Ring cells, all `bf16 × bf8b`, on 2 shapes (640×2048×7168 and 2048×2048×4096), with G=8 rings.
  - Never exercised on Ring:
    - bf8b activations and bf16/bf4b weights;
    - a multi-K-block / STREAM shape. That is the regime where Phase 0's spill bug lived, and where Perf 2 left a Ring-only fallback ("A STREAM on Ring with per-piece rotation", `changelog.md:472`).
- **Evidence:**
  - blind `test_results.json`: test_golden `topology` = `{'Linear': 1158}`.
  - `test_ring_mock.py:31-34`: `SHAPES` lists 2 shapes; the dtypes are hard-coded at `:48-49`.
- **Recommendation:**
  - Propose adding `(((1,1,2560,8448),(8448,7168)), (-1,))` to `test_ring_mock.SHAPES`. It is the STREAM/multi-K regime and splits 8 ways.
  - Propose parametrizing one ring-mock shape over `dtype ∈ {bf16, bf8b}` × `weight_dtype ∈ {bf8b, bf4b}`.
  - A `LOOSE_CASES` entry cannot do this, because loose cases pin `mesh_shape=(1,4)` + TORUS_XY (see G2).

**G2. LOOSE_CASES whose pinned mesh can't resolve are filtered out silently, not skipped.** · confidence: high
- **What:** `_loose_cases()` drops the cases `_loose_feasible` rejects without leaving a trace. 15 of 21 cases disappeared: every `topology=_RING` production case, the MiMo HiFi4 cases and the `perf_focus` case. Only the 6 Linear Kimi-K3 cases ran.
- **Effect:** the perf harness then fell back to "the first runnable loose case", and that case was an xfail.
- **Evidence:**
  - `eval/golden_tests/matmul_reduce_scatter/test_golden.py:67-81`: `return [c for c in cases if _loose_feasible(*c.values)]`.
  - blind `test_extras.json` has 6 entries, all labels `kimi_k3_*`.
  - `verification_report.md:149`: "falls back to the first runnable loose case, `kimi_k3_o_proj`, which xfails".
- **Recommendation:** propose emitting infeasible loose cases as `pytest.mark.skip(reason=…)`, the same way INVALID is handled, so pruned production cases show up in results and in the dashboard.

**G3. Axis-blind facet: the K-blocking regime (single vs multi K-block, resident vs STREAM).** · confidence: med
- **What:** `INPUT_TAGGERS` holds only `alignment`.
  - The Phase 0 spill-scale bug (4 cells, rel-RMS 0.054) depended only on `nkb > 1` with a large K. No axis captures that.
  - The cells were caught only because INPUTS happened to contain a K=8448, M=2560 shape.
  - G1's Ring regime gap is also invisible for the same reason: no axis captures it.
- **Evidence:** `verification_report.md:10-14`: "On 2560×8448×7168 (33–264 K-blocks) … rel-RMS 0.054".
- **Recommendation:** consider a derived tagger such as `k_regime: single_kblock | multi_kblock` from `Kt` against a nominal L1 budget, so verify_supported reports coverage per regime. Taggers are derived from the inputs, so this adds no cartesian blow-up.

## 2. SUPPORTED honesty

**No over-claim or under-claim in the final blind pass:** `supported_fail = 0`, `xpass_drift = 0`, and `EXCLUSIONS = []` is consistent with the results.

**S1. Ring is claimed on mock evidence only.** · confidence: med
- **What:** this is honest by the verifier's categories. But no Ring cell matching the production geometry ran: G=4 on a 1×4 TORUS_XY, with bf8b activations (`deepseek_v3_o_proj`, `glm53_o_proj`, …).
- **Evidence:** G1 and G2.
- **Recommendation:** no demotion is proposed. Recommend recording "Ring: mock-verified only (G=8, bf16×bf8b, 2 shapes)" in the op's README or verification_report, and running the Ring LOOSE_CASES on a Galaxy or another box with wrap links before relying on the claim.

## 3. Helper / reference docs

**D1. `matmul_block`: the fp32 spill reload goes through SrcA, and the need for `UnpackToDestFp32` is undocumented.** · confidence: high
- **What:**
  - With `num_k_blocks > 1`, the helper reloads `interm_buf` with `copy_init` / `copy_tile`.
  - Unless the CB is tagged `UnpackToDestFp32`, that reload truncates to TF32 on every K-block. The result is a multiplicative shrink that grows with K, at PCC 0.9996.
  - The helper's Precision section says only "HiFi2 + fp32_dest_acc_en".
- **Evidence:**
  - `matmul_block_helpers.inl:316-318` (`copy_init(interm_cb_id)`).
  - `matmul_block_helpers.hpp:258-262` (Precision section) and `:247-252` (`interm_buf`): neither mentions the tag.
  - Verifier breadcrumb 2: "the helper/skill does not say the spill CB needs the UnpackToDestFp32 tag whenever nkb>1".
- **Recommendation:** add one line under Precision in `matmul_block_helpers.hpp`: "fp32_dest_acc_en with num_k_blocks > 1 → tag interm_buf `UnpackToDestFp32`, else each reload truncates to TF32 (K-dependent shrink)". Mirror it in `numeric-formats-metal/SKILL.md §1.5`.

**D2. `matmul_block`: the sizing contract for the spill CB is absent.** · confidence: high
- **What:**
  - The helper pushes one subblock per push into `interm_buf`.
  - If a caller uses different subblock sizes on the same CB (for example, a core whose extent is below nominal), a push can straddle the FIFO end. That is silent L1 corruption; only an LLK_ASSERT under `--dev` catches it.
- **Evidence:**
  - `verification_report.md:17-23`: "the second push straddled the FIFO end and wrote 8 KB past the CB".
  - Verifier breadcrumb 1, cost `high`.
- **Recommendation:** add to the `interm_buf` doc (`matmul_block_helpers.hpp:247`): "pages must be a multiple of every out_subblock_num_tiles used on this CB; realign the FIFO if the subblock size changes between calls". Alternatively, consider a helper-side `ASSERT`.

**D3. `ttnn-cb-memory-fundamentals.md` is silent on how CB calls split across the TRISCs.** · confidence: high
- **What:** in a compute kernel, `cb_wait_front` runs on UNPACK and `cb_push_back` runs on PACK. A pad push with no DEST traffic between it and a wait is therefore not ordered after that wait. Here it caused a hang: the writer counted pushes that ran ahead of the actual arrivals.
- **Evidence:**
  - Implementer breadcrumb 10 (cost `high`).
  - The workaround comment at `matmul_reduce_scatter_writer.cpp:158-160` ("an empty item's slot can appear … before that item's arrival landed").
- **Recommendation:** add one paragraph: "CB ops in a compute kernel run on different TRISCs; a PACK-side push is not ordered after an UNPACK-side wait unless data flows through DEST between them."

**D4. No reference covers the lifetime of persistent L1 scratch in fused-CCL ops.** · confidence: high
- **What:** the implementer cached one slot scratch per mesh and re-allocated it inside a call. That caused 330 `L1ProfilingError` cells (peak underflow) and is also a trace hazard.
- **Evidence:**
  - `verification_report.md:25-29`.
  - Implementer breadcrumb 11.
  - `l1-footprint-discipline.md` and `fused-ccl.md` contain no rule on scratch allocation or its lifetime.
- **Recommendation:** add to `fused-ccl.md`: "Never free or re-allocate a buffer inside a call. Per-call slots are intermediates; persistent mailboxes are allocated once per (mesh, grid, links) and never resized; take the budget from `lowest_occupied_compute_l1_address()`."

**D5. `matmul_block`: the restore contract covers only `PreKBlockFn`, not a `PostComputeFn` that re-inits.** · confidence: low
- **What:** the op's in-DEST add hook (`add_init` / `add_tiles`) has to restore matmul state itself. op_design cites the PreKBlockFn contract (`hpp:183-193`) to justify this, which is an extrapolation.
- **Evidence:**
  - `op_design.md:338`.
  - `matmul_reduce_scatter_compute.cpp:141-143`.
- **Recommendation:** state at `NoPostCompute` (`hpp:174`) whether the helper re-inits after `post_compute()`. Per this op's code it does not, so the functor must restore.

#### Helper gaps (perf)

| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `eltwise_chain` / `add<>` (Perf 1 `finish_from_hold`; the same gap at the Phase 0 `FinishInDest` hook) | capability: cannot run on a caller-owned DEST window, owns CB waits/pops, cannot pack at offsets | **missing** for the DEST window. The rest of the claim is wrong: CB sync is policy-selectable and the pack takes a base | `chain.hpp:15-16` "The chain owns, per call: the dst-sync window". However `WaitPolicy::None` / `PopPolicy::None` (`chain.hpp:236-239`) and `PackTile{out, base}` with `TileAddressing::Offset` (`:286`, `:585-590`) exist. Sites: `matmul_reduce_scatter_compute.cpp:49-95`, `:100-145`. 2 sites, 1 gap. | Add a caller-owned DEST mode to the chain (skip acquire/commit/release). Correct the bypass row: only the DEST window is missing. |
| `McastArgs` / `SenderPipe` (Perf 2 W-multicast cursor) | capability: no non-blocking ready / try_send, no source-released query, no split sender | **missing** (non-blocking ready / try_send, split sender). **undocumented** (a blocking source-released wait exists) | `mcast_pipe.inl:77`: `consumer_ready_.wait(args_.ack_count)` inside `send()`. `mcast_args.inl:46`: `static_assert(sender_noc == noc_index)`. `pipe_common.hpp:17-25`: `wait_write_sources_read(noc)` exists, blocking. The kernel reaches into an internal: `writer.cpp:141` `detail::positional_mcast_semaphore<…CONSUMER_READY>`. ns 139,610 → 135,020 measures the architecture change, not helper vs raw. | Add `bool ready() const` / `bool try_send(...)` and `bool sources_released()` to `SenderPipe`. Document `wait_write_sources_read` in `mcast_args.hpp` next to the CallerManaged text. |
| `kernel_lib/ccl` `FabricStreamSender` (port sender) | **no row**: unrecorded bypass | unrecorded (fit unknown) | `op_design.md:323` says "Prefer `kernel_lib/ccl` `FabricStreamSender` where it fits". `port_sender.cpp:24-26` uses raw `WorkerToFabricEdmSender` with only "as fabric_ring_exchange's port" and no reason. The helper offers fused write+inc arms and `flush()` (`ccl_helpers_dataflow.hpp:457-466`, `:481-506`). | Recommend recording why it did not fit (cross-core batching? grouped flush?) as a bypass row, so the gap can be triaged. confidence: low |

```cpp
// eltwise_chain on a caller-owned DEST window (derived from finish_from_hold / FinishInDest). confidence: low
eltwise_chain<DestWindow::CallerOwned>(IterationShape::tiles(n),
    BinaryFpu<BinaryFpuOp::Add, input(cb_land, PopPolicy::None, TileAddressing::Offset), input(cb_zero),
              Dst::D0, /*acc_to_dest*/ true>{land, zero, tile_off, 0});
// caller: still inside the matmul helper's PostComputeFn; no acquire/commit/pack done by the chain.

// SenderPipe, non-blocking face (derived from the writer's W cursor)
if (w_tx.ready()) { w_tx.template send<SourceL1Guard::CallerManaged>(addr, addr, bytes); }
if (w_tx.sources_released()) { *wmc_freed = w_win_issued; }
```

## 4. Agent prompts

**P1. The implementer's PASS gate does not include the golden harness's L1-capture check or a production-scale K.** · confidence: high
- **What:**
  - The implementer declared PASS on the acceptance suite (69/9).
  - The golden suite then showed 334 supported_fail: 330 were `L1ProfilingError` from graph capture, which the acceptance suite never runs, and 4 were the large-K spill shrink.
  - The verifier had to fix all of them.
- **Evidence:**
  - `121861bcd59` "PASS: acceptance suite 69 passed / 9 skipped".
  - `e8a4bf2f479` "golden: 334 supported_fail -> 0".
- **Recommendation:**
  - In `incremental-planner.md`: require the acceptance test to wrap at least one call in the same L1-capture fixture as golden, and to include one production-scale multi-K-block shape.
  - Alternatively, in `ttnn-implementer.md`: require one golden chunk (`--precompile -k` on a sample) before declaring PASS.

**P2. The `perf-part-optimizer` prompt has no trace-safety or L1-footprint rule.** · confidence: med
- **What:** two subagent graduation diffs carried hazards that the coordinator caught by hand:
  - a device probe program, with a synchronize and readback inside the op;
  - an L1 footprint that omitted the new `cb_hold`.
- **Evidence:**
  - `changelog.md:358`: "found the Ethernet cores with a one-time device probe program … a trace hazard".
  - `changelog.md:375`: "the subagent's footprint did not count the end chips' `cb_hold`".
  - `perf-part-optimizer.md` contains no rule on trace, readback or footprint.
- **Recommendation:** add to `perf-part-optimizer.md`: "A graduation diff must be trace-safe (no host sync or readback inside the op) and must update the L1 footprint/ledger for every CB it adds."

**P3. The perf-focus case is unreachable on the test box, and the fallback is silent.** · confidence: med
- **What:**
  - The pinned Ring focus case cannot resolve here.
  - The harness's default fallback picked a case that xfailed (G2).
  - The verifier and both perf rounds re-derived the same Linear stand-in by hand.
- **Evidence:**
  - `verification_report.md:147-150`.
  - `changelog.md:297-302` and `:407-410`.
- **Recommendation:** in `incremental-verifier.md` / `perf-coordinator.md`, require that when `perf_focus` is pruned, the stand-in nodeid is written once into `perf/focus_nodeids.json`. Separately, have the harness fail loudly instead of falling back.

**P4. Tooling friction (not prompts, recorded for completeness).** · confidence: med
- The PostToolUse hook prints "Tests passed" on compile failures and hangs (implementer breadcrumb 8).
- A `--dev` retry overwrites `generated/tt-triage/triage.txt`, which loses the first hang's LLK_ASSERT (verifier breadcrumb 3).
- **Recommendation:** gate the hook message on `SAFE_PYTEST_RESULT: PASS`, and give each triage attempt its own file name.
