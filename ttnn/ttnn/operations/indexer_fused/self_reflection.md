# Self-Reflection: indexer_fused

## Summary

- Blind pass: **259 / 260** (224 golden cartesian + 3 LOOSE_CASES + 16 ring-mock + 16 of 17 regression). The blind set has no translated cells. Verifier: 259 `supported_pass`, 0 `supported_fail`, 0 `xpass_drift`, 1 `no_axes_found`.
- The single failure (`test_regression.py::test_trace_replay`) comes from the harness, not the op. It failed the same way in all 8 graded runs (phase 0 through blind). The verifier diagnosed it on day 1, but no one owned the fix.
- SUPPORTED equals TARGET and is accurate. All 4 refinements are `[x]`. Two perf rounds ran: Kimi focus case 33.04 → 27.99 µs fastest chip, against a 27.5 µs target.
- Most important finding: `ckl::matmul_block` with `Interm` + `packer_l1_acc` returns with the packer still in L1-accumulate mode. The `.hpp` does not say so. It caused a Phase 0 debug cycle and now needs a manual reset at 2 call sites. The perf bypass rows for that helper also misstate its contract (§3).
- Every finding is framework-level (harness, helper library, references, prompts). None is an op bug.

## 1. Golden coverage (`eval/golden_tests/indexer_fused/`)

No blind failure clusters, so there is no failure-driven coverage gap. Two findings:

**1.1 The graded harness always fails `test_trace_replay` (fixture name).** · confidence: high
- **What**: L1 capture looks up only the `device` / `mesh_device` funcargs. This test uses the suite's `trace_mesh_device` fixture, so it raises before the op runs in every graded run. It passes under `run_safe_pytest.sh`.
- **Evidence**: `eval/l1_profiling.py:31` `funcargs.get("device") or funcargs.get("mesh_device")`; `eval/golden_tests/indexer_fused/conftest.py:139` `def trace_mesh_device`; blind `failure_message` "test has no device or mesh_device fixture"; failed identically in `golden_phase0` … `golden_perf_2`; verifier breadcrumb `incremental-verifier_breadcrumbs.jsonl:2`.
- **Recommendation**: Propose that `_device_from_item` accept any funcarg that is a `MeshDevice`, or `trace_mesh_device` explicitly. The alternative is a `mesh_device` fixture with a trace-region parameter. Until then, the trace-replay contract goes unmeasured in graded runs.

**1.2 Axis-blind regime: rows per A cell R ≥ 4 is never exercised.** · confidence: medium
- **What**: `R = ceil(S_t / a_cells)` (`indexer_fused_program_descriptor.py:311`). On the 27-cell A region the INPUTS ladder stops at R = 3 (S = 2560). The verifier found and fixed a latent R ≥ 4 FIFO-wrap bug by inspection, and noted a second R-bounded assumption. Perf 2 then rewrote the FIN/LN path (one-page `CB_LN_STAT`, per-row DEST window). No golden cell runs that rewritten path at R ≥ 4. S is in TARGET (no shape axis restricts it) and `INPUT_TAGGERS = {}`, so the taggers cannot see this regime.
- **Evidence**: `verification_report.md:27-28` "no INPUTS shape reaches R ≥ 4 today; S > 2592 does"; `:40-41` "R_fin_k ≤ 3 on every INPUTS shape"; `changelog.md` Perf 2 Graduated, P2.
- **Recommendation**: Propose a correctness-only `LOOSE_CASES` entry (system mesh, no perf extras): `{"inputs": ((1,1,3072,1792),(1536,4096)), "dtype": bf16, "weight_dtype": bf8_b, "layout": TILE, "variant": "nope", "fp32_dest_acc_en": False, "sp_axis": 0, "topology": Linear, "num_links": 1, "extras": {}}`. Add a `rope_hadamard` twin with the GLM dims. S = 3072 (96 tile rows) gives R = 4 on grids with ≤ 31 A cells. Promoting R to an axis is not useful, because R depends on the grid, not only on the input.

## 2. SUPPORTED honesty (`indexer_fused.py`)

- `supported_fail` 0 and `xpass_drift` 0 in the blind run and in every phase. No promote or demote needed. The verifier also corrected an under-claim during the run (`weight_dtype += bfloat16`, `verification_report.md:33-34`).
- **2.1 (low)**: Two shape-derived capacity limits raise `ValueError` rather than `UnsupportedAxisValue`: the Q block and the A band L1 fit (`indexer_fused_program_descriptor.py:354`, `:365`; the A band fails beyond S ≈ 7700 per `verification_report.md:166`). These are valid inputs the op does not support yet, not caller errors. Consider raising `UnsupportedAxisValue` so the harness classifies them as xfail instead of a loud failure. No golden cell reaches them today.

## 3. Helper / reference docs

**3.1 `matmul_block` Interm + `packer_l1_acc` leaves the packer in L1-accumulate mode (contract silent).** · confidence: high
- **What**: For `pack_last_to_interm`, the last block packs with `llk_pack_reconfig_l1_acc(1)`, and the helper never resets it at exit. Every later pack in the kernel then adds onto stale L1. It looks correct on the first call because L1 is zero.
- **Evidence**: `matmul_block_helpers.inl:414` (no reset before the function ends at `:560`); `matmul_block_helpers.hpp` says nothing about it, and `:272` even says L1_ACC toggles are "handled here, caller does nothing". Fix commit `113df535982` ("LN stats were accumulating onto stale slots"); implementer breadcrumb, cost "high"; manual resets at `kernels/indexer_fused_compute.cpp:274` and `kernels/q_compute.cpp:153-154`.
- **Recommendation**: Propose resetting `llk_pack_reconfig_l1_acc(0)` at helper exit when `packer_l1_acc && pack_last_to_interm`. Failing that, add one `.hpp` line: "Interm + packer_l1_acc returns with packer L1-acc ON; call `pack_reconfig_l1_acc(0)` before any other pack."

#### Helper gaps (perf)

| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `ckl::matmul_block` (3 pieces of evidence: Perf 1 row `changelog.md:334`, Perf 2 row `:432`, `q_compute.cpp:62-131`) | capability: (a) Out drains interm every K-block; (b) "no option to L1-accumulate to the end + copy pass"; (c) last block "cannot reload partials and pack bf8 per row group"; (d) no `matmul_block_k` / row MOP | **missing**, but narrower than claimed. (b) is wrong: `caller_owns_pack_target` + Interm does it (`hpp:26-29`), and the op's own rope path uses it (`q_compute.cpp:137-152`). (c) is wrong: Out + `packer_l1_acc` + TileRowMajor reloads row-strided partials (`inl:316-345`), packs in the out format (`inl:407-418`) and pushes per row group (`inl:492`). What is actually missing: (a) `caller_owns_pack_target` is static_asserted to Interm only (`inl:131-139`), so Out always pays the per-K-block wait/pop drain (`inl:519-526`); (d) the inner loop issues one `ckernel::matmul_block` per K step (`inl:361`), never `matmul_block_k<row_mop>` (`matmul.h:300-339`). Bench split: helper Out 16462 → helper Interm 14041 ns, cost of (a); → raw 13207 ns, cost of (d) (`perf-part-optimizer_breadcrumbs.jsonl:10`). The record's "helper ns 16462" overstates the gap: the best helper configuration measured 14041 ns. | Allow `caller_owns_pack_target` with `LastBlockTarget::Out` (caller reserves interm once, helper skips the drain); add an inner-K knob that uses `matmul_block_k<row_mop>`. Correct the Perf 2 row: reload + bf8 per row group already exists. |
| key-LN family: `ckl::reduce`, `DestReuseBinary` (eltwise chain) | capability: no DEST-resident row reduce; `DestReuseBinary` has no broadcast operand; no bf16-CB → fp32-DEST add without SrcA | **missing** (first two verified). `ReduceInputPolicy` is CB-only (`reduce_helpers_compute.hpp:121`); `DestReuseBinary` takes a plain `InputSpec` and calls `*_reuse_dest_init/tiles` with no broadcast (`eltwise/core/chain.inl:1566-1592`), unlike `BinaryFpu`'s `BroadcastInputSpec` (`chain.hpp:567`). Third claim: no helper path found, confidence low. 3664 → 2549 ns. | Let `DestReuseBinary` take a `BroadcastInputSpec` (Row/Col); consider a reduce input mode that reads a DEST-resident row. |

No `ergonomics` rows, so no equal-ns signal to flag. Unrecorded bypasses: none found. The raw LLK at `indexer_fused_compute.cpp:198-252, 394-424` (identity matmul add, dest-reuse row broadcast, SFPU LN, FIN seed copy) all belong to the recorded key-LN row. The injectors' raw DRAM reads have no helper equivalent, and their sends use `McastArgs`.

```cpp
// matmul_block — Out target with caller-owned L1-acc interm and K-step inner loop (from q_compute.cpp:73-131)
cb_reserve_back(cb_q_interm, Rb * C);
ckl::matmul_block<false, /*packer_l1_acc=*/true, ckl::LastBlockTarget::Out, ckl::OutputCBLayout::TileRowMajor,
                  /*...defaults...*/, /*caller_owns_pack_target=*/true, ckl::InnerK::BlockKRowMop>(
    qr, wqb, q_out, q_interm, ckl::MatmulBlockShape::of(Rb / sb_h, 1, sb_h, C, kb_q, num_k_blocks));
cb_pop_front(cb_q_interm, Rb * C);  // helper pushes q_out per row group and leaves L1-acc off

// DestReuseBinary with a broadcast operand (from reuse_bcast_row_* at indexer_fused_compute.cpp:211-228) — confidence: low
ckl::eltwise_chain(ckl::IterationShape::tiles(4),
    ckl::DestReuseBinary<ckl::BinaryFpuOp::Mul, ckl::input(cb_gamma, ckl::BroadcastDim::Row), ckl::DestReuseType::DEST_TO_SRCA>{gamma},
    ckl::DestReuseBinary<ckl::BinaryFpuOp::Add, ckl::input(cb_beta,  ckl::BroadcastDim::Row), ckl::DestReuseType::DEST_TO_SRCA>{beta});
```

**3.2 The CCL reference does not state the graded L1-capture rule for persistent resources.** · confidence: high
- **What**: The op keyed its persistent semaphores and scratch by call shape and freed them when the shape changed. Under the graded run's per-test L1 capture this gave a negative peak, and 61 cells failed. `blackhole-ccl-kernels.md` §5.1 covers handle lifetime only.
- **Evidence**: `verification_report.md:7-10`; `.claude/references/blackhole-ccl-kernels.md:227` (the lifetime row covers keeping the handle alive, not freeing); verifier breadcrumb, cost "high".
- **Recommendation**: Add to §5.1: "Persistent per-op resources must be shape-independent: allocate once per mesh, never free in a later call. Per-shape scratch is allocated per call. Freeing an earlier call's buffer fails the graded L1 capture."

**3.3 The `fabric_ring_exchange` example is stale against current bindings.** · confidence: high
- **Evidence**: `examples/fabric_ring_exchange/program_descriptor.py:263-264` calls `get_forwarding_link_indices(src, dst)` / `setup_fabric_connection(src, …)`. The op had to pass `mesh` first (`indexer_fused_program_descriptor.py:883-885`). `kernels/port.cpp:29` includes `fabric/fabric_edm_packet_header.hpp`, but the resolvable path is `hostdev/…` (`port_sender.cpp:12`). Both are in implementer breadcrumbs 3-4.
- **Recommendation**: Update the example to `mesh_device`-first signatures and the `hostdev/` include. The planner and fused-CCL guidance point agents at this example to copy from.

**3.4 Missing hardware fact: Blackhole DRAM banks 0 and 4 share one NoC0 link.** · confidence: medium
- **Evidence**: Perf 2 P5 (`changelog.md` Portfolio): under `bank_stride`, banks 0 and 4 (endpoints (0,11), (9,11)) share the link out of (0,11). Bench wq_b 18.56 / 21.66 → 14.08 / 14.33 µs after moving bank 4 to NoC1. `estimate.py` tied all candidates (`b65907d6`). No reference mentions it.
- **Recommendation**: Consider adding this to `speed-of-light.md` / the NoC references, and to the perf calculator's "not modelled" list.

**3.5 (low) No reference states the data-movement RISC stack budget.** The first implementation hung from per-call tables on the NCRISC stack (`e9614c67d05` FAIL hang → `113df535982` "per-call cell/entry tables in L1 … instead of the NCRISC stack"). `ttnn-op-constraints.md:46` mentions the stack but gives no size or rule. Propose one line: tables sized by core count go in a CB or L1, not on the stack.

## 4. Agent prompts

**4.1 Implementer (and perf coordinator) never reproduce the graded L1 capture.** · confidence: high
- **What**: `eval_test_runner.sh:324-325` sets `EVAL_CAPTURE_L1=1` for graded runs, but `run_safe_pytest.sh` does not. The implementer reported golden green while the graded run had 61 failures (`verification_report.md:10`). Both perf rounds reported "Golden: 260 / 260" (`changelog.md:322`, `:418`), but graded `golden_perf_1` / `golden_perf_2` show 259 / 1.
- **Recommendation**: In `ttnn-implementer.md` (Running tests) and `perf-coordinator.md`, propose running the golden suite once with the graded L1 capture enabled before declaring PASS. Alternatively, have `run_safe_pytest.sh` enable it for `eval/golden_tests/` paths.

**4.2 `perf-coordinator.md` depends on a header the base branch does not have.** · confidence: high
- **Evidence**: `perf-coordinator.md:49-50` instructs `MaybeDeviceZoneScope` from `kernel_lib/perf_instrumentation.hpp`. The file is absent at the run's base (`git show d36065e1834:…` → "not in"). Perf 1 had to add it (`changelog.md:249` "added to this branch"). `git log --all` shows the same header re-added or restored by many other runs.
- **Recommendation**: Land `perf_instrumentation.hpp` in the base branch, or have the prompt give its canonical source to copy when it is missing.

**4.3 Bypass-table rules let a row overstate the helper gap.** · confidence: medium
- **Evidence**: The Perf 1 row records helper ns = 16462 (default Out config), although the part-optimizer had measured the helper's Interm config at 14041 ns. The Perf 2 row claims a capability the helper's `.inl` already provides (§3, Helper gaps).
- **Recommendation**: In `perf-coordinator.md:308`, propose: "helper ns = the fastest helper configuration measured (name it)". In `perf-part-optimizer.md:176` (`raw_llk`), require citing the helper `.inl` line that lacks the capability.
