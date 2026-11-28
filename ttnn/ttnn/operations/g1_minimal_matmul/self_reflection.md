# Self-Reflection: g1_minimal_matmul

## Summary
- **Blind pass is clean.** Golden `test_op`: 2000 passed, 280 xfail, 64 INVALID skips. LOOSE: 36/36 and FEATURE: 4/4 passed. Translated: 172 passed, 6 xfail, 32 skipped ("Wormhole only"). Regression: 11/11. `verify_supported` shows 0 `supported_fail`, 0 `xpass_drift`, 0 `xfail_wrong_mode`. Every xfail is the one spec-mandated EXCLUSION (fp32 A with 16-bit DEST). All 4 refinements are `[x]`. Two perf rounds ran: focus 158.3 → 125.9 µs.
- **Most important finding: a coverage gap.** The perf phase graduated mixed-width N subblocks (E3). That path is selected by the split cost model only at LoFi, but the golden cartesian always runs at HiFi4. A host-only `plan()` run reaches it on **0 of 1960** golden cells and on 5 LOOSE cells. All 5 are bf16 × bfp4 × fp32 DEST × no activation. Untested combinations that do reach it: 16-bit DEST (widths [7, 6]), silu / gelu, fp32 A × swiglu, m_non_aligned, folded, concat_k.
- **Second finding: an unescalated hang.** At Perf 2's HEAD, the unmodified focus baseline timed out under `--dev`. Nobody escalated it, and no phase after Phase 0 ran `--dev` again.
- **Where the problems sit.** The op itself looks healthy. The gaps are framework-level: the verifier's XPASS signal cannot fire, perf graduation is not cross-checked against plan reachability, and the helper docs have holes.

Method note: plan reachability comes from the op's own host `plan()` with a mocked 11×10 device (L1 budget assumed to be 1464 KB per core). It reproduces exactly the perf phase's recorded mixed-width plan diff ("LOOSE plan diffs: 00,05,06,11,19", perf-part-optimizer breadcrumb). Nothing ran on device.

## 1. Golden coverage → `eval/golden_tests/g1_minimal_matmul/feature_spec.py`

No blind failures, so there are no failure clusters. The findings below are reachability gaps in graduated code paths.

**1a. The mixed-width subblock path is unreachable from the cartesian (axis-blind: math fidelity / cost-model regime).**
- **What:** `choose_subblock` (`g1_minimal_matmul_program_descriptor.py:1356-1390`) picks ragged 1-row widths only when they are strictly cheaper than every dividing subblock. In practice that happens only at LoFi. The cartesian is pinned to HiFi4 (`helpers.py:245`, `extras.get("math_fidelity", ttnn.MathFidelity.HiFi4)`). The LoFi LOOSE cases that do reach the path all have the same dtype, DEST and epilogue configuration (`feature_spec.py:154`, `_qwen_prefill`).
- **Evidence:** host `plan()` over every TARGET × INPUTS cell gives 0 / 1960 ragged; LOOSE gives 5 / 36 (L0, L5, L6, L11, L19). No unit test pins the ragged path (`grep -i ragged tests/.../g1_minimal_matmul/` finds only R1g's ragged-*M*). The Perf 1 claim "The kernel paths are covered by the LOOSE sweep" (`changelog.md:2045`) is true for the path, but not for the path combined with the other SUPPORTED axes.
- **Reachable but never executed** (on the shape `(1,512,2048)@(2048,3328)` at LoFi, 64 cores, block_n 13):

  | combination | widths | chunked finish |
  |---|---|---|
  | 16-bit DEST | [7, 6] | yes |
  | 16-bit DEST × silu / gelu | [7, 6] | no (raw drain) |
  | fp32 A × bfp8 B × swiglu | [4, 3, 3] on 88 cores | no |
  | m_non_aligned (M=500) | [4, 3, 3, 3] | yes |
  | folded (2,256,·) | [4, 3, 3, 3] | yes |
  | concat_k (512+1536) | [4, 3, 3, 3] | yes |

  Widths above 4 were never measured or tested anywhere in the run.
- **Recommendation:** add `LOOSE_CASES` entries rather than widening INPUTS. Proposed minimal set (`achievable_ns=None`):
  ```python
  _case((1, 512, 2048), (2048, 3328), None, dtype=_BF16, weight_dtype=_BFP4, fidelity=_LOFI, acc=False),                     # dest16, widths [7,6] + chunked finish
  _case((1, 512, 2048), (2048, 3328), None, dtype=_BF16, weight_dtype=_BFP4, fidelity=_LOFI, acc=False, activation="gelu"),  # dest16 raw drain
  _case((1, 512, 2048), (2048, 3328), None, dtype=_FP32, weight_dtype=_BFP8, fidelity=_LOFI, activation="swiglu"),           # swiglu on [4,3,3]
  _case((2, 250, 2048), (2048, 3328), None, dtype=_BF16, weight_dtype=_BFP4, fidelity=_LOFI),                                # folded + m_non_aligned
  ```
  Also consider making `math_fidelity` a real facet: either a `LOW_FIDELITY` slice of a few INPUTS rows in LOOSE, or a note in `feature_spec.py` that the cartesian never exercises LoFi-gated plans.
- **Confidence:** med. The reachability numbers come from the mocked-device planner. A real device with a different L1 budget could shift individual plans.

**1b. The 32 translated `test_minimal_matmul_block_bitexact` cells can never run on the measurement device.**
- **What:** they are `skipif(not is_wormhole_b0())` (`test_translated.py:855`), and the run measures on Blackhole. They also vary `MinimalMatmulConfig`, which this op never reads, so the bit-exactness they check would hold trivially.
- **Recommendation:** consider dropping them from the translated set. Alternatively, replace them with a plan-independence check: the same inputs under two forced op plans (for example ragged vs. dividing subblocks) must give bit-identical output.
- **Confidence:** low (hygiene).

## 2. SUPPORTED honesty → `g1_minimal_matmul.py` SUPPORTED / EXCLUSIONS

- **Blind result is clean.** SUPPORTED equals TARGET on every axis. The single EXCLUSION `{float32, fp32_dest_acc_en=False}` (`g1_minimal_matmul.py:123`) is the precision convention `feature_spec.py` names as op-side. It accounts for all 280 golden xfails and all 6 translated xfails. There is no `supported_fail` to fix or demote, and no `xpass_drift` to promote.

**2a. High-severity singleton outside the blind measurement: the focus case times out under `--dev`.**
- **What:** the unmodified baseline copy of the op at HEAD 78607064a6a hit a dispatch timeout under `--dev` (watcher polling, 5 s timeout). That HEAD already includes Perf 1's chunked finish and mixed widths. At Phase 0 the whole acceptance directory, including all 36 LOOSE cases, passed under `--dev` (`verification_report.md:133`). The blind pass runs only in default mode, so it cannot see this.
- **Evidence:**
  - `perf_experiments/b_coop_rounds/logs/base_dev.log`: `test_coop[coc00-baseline]` → `TT_THROW: TIMEOUT: device timeout, potential hang detected`.
  - perf-part-optimizer breadcrumb: "--dev mode hangs even for the unmodified baseline copy (all kernels reach their end per DEVICE_PRINT); use non-dev runs".
  - In `triage_dev_row12.txt.gz` (a modified variant) the compute threads are in `kw::matmul_accumulate_chunked` → `cb_wait_front`.
- **Recommendation:** re-run LOOSE[0] on HEAD with `scripts/run_safe_pytest.sh --dev`. If it still times out, bisect from 382dbd8 (Phase 0 verification, `--dev` clean) to 78607064a6a, the first known failing HEAD. That range covers Refinements 3–4 (e2f7818, 15a5388) and Perf 1 (9d311c7, 156dc17). Treat it as a fix, not a demotion: the cell is in TARGET. Note that "all kernels reach their end" while dispatch never completes points at unflushed NoC traffic or semaphore traffic at kernel exit, not at a CB deadlock.
- **Confidence:** med that the timeout is real; low on its cause.

## 3. Helper / reference docs

**3a. The `matmul_block` precision docs never say that `Out` reloads the partials into DEST.**
- **What:** with `packer_l1_acc` and `LastBlockTarget::Out`, the helper reloads the L1-accumulated partials into DEST on the last K-block and keeps accumulating there (`matmul_block_helpers.inl:527-534`, `enable_reload = true`). Under 16-bit DEST this makes K-blocking useless as a precision bound. The Precision block (`matmul_block_helpers.hpp:258-265`) says nothing about it. Diagnosing it took an expert-debugger detour (commits 5cc0e0d, 6af8a78) and produced a 2 / 1632 golden near-miss.
- **Evidence:** 6af8a78: "reloads cb_partials into DEST on the last K-block … bit-identical to ONE K-block over all of K, so DEST16_BLOCK_K_MAX does not bound the in-DEST chain."
- **Recommendation:** add to `hpp:258`: "`fp32_dest_acc_en=false` + K-blocking: `Out` / `OutWithRelu` reload the partials into DEST for the last K-block, so the last block's adds round in 16-bit DEST over the full running sum. To keep every K-block's sum in L1 use `Interm` + a copy (packer L1 acc throughout)."
- **Confidence:** high.

**3b. `last_in1_subblock_w_valid` cannot be discovered from the documented builder.**
- **What:** the field exists (`hpp:153-158`) but `MatmulBlockShape::of()` (`hpp:160-168`) takes no argument for it, and the `matmul_block` docblock never mentions it. The perf phase rebuilt the same capability in raw LLK (see 3d, row 1).
- **Recommendation:** add an `of(..., last_in1_subblock_w_valid)` overload, and add one docblock line under `shape`: "ragged N: pass `last_in1_subblock_w_valid` + `in1_per_core_w` + a padded `out_row_width`."
- **Confidence:** high.

**3c. `.claude/references/device-zone-scope-attribution.md` is silent on zone-ID hash collisions.**
- **What:** device zone IDs are a 16-bit hash of `name,file,line` (`tt_metal/impl/profiler/profiler.cpp:295` `hash16CT`). A perf subagent hit a collision, wrote its own checker (`perf_experiments/ragged_subblock_88core/zone_hash_check.py`), and "fixed [it] by shifting compute.cpp lines" (breadcrumb).
- **Recommendation:** add a "zone-ID collisions" note to the reference, and consider promoting the checker into `.claude/tools`.
- **Confidence:** med.

#### Helper gaps (perf)
| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (mixed-width N) | capability: "requires block_n == in1_num_subblocks·sb_w … cannot cover a 25-wide block" (`changelog.md:2061`) | **undocumented** (partial) | `MatmulBlockShape::last_in1_subblock_w_valid` (`hpp:153-158`, `inl:309-314`) narrows the last subblock's FMA ct_dim, which covers 25 as [4×6, 1]. The optimizer's own bench measured that form: full op `full_8x11_tail` 144.1 / 144.0 µs vs balanced 142.5–148.7 µs (`perf_experiments/ragged_subblock_88core/results.txt`). Only balanced widths are missing: compute-only 101.2 vs 103.0 µs, ~1.8 %. The row's "helper ns" 158300 is the 8×10 plan, not like for like. (The op would still keep its seed raw walk for the SETC16 reason, `op_design.md:391`.) | Doc + builder overload (3b). Optionally a balanced-split builder (sketch A). |
| `compute_kernel_lib::matmul_block` (chunked finish) | capability: no column-chunk finish; cannot address a delivery off the read pointer (`changelog.md:2062`) | **missing** (the second sub-claim is half wrong) | The helper walks every subblock each K-block, and `PostComputeFn` fires per subblock only at the last K-block (`hpp:285`). Nothing can emit a final unit mid-walk. However, `In1BaseOffsetFn` (`hpp:232-238, :292`) already shifts in1 within the fronted region. Only in0 lacks an offset (`In0SourceFn` selects a CB, not an offset). | Finish-order mode plus an in0 offset functor (sketch B). |
| `dataflow_kernel_lib::ReceiverPipe::receive(round)` | P2E3 note: "a multi-sender round needs an ack-only call" (`changelog.md` Perf 2, Helper bypasses) | **missing**, the strongest cluster: 3 bypasses in one op | `receive()` fuses `consumer_ready_.up()` with the data-ready wait (`mcast_pipe.inl:410-428`). Only `receive` and `receive_signal` are public (`mcast_pipe.hpp:163-173`). Bypassed by: the seed's `g1_minimal_matmul_rx_split.hpp:7-17` ("Helper follow-up: ReceiverPipe::receive_ack(round) / receive_wait(round)"); Refinement 3's `FixedSplitReceiver` / `ack_ahead` (no bypass row; it extracts `detail::ReceiverPipeImpl` template params); and the P2E3 `coop_stream.hpp`. | Split `ack(round)` / `wait(round)` (sketch C). |
| mcast `McastArgs` sender / forwarder | P2E2: "the mcast pipe's source fence `static_assert`s against `DM_DYNAMIC_NOC`" | **missing** | `mcast_args.inl:46, :92, :118` check `static_assert(sender_noc == noc_index, …)`, which has no meaning under dynamic NoC. The experiment also hung on NoC1 command buffers, so this is not the only blocker. | Document "DM_DYNAMIC_NOC unsupported" in `mcast/README.md`, or take the NoC from the pipe at runtime. Confidence: low. |
| `eltwise_chain` CopyTile → PackTile (identity drain) | — (no row) | **unrecorded bypass** | The chunked finish copies each final unit with raw `copy_tile` + `pack_tile<true>` (`g1_minimal_matmul_kwalk.hpp:435-440`), while the same op's 16-bit DEST Interm path uses an `eltwise_chain` identity copy (6af8a78). Row 2 records only the `matmul_block` side. | Record the row with its reason: probably that `PackTile` cannot target out-of-order absolute offsets. Confidence: low. |

No ergonomics row with ~equal ns was recorded. However, row 1 is effectively one: the helper-expressible tail form gave the same full-op time as the raw balanced form (144.0 vs 142.5–148.7 µs). The cost paid was not finding the knob.

Sketches (signatures and call sites only; confidence low, each derived from a single call site):
```cpp
// A — balanced mixed widths: what NSplit<block_n, nsb, sb_w, true> computes by hand
MatmulBlockShape::ragged_n(in0_num_subblocks, /*block_n=*/25, /*sb_h=*/1, /*max_sb_w=*/4, block_k, num_k_blocks); // widths 4,4,4,4,3,3,3
// B — column-chunk finish over the last L deliveries (matmul_accumulate_chunked)
matmul_block<false, true, LastBlockTarget::Out, OutputCBLayout::TileRowMajor, /*...*/ FinishOrder::ColumnChunks>(
    in0, in1, out, partials, shape, /*...*/, /*finish_deliveries=*/2, /*in0_offset_fn=*/RingSlot{});
// C — split receiver handshake (rx_split / FixedSplitReceiver / coop_stream)
receiver.ack(round + 1);   // consumer_ready_.up(sender_of(round + 1))
issue_next_turn_reads();
receiver.wait(round);      // data_ready_ wait + clear
```

## 4. Agent prompts → `.claude/agents/*.md`

**4a. incremental-verifier: the XPASS drift signal cannot fire under the registry model.**
- **What:** `incremental-verifier.md:216, :431` treat `xpass_drift` as the under-claim detector. But `validate()` refuses every unsupported cell before any kernel runs, so a strict xfail can never XPASS. At Phase 0, 56 working cells (bias, k_non_aligned, n_non_aligned) were invisible to `verify_supported` and were found only by a manual probe.
- **Evidence:** the verifier's own friction breadcrumb ("a strict xfail can never XPASS: real capability … is invisible to verify_supported"). Also `changelog.md`, Phase 0 Verification: "Drift: bias … k_non_aligned and n_non_aligned already computed correctly behind validate()".
- **Recommendation:** change the prompt. For each TARGET − SUPPORTED value, probe by widening SUPPORTED in-process, or add a `verify_supported --bypass-validate` mode. Then drop "xpass_drift: 0 (must be 0 to ship)" as a meaningful gate.
- **Confidence:** high.

**4b. perf-coordinator: the graduation gate does not check plan reachability or run `--dev`.**
- **What:** E3 graduated as "every raw K-walk with 1-row subblocks" (coordinator breadcrumb). The coordinator checked correctness with golden + LOOSE, which never reach that path off the focus configuration (§1a). Separately, a `--dev` timeout on the baseline was worked around ("use non-dev runs") and never reached the changelog (§2a).
- **Recommendation:** change `perf-coordinator.md` Step 5 / guard set:
  1. "When a graduated path is selected by a cost model or a non-axis facet, enumerate host `plan()` over golden + LOOSE cells. Add forced-plan correctness tests for every SUPPORTED axis value the path can reach."
  2. "Run the focus case and one cell per graduated path under `--dev` before committing."
  3. `perf-part-optimizer.md`: "A baseline that fails under `--dev` is a finding to report, not a mode to avoid."
- **Confidence:** med.

**4c. ttnn-expert-debugger: debug tests that monkeypatch planner internals become brittle gates.**
- **What:** Refinement 4b was an entire debug cycle. The cause: `test_g1_minimal_matmul_dest16_debug.py` forced `choose_subblock → (2, 2)`, and that subblock became illegal once Refinement 4 re-ranked the split.
- **Evidence:** `changelog.md`, Refinement 4b: "a debug test whose forced subblock ignores block divisibility breaks silently whenever the split ranking changes".
- **Recommendation:** add to the debugger prompt: "a committed test that patches planner internals must pin the whole plan it was written against (every ranking knob), or stay out of the gate set."
- **Confidence:** low-med.

**4d. incremental-verifier: the persistence of `verifier_report.json` is unspecified.**
- **What:** the full report is 1.5 MB and fails the 500 KB pre-commit hook. The verifier improvised a summary file (`verifier_report_summary.json`).
- **Recommendation:** state in the prompt that the full report stays in the results directory and only the summary is committed.
- **Confidence:** low.
