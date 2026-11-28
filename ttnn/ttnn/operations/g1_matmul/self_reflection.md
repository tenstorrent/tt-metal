# Self-Reflection: g1_matmul (run 1)

## Summary
- **Final blind pass:** 2060 passed, 3 failed, 0 hangs, 2460 total. Golden: 1569 pass, 344 xfail (all EXCLUSIONS), 4 INFEASIBLE_L1. Regression: 14/14. Translated: 477 pass, **3 fail**, 4 xfail, 45 arch skips. `verify_supported`: 2046 `supported_pass`, **3 `supported_fail`**, 0 `xpass_drift`.
- **None of the 3 failures is a numeric or op bug. All 3 come from the eval harness:**
  - the L1-profiling wrapper disables the program cache for every graded test, which breaks 2 cache-count tests;
  - the same wrapper turns a correctly raising "invalid input" test into a failure.
- **Most important finding (framework):** with the program cache disabled, the 3 cache-reuse tests pass without testing anything. Program-cache correctness was never measured in the blind pass.
- **Most important helper finding:** `matmul_block`'s `OutWithRelu` arms PACK_RELU and never clears it. That silently corrupts the next batch's partial sums. The implementer caught it with a negative control.
- **Run shape:** 7/7 refinements `[x]`, plus 2 perf rounds. Two perf ideas graduated: the W pass went from 11.30 to 9.25 µs and the L1-output H pass from 48.6 to 33.2 µs. The flagged H pass did not move (DRAM-write floor).
- **Overall:** the problems are framework-level (harness, helper, perf docs), not op-level.

---

## 1. Golden coverage / test universe

**1.1 L1 profiling disables the program cache, so every translated program-cache test is meaningless.** (harness, high)
- **What:**
  - `eval/l1_profiling.py:start_for_item` calls `device.disable_and_clear_program_cache()` before every graded test body and re-enables the cache only afterwards. Every `num_program_cache_entries()` delta inside the body is therefore 0.
  - Effect on the miss tests: both cache-miss tests fail with "added 0 and 0".
  - Effect on the reuse tests: `test_matmul_cache_reuse_same_config`, `test_program_cache_reuses_the_program` and `test_multirow_program_cache` (all assert a delta of 0) pass without testing anything.
  - Why it matters: generic_op keys the cache only on the descriptor's structure (`generic_op_device_operation.cpp:78-101`: runtime-arg *sizes*, not values, and no tensor args). Stale-cache bugs are a real risk for descriptor ops, and this harness hides them.
- **Evidence:**
  - `eval/l1_profiling.py:46` `device.disable_and_clear_program_cache()`.
  - `golden_blind_final/pytest_stdout.log:6670`: "Disabling and clearing program cache" at the setup of `test_matmul_cache_miss_different_shape`.
  - Failure message: "different N (192 vs 256) must produce 2 distinct cache entries, the two calls added 0 and 0".
  - This has been known since Phase 0: changelog "Phase 0 — Verification" says "2 supported_fail are harness artifacts … the program cache under a module-scoped device". That root cause is wrong: the cache is disabled, not shared.
- **Recommendation:** propose one of these:
  - skip the L1 capture for tests that read `num_program_cache_entries` (a `no_l1_capture` marker, emitted by the translator for `test_*program_cache*` sources); or
  - run the capture with the cache left enabled and record only first-call peaks.
- **Confidence:** high.

**1.2 The L1 profiler turns a passing expect-raise test into a failure.** (harness, high)
- **What:**
  - `test_matmul_same_shape_but_invalid` passes its own assertion: the op raises `ValueError` in `_check_contract` (`g1_matmul.py:370`) before allocating or dispatching anything.
  - `capture_for_item` then raises `L1ProfilingError("peak_total=0")`, because no graded allocation happened.
  - It is the only `pytest.raises` test in the translated file, and it fails 1/1.
- **Evidence:**
  - `test_translated.py:1125` `with pytest.raises((ValueError, RuntimeError)): g1_matmul(...)`.
  - Failure: "L1 profiling returned peak_total=0; expected a positive allocation peak from the graded operation".
- **Recommendation:** in `eval/l1_profiling.py:capture_for_item`, treat `peak_total == 0` as "no graded allocation" (record nothing, don't raise) when the test passed. Alternatively, skip capture for tests whose op call is wrapped in `pytest.raises`.
- **Confidence:** high.

**1.3 Golden reaches the perf-graduated paths only at tile-aligned shapes.** (axis-blind, medium)
- **What:**
  - The paths are: the whole-walk write split, the post ring (`TAIL_RING`), the injector no-split with B/A round overlap, and the B pair exchange.
  - The op's cost model chooses these paths from size and shape predicates such as output share, `grid_m > 1` and the resident R1a walk. No `INPUT_TAGGERS` facet captures them.
  - Golden reaches them only through `LOOSE_CASES`, and every loose case has M, K and N as multiples of 32. Their ragged edges (a short last line or M-block) are tested only in unit benches.
  - The `alignment=m_non_aligned` cell *looks* covered, but only at INPUTS shapes that never take these paths.
- **Evidence:**
  - changelog Refinement 3: "No golden INPUTS / API_INPUTS shape enables it".
  - Perf 2 domain sweep: "W pass ragged L1 … 10.47 → 9.26", from the unit bench `test_g1_matmul_perf_upsample.py:171` `(1, 32, 125, 256)`.
  - `feature_spec.py` LOOSE_CASES: every shape is 32-aligned.
- **Recommendation:** propose a `LOOSE_CASES` entry that pins a ragged-M W pass on the R1a writer-read split/injector path:
  `_case((1, 32, 125, 256), (1, 1, 256, 1024), None, dtype=_BFP8, weight_dtype=_BFP8, fidelity=_LOFI, acc=False, math_approx_mode=True, act_buffer="l1", out_buffer="l1")`.
  Do **not** promote "path" to an axis: it is a cost-model output, not an input property.
- **Confidence:** medium. That this exact shape takes the path rests on the perf bench's domain sweep, not on a golden run.

**1.4 `(dtype=float32, width_sharded, batched)` is claimed SUPPORTED but never measured.** (medium)
- **What:**
  - The only batched INPUTS entry is `(3,16,128,64)@(3,16,64,64)`. In fp32 with width_sharded, all 4 weight_dtype cells are INFEASIBLE_L1: a 768 KB A shard plus a 768 KB output shard per core.
  - As a result, no fp32 width-sharded batched cell runs anywhere in golden. bf16 and bf8b pass 8/8 each.
- **Evidence:** blind `test_results.json`, 4× "INFEASIBLE_L1: op: TT_FATAL … bank_manager.cpp:390". Refinement 1 changelog explains why no shard spec can fit.
- **Recommendation:** propose a smaller pinned case (128 KB shards): `_case((2, 4, 128, 64), (2, 4, 64, 64), None, dtype=_FP32, weight_dtype=_BF16, fidelity=_HIFI4, placement="width_sharded")`.
- **Confidence:** medium.

## 2. SUPPORTED honesty

**2.1 There is no real over-claim.**
- All 3 `supported_fail` are the harness failures in 1.1 and 1.2. Neither fixing the op nor demoting a cell applies.
- Adjusted count: 0 over-claims and 0 `xpass_drift`.
- The 348 `xfail_expected` all match an EXCLUSIONS entry: fp32 × 16-bit DEST, dram_sharded × batched, transposes or shared-A on sharded placements. No golden refusal comes from a SUPPORTED-axis miss.
- **Confidence:** high.

**2.2 One SUPPORTED cell is unverified, not dishonest.** `(float32, width_sharded, batched)` has 0 measured cells (see 1.4). Consider adding the loose case rather than touching SUPPORTED. **Confidence:** medium.

## 3. Helper / reference docs

**3.1 `matmul_block` `LastBlockTarget::OutWithRelu` never clears PACK_RELU, and arms it before `PreKBlockFn` runs.** (high)
- **What:**
  - The helper calls `llk_pack_relu_config(ReluConfig::zero())` at the last K-block. It never resets it, and it is the only relu call in the file.
  - Any later pack therefore runs through relu: the next batch's or block's partials, or a PreKBlockFn's own packs.
  - Inferred from reading the code: the helper's own `shape.batch > 1` loop with multiple K-blocks would relu batch 1's partials.
  - The header says only "pack to out_buf with PACK_RELU".
- **Evidence:**
  - `matmul_block_helpers.inl:217-220`, `matmul_block_helpers.hpp:53`.
  - Implementer breadcrumb (20:33:14): "helper OutWithRelu never clears PACK_RELU; next block/batch partials would be relu-d"; negative control "multi-block relu PCC 0.81".
  - Workarounds in `g1_matmul_compute.cpp:169-177` and `:190-193`.
- **Recommendation:** fix in the helper: arm PACK_RELU after `pre_k_block()` and clear it after the last K-block's pack. At minimum, add to `hpp:53`: "PACK_RELU stays armed on return and during the last K-block's PreKBlockFn; the caller must clear it before any later pack (next batch/block partials)".
- **Confidence:** high for the never-cleared behaviour; medium for the inferred in-helper batch>1 corruption.

**3.2 `/perf-measure` states a ±2–3% noise band and "one run per variant". This op's focus shape spreads about ±8%.** (medium-high)
- **What:**
  - The same code, measured fresh, gave 49.3–55.4 µs (R7) and 47.0–53.4 µs (Perf 2 base and after) on the DRAM/NoC-contention-bound H pass.
  - Agents had to fall back to alternating medians of 3 to rule out false wins and regressions.
- **Evidence:**
  - `.claude/skills/perf-measure/SKILL.md:283` "The noise band is ±2–3%".
  - changelog R7 "49.3 / 50.7 / 52.5 / 55.4 / 53.9 µs"; Perf 2 table "53.37 / 48.80 / 51.54".
- **Recommendation:** add a line: "Contention-bound shapes (DRAM/NoC sinks across many cores) can spread ±10%. Measure the base's spread with 3 alternating runs before judging a lever against it."
- **Confidence:** medium-high.

**3.3 `/perf-measure` "measure a fresh kernel build" doesn't say how. A `git checkout` of base kernels did not rebuild.** (medium)
- **Evidence:** Perf 2 caveat: "the JIT kernel cache did NOT rebuild after `git checkout` restored the base kernels. The first alternating pass ran the new binary for 'base'". It was caught only because a zone was missing. Rule text: `SKILL.md:277`.
- **Recommendation:** add: "Restoring older sources (`git checkout`/`stash`) may keep the cached binary. Delete the op's kernel entries from the JIT cache before each A/B swap, and confirm with a variant-unique zone."
- **Confidence:** medium.

#### Helper gaps (perf)
| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `dataflow_kernel_lib` McastPipe `ReceiverPipe::receive(round)` | capability: ack and wait fused, so the receiver can't ack B before running A's round (Perf 2; also the seed's `gm_rx::SplitReceiver`) | **missing** | `mcast_pipe.inl:410-428` does the ack `consumer_ready_.up` and then the blocking `data_ready_.wait*`; `mcast_pipe.hpp:162-163` has no split face. Workaround `g1_matmul_rx_split.hpp:8-18` reaches into `dataflow_kernel_lib::detail::` (`ReceiverPipeImpl` params, `make_mcast_semaphore`, `PositionalMcastRuntime`). Two bypass sites: `reader.cpp:1408/1469` plus the A receive. | Add `receive_ack(round)`, non-blocking `ready(round)` and `receive_wait(round)`, with `receive()` = ack + wait. This also removes the op's dependency on `detail::`. |
| `dataflow_kernel_lib` McastPipe / ChainPipe (B pair half-exchange, Perf 1) | capability: "one sender's payload per round" | **missing**, but re-scoped | A symmetric exchange is two opposite-direction pipes with one sender each, and the pipes can describe that topology. What is actually absent is the same gap as row 1: every wait (`mcast_pipe.inl:77,170` `consumer_ready_.wait(args_.ack_count)` and the receiver wait above) blocks with no poll or idle hook. The bypass needs the waits to serve write-split posts (`reader.cpp:1375-1386` `pair_wait` …). | Same non-blocking `ready()` / `try_*` face on both the sender and the receiver. Confidence low that a 1-core-rectangle SenderPipe covers the unicast leg (not verified). |
| `local_copy_helpers_dataflow` trid API | capability: "Trids exist only for reads" (Perf 1 ring) | **missing** (narrow) + **undocumented** (partial) | The helper is read-only (`local_copy_helpers_dataflow.hpp:139-158`). The core `Noc` API already has tagged writes, `Noc::async_write<NocOptions::TXN_ID>` (`noc.h:421-452`), and a blocking per-trid flush, `async_writes_flushed<TXN_ID>` (`noc.h:783-790`). That covers `writer.cpp:648/651` and the spin at `writer.cpp:385`. Only the **non-blocking** write probe used by `ring_can_retire` (`writer.cpp:377`) is truly absent: `noc.h:780` "TODO (#31405)", and `is_read_trid_flushed` (`noc.h:722`) has no write twin. | Add `Noc::is_write_trid_sent(trid)`. Point the helper header at the `Noc` TXN_ID write and flush API, and add `set_write_trid` docs. |
| (non-perf, Refinement 4) tile transpose for `transpose_a` | recorded in-kernel: "no helper expresses a 32x32 tile transpose" | **missing** | No transpose in `ttnn/cpp/ttnn/kernel_lib/` (grep). Raw `transpose_init` / `transpose_block` / `pack_tile` plus manual reconfig and L1-acc / PACK_RELU handling in `g1_matmul_compute.cpp:183-215`. | A `transpose_tiles(in_cb, out_cb, n)` compute helper, or an eltwise_chain element, that owns the init and reconfig. |

- **No ergonomics rows:** every row shows a real speed delta (48.6 → 33.1, 11.3 → 10.3 and 10.65 → 9.25 µs). No row is a "~equal ns" API-avoidance case.
- **Unrecorded bypasses: none found.** The raw NoC calls added by the perf commits (`2eb7b739771`: `noc_async_write`, `noc_semaphore_inc` / `set_remote`, `noc_async_write_one_packet_with_trid`, `ncrisc_noc_nonposted_write_with_transaction_id_sent`) all map to rows 2–3. `0f1a4fceaa5` adds no new raw calls; it reuses `SplitReceiver`.
- **Naming error in one row:** the Perf 2 row names `make_line_pipe` as a `dataflow_kernel_lib` helper. It is the op's own wrapper (`g1_matmul_reader.cpp:271`).

API sketch (confidence medium, derived from `SplitReceiver` plus the pair loop):
```cpp
// ReceiverPipe
void receive_ack(uint32_t round);          // consumer_ready.up(sender(round))
bool ready(uint32_t round) const;          // non-blocking data-ready test
void receive_wait(uint32_t round);         // wait + consume the flag
template <class Idle> void receive_wait(uint32_t round, Idle&& idle);  // idle() while !ready
// SenderPipe
template <class Idle> void send(uint32_t src, uint32_t dst, uint32_t size, Idle&& idle);
// call site (reader, B/A overlap):
b_pipe.receive_ack(r); a_pipe.receive(r); b_pipe.receive_wait(r, [&] { serve_posted(); });
// Noc
bool is_write_trid_sent(uint32_t trid) const;   // twin of is_read_trid_flushed
```

## 4. Agent prompts

**4.1 `incremental-verifier.md` has no lane for harness-caused `supported_fail`.** (medium)
- **What:**
  - The verifier saw both harness failures at Phase 0 and labelled them "harness artifacts", with a wrong root cause.
  - It left them standing, against its own exit rule ("anything else must be 0").
  - Nothing routed them to the framework, so they reappeared in the blind pass.
- **Evidence:** changelog "Phase 0 — Verification": "2 supported_fail are harness artifacts that pass standalone"; `incremental-verifier.md:607`.
- **Recommendation:** add a `supported_fail` row for harness defects: "Re-run standalone with `EVAL_CAPTURE_L1` unset. If it passes, log a `friction` breadcrumb with `surface=harness` and the root-cause `file:line`. It does not block the exit and is not excluded."
- **Confidence:** medium.

**4.2 Verifier Testing Protocol §2 leaves `<results_dir>` unspecified and ignores the 10-minute foreground cap.** (medium)
- **Evidence:** verifier breadcrumbs (18:35:56–57):
  - "a /tmp path collided with a concurrent agent … golden run had to be redone";
  - "golden suite … exceeds the Bash tool 10-minute foreground cap".
- **Recommendation:** at `incremental-verifier.md:204`, prescribe a checkout-local, gitignored `generated/<op>_verify/golden<N>`. State that `eval_test_runner.sh` is launched detached and polled on `golden_results.txt`.
- **Confidence:** medium.

**4.3 `perf-part-optimizer.md` "reconstruct just your part … NOT the whole op" was not followed in 4 of 6 experiments. The bottleneck could not be isolated.** (low-medium)
- **What:**
  - The focus is bound by grid-wide NoC/DRAM contention, so subagents snapshotted the whole op (`wsd_op/`, `wi_op/`, `hwr_op/`, `grad_op/`).
  - Those snapshots put about 60k lines (4.9 MB) of duplicate op copies into the branch, including 3.6k-line program descriptors.
- **Evidence:**
  - Breadcrumbs: "snapshot of op at HEAD into perf_experiments/h_write_head_ramp/hwr_op", "snapshot op to perf_experiments/w_injector_rebalance/wi_op".
  - `perf-part-optimizer.md:70`; commits `2eb7b739771` and `0f1a4fceaa5`, about 23–28k insertions each.
- **Recommendation:** sanction a "whole-op variant" mode for contention-bound stages, with the variant expressed as a `.patch` against the base commit plus the bench file, not a full copy. The coordinator commits patches only.
- **Confidence:** low-medium.
