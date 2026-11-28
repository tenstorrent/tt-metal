# Self-Reflection: g1_linear

## Summary
- **Blind pass is clean.** 1645 passed, 0 failed, 0 hangs, 305 skipped out of 2238. Golden `test_op` had 1462 pass, 288 xfail and 288 INVALID skips. Translated: 164 pass, 17 skips that the suite itself declares. Regression: 19/19. `verify_supported`: 1626 `supported_pass`, **0 `supported_fail`, 0 `xpass_drift`**.
- **Refinement queue finished.** All 5 refinements are `[x]`, and SUPPORTED now equals TARGET apart from the one EXCLUSION that feature_spec itself designates. The trailing perf phase ran 2 rounds: 4 ideas graduated, 2 were null, and it logged 4 helper-bypass rows.
- **Most important finding (framework-level):** both perf rounds, and Refinements 3 and 5, went to PERF FOCUS 1. That shape was already **below its own `roofline_ns`** (56.7 µs measured against 59.2 µs). Meanwhile four Qwen prefill LOOSE_CASES sit at 1.39–1.54× roofline and never received a perf round (§4.1).
- **No op-level correctness problems were found.** The other findings are about helper docs and contracts (`OutWithRelu` leaves PACK_RELU armed; three genuinely missing helper capabilities) and about prompts.

## 1. Golden coverage (`eval/golden_tests/g1_linear/feature_spec.py`)
No blind failure clusters exist, so nothing here is driven by a failure. One preventive gap that is inside TARGET:

**1.1 The perf-graduated bank-walk branches are golden-tested only with bias=none and activation=none.**
- **What:** Perf 1 and 2 rewrote the R1b paths (the K tail split, the capped B stream, posted A rounds). Their bench domains include bias and gelu variants and the part-filled bank class, but all 22 LOOSE_CASES pin `bias="none"` and `activation="none"`. The `INPUTS` shapes are small, and by construction "Every untransposed N splits evenly over 8 DRAM banks". So bank fill (N mod 8 banks × 32) is a facet no tagger captures, and its combination with bias or activation is never exercised at model scale. Transposed B at model scale is only in a unit guard (`r1b_flat_tb_gate_up`, 105 µs against 57 µs untransposed).
- **Evidence:**
  - `changelog.md` (Perf 2 portfolio): "in_proj / m32 with bias (+gelu) −11 to −20 %". This was measured only in the part-optimizer bench.
  - `feature_spec.py`, INPUTS comment: "Every untransposed N splits evenly over 8 DRAM banks".
  - `_case(...)` defaults to `bias="none", activation="none"`, and no LOOSE_CASES call overrides either.
- **Recommendation:** add LOOSE_CASES entries (both are in TARGET; `_qwen_prefill` forwards `**extras` to `_case`):
  - `_qwen_prefill(128, 5120, 4160, None, in0_block_w=8, act_buffer="l1", bias="row", activation="gelu")`: part-filled bank, bias, and the SFPU final pack.
  - `_qwen_prefill(128, 5120, 8704, None, in0_block_w=8, act_buffer="l1", activation="silu")`: the focus shape plus an activation. Perf 1 measured silu at +11.9 µs over the floor here.
  - Optionally, transposed B at scale: `((1,128,5120),(8704,5120),"b")`, bfp4, LoFi.
  - Consider a `bank_fill` tagger axis (`even` | `part_filled`) on N.
- **Confidence:** med. The gap is real; that it hides a bug is unproven, since the benches report bit-identical outputs.

The 17 translated skips (9 Wormhole-only, 8 "in1 CB alone exceeds the L1 budget") come from the suite author's commit a45115ab, not from an agent. No action.

## 2. SUPPORTED honesty (`g1_linear.py` SUPPORTED / EXCLUSIONS)
No findings.
- `supported_fail` = 0 and `xpass_drift` = 0 in `golden_blind_final/verifier_report.json`. The same holds in every phase snapshot (phase0 through perf_2).
- The 288 xfails all match the single EXCLUSION `{dtype: FLOAT32, fp32_dest_acc_en: False}`. feature_spec.py names that cell as "an op-side EXCLUSION (precision convention), not INVALID".
- No unchecked refinements, so no TARGET values are pending.

## 3. Helper / reference docs

**3.1 `matmul_block` `OutWithRelu`: the header says nothing about relu state, and the "no caveats" support-matrix claim is misleading.**
- **What:**
  - The helper arms PACK_RELU at the start of the last K-block, *before* `pre_k_block()`, and never disarms it.
  - So a `PreKBlockFn` that packs (a transpose, a tilize) is clamped.
  - So is every spill after that point: the next call's spills, and the helper's **own** next batch iteration when `batch > 1 && num_k_blocks > 1`.
  - The implementer found this the hard way and wrote two workarounds (a `DisarmReluAfterLast` PostKBlockFn, and a disarm/re-arm inside `TransposeActKBlock`).
- **Evidence:**
  - `matmul_block_helpers.inl:217-219` arms (`llk_pack_relu_config(ReluConfig::zero())`); `:223` is `pre_k_block(...)`. That arm is the file's only relu config call, so there is no disarm.
  - `matmul_block_helpers.hpp:19`: "every cell supported, no caveats". `:53`: "OutWithRelu pack to out_buf with PACK_RELU".
  - `changelog.md:1756`: "the helper `OutWithRelu` never disarms PACK_RELU and arms it before the `PreKBlockFn`".
  - `kernels/g1_linear_compute.cpp:279`: `DisarmReluAfterLast`.
- **Recommendation:** have the helper disarm (`ReluConfig::none()`) after the last K-block's pack and arm only after `pre_k_block()`. Failing that, add one line at `hpp:53`: "Arms PACK_RELU before PreKBlockFn on the last K-block and leaves it armed; caller must disarm (PostKBlockFn) if any pack follows, including batch>1."
- **Confidence:** med. The helper-side batch>1 corruption is inferred from the `.inl`, not device-verified.

**3.2 Raw unpack-to-DEST reload: the transpose_b haloize hazard is written down nowhere.**
- **What:** the part-optimizer's direct partials reload broke under transpose_b, because the in1 transpose's haloize bit stays set on unpacker 0. It was found by bench, and is fixed in `kw::matmul_reload_out`.
- **Evidence:** `perf-part-optimizer_breadcrumbs.jsonl`: "Found transpose_b hazard (haloize on unpacker0 during direct reload)".
- **Recommendation:** if Row 1 below becomes a helper mode, the mode should own the haloize toggle. Until then, add a sentence to the `transpose` template-param doc (`hpp:277`): "sets unpacker-0 haloize; any raw unpack between matmul calls must clear it."
- **Confidence:** low (one site).

#### Helper gaps (perf)
| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (`LastBlockTarget::Out` reload) | capability: no last-K-block reload that keeps matmul state live; no pre-wait reload hook | **missing** | `.inl:316-351`: under `enable_reload`, every subblock runs `copy_init` + `copy_block` + `matmul_block_init`. `PreKBlockFn` does run before the waits (`.inl:223` vs `:266`), but DEST is only acquired inside the subblock loop (`.inl:307`), so no hook can preload subblock (0,0). Isolated finalize over the floor: helper +1202 ns, raw +667 ns | Add a reload mode that unpacks partials straight to DEST without re-init, plus an option to prefetch the first subblock (sketch A) |
| `compute_kernel_lib::matmul_block` (`In0SourceFn` / `InputPolicy`) | capability: no per-K-block in0 tile offset; no "retain one in0 slot across K pieces" | **missing** | `hpp:214-229`: `NoIn0Source` returns a CB id only, and `NoIn1BaseOffset` exists for in1 alone. `.inl:293`: `in0_index_subblock_offset = 0`. `.inl:118`: `NoWaitNoPop` is static_asserted off for in0. `hpp:68-71`: retain applies only on the last block. Workaround at `g1_linear_compute.cpp:158` mutates `fifo_rd_ptr`, and `g1_linear_writer.cpp:323-329` pushes phantom slots | Add an `In0BaseOffsetFn` (twin of `In1BaseOffsetFn`) and an in0 policy that keeps one slot across N K-pieces (sketch B) |
| `dataflow_kernel_lib` `SenderPipe::send()` (mcast) | capability: payload always non-posted | **missing** | `mcast_pipe.inl:244-248`: `async_write_multicast<...>(..., linked)` has no posted argument. `SourceL1Guard::CallerManaged` (`pipe_common.hpp:13`) only skips the source fence, not the per-packet acks. The bypass also reaches into `detail::SenderPipeImpl` template params (`g1_linear_tx_posted.hpp:34`) to recover private bindings. Measured 4.83 → 3.84 µs per 256 KB round | Add a `send<Guard, PayloadWrite::Posted>()` option, plus a public way to get the bindings (sketch C) |
| none: dataflow CB-producer family (`dfb_helpers_dataflow`, `local_copy_helpers_dataflow`) | capability: no in-flight producer ring (deferred push, trid-retired chunks) | **missing** | Only trid primitives exist (`local_copy_helpers_dataflow.hpp:147,158`). The ring appears only as a commented usage pattern (`local_copy_helpers_dataflow.inl:96-108`). The same hand-rolled "reserve ahead, push on retire" ring also exists on the writer's A ring (`g1_linear_writer.cpp:252`, `:305-306`, `cb_pages_reservable_at_back`), largely seed code with no row. Measured in_proj 47.8 → 41.3 µs, m32 111.6 → 89.0 µs | Add a producer helper that owns trid tagging, ring-slot addressing, retire-then-push and drain (sketch D) |

- All four rows hold up against the `.hpp`/`.inl` code. None is `undocumented` or `too-hard`, and none is an ergonomics row with ~equal ns: every row shows a measured gain.
- **Kernel cross-check:** the run's raw additions (`git diff 5404c4941d5..HEAD -- kernels/`) map onto these rows, with one exception: `TransposeActKBlock` (`g1_linear_compute.cpp:236-272`, raw `transpose_init`/`transpose_block`/`pack_tile`). That is a Refinement 1 bypass, not a perf one, and it is justified at the kernel head and in `changelog.md` (Refinement 1). It is **missing**: no kernel_lib helper transposes a tile. It is recorded, just not in a perf table, so it is not counted as a gap in the record.
- **API sketches** below, each derived from its bypass site. Confidence: low, since each comes from a single call site.

```cpp
// A — reload partials into DEST without leaving matmul mode (derived from kw::matmul_reload_out)
matmul_block<false, false, LastBlockTarget::Out, OutputCBLayout::TileRowMajor, InitMode::Short,
             ..., ReloadMode::DirectToDest /*no copy_init/matmul_block_init per subblock*/,
             /*prefetch_first_reload=*/true>(in0, in1, out, partials, shape);

// B — K tail pieces read sub-slices of one fronted A slot (derived from TailAIn0/TailAPost + phantom pushes)
struct TailIn0Off { uint32_t operator()(uint32_t kb) const { return kb >= KS::n0 ? KS::k0(kb) - KS::tail_k0 : 0; } };
matmul_block<..., InputPolicy::RetainAcrossPieces /*in0*/, ..., In0BaseOffsetFn = TailIn0Off>(
    in0, in1, out, partials, shape.with_in0_pieces(KS::tail));   // writer pushes one real slot, no phantoms

// C — posted payload on the existing pipe (derived from gm_tx::PostedSender)
pipe.send<SourceL1Guard::Guard, PayloadWrite::Posted>(slot, slot, bytes);

// D — in-flight producer ring (derived from reader.cpp b_cap)
dataflow_kernel_lib::InflightRing<cb_weight_tiles, /*trids*/4> ring(noc, block_tiles, depth);
for (kb ...) { for (row ...) ring.read_chunk(acc.get_noc_addr(page), bytes); ring.end_block(); }  // pushes on retire
ring.drain();
```

## 4. Agent prompts (`.claude/agents/*.md`)

**4.1 perf-coordinator: the perf-flagged focus is mandatory, with no exit once it is at roofline.**
- **What:**
  - The prompt makes the `attention:` LOOSE_CASE the "mandatory primary target", with no exit clause.
  - Refinement 5 had already brought the focus to 58.0 µs, under its 59.2 µs `roofline_ns`. Perf 1 then measured both stages "Roofline-gated out" and still ran two rounds on the focus.
  - Both rounds ended with the focus inside noise and unclaimed. The wins landed elsewhere, and the worst-ratio LOOSE_CASES were never targeted.
- **Evidence:**
  - `perf-coordinator.md:89-92`: "A perf-flagged entry … is the **mandatory primary target**".
  - `changelog.md:1991`: "Roofline-gated out: the B stream (≈97 % of DRAM peak) and the matmul (≈97 % of FPU peak)".
  - `changelog.md:2026`: "not claimed as a win". `changelog.md:2114`: "Flat (−0.4 %, inside noise; not claimed)".
  - Blind `device_kernel_ns / roofline_ns`: focus 0.96×. Prefill out_proj (A in L1) 1.54×, in_proj 1.46×, qkvg 1.43×, o_proj 1.39×.
- **Recommendation:** add to `perf-coordinator.md` after line 92: "If the focus already measures ≤ ~1.05× its `roofline_ns`, or Step 1 roofline-gates every ranked stage, record that and retarget the round to the LOOSE_CASE with the largest measured/`roofline_ns` ratio." Consider the same gate in the verifier's perf-refinement queueing.
- **Confidence:** high on the facts; med on the exact threshold (the formula's 90 % DRAM efficiency is beatable, as the 97 % measured here shows).

**4.2 Implementer task prompt: warm-start seed vs the "write from scratch / no pre-existing implementation" rule.**
- **What:** the implementer had to guess whether it was allowed to read or edit the seeded genify_matmul files.
- **Evidence:** `ttnn-implementer_breadcrumbs.jsonl` (friction): "Whether reading/editing the seed is allowed had to be inferred from the design."
- **Recommendation:** for warm-start runs, state in the implementer/task prompt that the seeded files are the starting point to adapt per op_design's Phase 0 delta, and that the integrity rule targets the stock op only.
- **Confidence:** med.

**4.3 incremental-verifier: "validate() as first line" conflicts with op prompts that mandate ValueError contract checks first.**
- **Evidence:**
  - `incremental-verifier.md:69`: "must call `validate()` as its first line".
  - `incremental-verifier_breadcrumbs.jsonl`: "the conflict has to be resolved by judgment each run".
- **Recommendation:** reword to "validate() runs before any kernel work, after the contract (ValueError) checks when the op prompt mandates them."
- **Confidence:** med.

**4.4 perf-coordinator: guard benches built their own reference.**
- **What:** the Perf 1 guard compared against the unquantized B, so a bfp4 weight showed a ~0.11 rel-RMS miss. That was masked because Perf 1 compared HEAD against graduated rather than against the truth. It was fixed in Perf 2.
- **Evidence:**
  - `changelog.md:2151`: "it compared against the unquantized B".
  - The golden harness already does this correctly (`helpers.py:277`, `quantize(B, weight_dtype)`).
- **Recommendation:** in `perf-coordinator.md` Step 4, add: "Guard / bench correctness checks reuse `eval/golden_tests/<op>/helpers.py` reference construction (quantized operands); never a fresh torch reference."
- **Confidence:** low (one occurrence; caught within the run).

**4.5 incremental-verifier: unclear whether `verifier_report.json` should be committed.**
- **What:** the full 1.4 MB report trips the 500 KB pre-commit check. The agent committed a 628 B summary instead.
- **Evidence:** `incremental-verifier_breadcrumbs.jsonl`: "the prompt lists it as a deliverable but does not say whether to commit it".
- **Recommendation:** state at `incremental-verifier.md:568` that the full JSON stays in `<results_dir>` and only the summary is committed.
- **Confidence:** low.
