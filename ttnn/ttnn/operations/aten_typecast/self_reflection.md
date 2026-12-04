# Self-Reflection: aten_typecast

## Summary
- **Blind: 35/35 pass.** That is 25 golden `LOOSE_CASES` plus 10 `test_regression.py` cells; this blind pass has no translated cells. `verify_supported` (re-run) shows 35 `supported_pass` and 0 in every loud category. The trajectory only went up: P0 8 → R1 17 → R2 30 → R4 35, held through R5, Perf 1 and Perf 2. All five refinements are `[x]`, and SUPPORTED == TARGET.
- **No blind failure clusters**, so nothing in the blind pass calls for a golden or SUPPORTED change. §1 holds one structural coverage observation.
- **Most important finding (framework-level).** Perf 1's "permanent, free" profiling zone moved the compute kernel's first input wait out of `eltwise_chain`. That changes the schedule in production, not only under the profiler: the chain's one-time setup now runs after the first read lands. Perf 2 then spent its compute lever and an `ergonomics` helper-bypass row to undo it, with helper 2193 ns vs raw 2139 ns, which is inside the noise band. The root cause is the instrumentation guidance, not the helper.
- **The rest is also framework-level.** Prompts require a flag (`--no-py-zones`), a header (`perf_instrumentation.hpp`) and a tool (`noc_estimate`) that this checkout lacks. The part-optimizer's correctness gate has no rule against stale output.

## 1. Golden coverage → `eval/golden_tests/aten_typecast/feature_spec.py`

No blind failure clusters. One axis-blind observation, which no failure backs:

**G1: golden never runs the multi-block / ring-wrap regime that R5 and both perf rounds rewrote.**
- **What.** Every golden cell runs at ≤ 4 tiles per core, with 1-tile blocks and `num_blocks ≤ cb_depth`. So the blind pass never executes:
  - the reader's trid-ring retire and CB-slot wrap (`kernels/aten_typecast_reader.cpp:110-119`);
  - a ragged or empty final block (`extent < block_tiles`, `reader.cpp:118`, `writer.cpp:71`);
  - 4-tile DEST groups for the five SFPLOADMACRO elements;
  - trunc + wrap's per-group re-init of two element types at more than one tile per group.

  Only the op's own acceptance and perf drivers cover that regime. The taggers capture `alignment` only, so the facet is invisible to the axis model.
- **Evidence.**
  - Blind `test_results.json` `device_num_cores` (96/64/96/32/4/86/42/1/2) matches `plan_work()` at 110 cores. That gives at most 4 tiles per core, `block_tiles = 1`, and the ring never wraps.
  - A Perf 2 bench bug, "last page was never written … masked (stale correct data at the re-used output address)", was found by a sentinel A/B, not by golden (`perf-part-optimizer_breadcrumbs.jsonl`, 02:45:36).
- **Recommendation.** Propose two `LOOSE_CASES`:
  - `_case((1, 1, 1000, 2048), "float32", "int8")`
  - `_case((1, 1, 1000, 2048), "bfloat16", "float8_e4m3fn")`

  Both are 2048 tiles: 19 per core at 110 cores (≥ 32 on a 64-core grid). That is 5 blocks of 4 with a ragged 3-tile final block (the last core gets 15 tiles: 4 blocks, also ragged). CB depth 4 < 5 blocks and `read_depth` = 3, so the trid ring retires and wraps. Both are `non_aligned` and inside TARGET (TARGET has no size axis). Prefer these pinned cases over a new tagger: a tiles-per-core axis depends on the grid, and taggers see only inputs.
- **Confidence:** med. The gap is structural; no blind cell failed.

## 2. SUPPORTED honesty → `aten_typecast.py` `SUPPORTED` / `EXCLUSIONS`

**S1: honest. No edit proposed.**
- **What.** 35 `supported_pass`. 0 `supported_fail`, 0 `xpass_drift`, 0 `xfail_wrong_mode`.
- **Evidence.** `golden_blind_final/verifier_report.json`; `registry_snapshot.json` has SUPPORTED == `target.json` and `EXCLUSIONS = []`. The per-axis claim covers 81 pairs; golden samples 25, and the R4 done-when required all 81 exact in acceptance (`op_requirements.md`, R4).
- **Recommendation.** None for the registry.
- **Confidence:** high.

**S2: value-level limits are recorded only in design docs.** Low.
- **What.** Two divergences from torch are outside the golden input contract, so they are not registry over-claims:
  - a bf16 subnormal → bool reads False (`op_design.md:392`);
  - after Perf 1, f32 / bf16 → int32 no longer saturates out of range (`changelog.md:591`).

  torch-tt users only see the op file.
- **Recommendation.** Consider one line on each in the op's public docstring.
- **Confidence:** low.

## 3. Helper / reference docs

**D1: the zone-splitting advice leaves out that hoisting a helper's wait changes the production schedule.** High.
- **What.**
  - `.claude/references/device-zone-scope-attribution.md:112` says "hoist the wait out of the helper call".
  - `perf_instrumentation.hpp:10` says the scopes "are free when the device profiler is off".
  - Neither says the hoisted wait itself stays in production. `eltwise_chain` emits its one-time setup at call entry, before its own first wait (`chain.inl:3307`). A first wait hoisted ahead of the call therefore serializes that setup behind the first read.
- **Evidence.**
  - Perf 1 (`093e07a6d93`) added the hoisted `compute_wait_first` wait.
  - Breadcrumb 00:36:19 (rne_bf16_fast): "without it baseline 2710 … harness now matches real op (2790-2823)".
  - Perf 1's A/B kept "the same zones" on both sides (`changelog.md:597-598`), so the cost of the hoist itself was never measured.
  - Perf 2's `latency_chain` compute lever (−54 ns; chain end −45..−73 ns) and the `eltwise_chain` bypass row (`changelog.md:889`) exist to undo it. `lc_compute.cpp` also measured `LC_C_NOWAIT`, which drops the hoisted wait, as the zone-free form of the same fix.
- **Recommendation.** Add to §3 of the reference and to the `perf_instrumentation.hpp` header: "A hoisted wait is not free: it runs with the profiler off, and any setup the helper emits at entry (eltwise_chain: init + reconfig) now follows the wait. Put the zone inside the helper, or A/B the hoist against the un-instrumented kernel."
- **Confidence:** high.

**D2: numeric edge behaviour is missing from the typecast and predicate docs.** Med.
- **What.**
  - `typecast_tile` lists its supported pairs (`tt_metal/hw/inc/api/compute/eltwise_unary/typecast.h:38-72`) with no rounding column.
  - `Typecast` (`misc.hpp:46`) and `Nez` (`predicates.hpp:21`) say nothing about rounding mode, NaN or −0.0.
- **Evidence.** The run learned each of these from the task prompt or by probing on device:
  - Int32→Float16_b rounds once, ties away from zero (`op_requirements.md:92`, taken from the prompt);
  - the BH packer rounds F32→F16b ties away from zero (`changelog.md:541`; one perf option was spent proving it);
  - `Nez<>` was rejected because its NaN / −0.0 behaviour was unknown (`op_design.md:392`), which led to the custom `NonzeroFloat` element.
- **Recommendation.**
  - Add a "rounding / specials" column to typecast.h's pair list: RNE, ties-away, or toward-zero with saturation, plus NaN, −0.0 and subnormal handling.
  - Add one line on `Nez` / `Eqz` results for NaN and −0.0.
  - Add the packer's ties-away rounding to `numeric-formats-metal` SKILL.md.
- **Confidence:** med.

#### Helper gaps (perf)

| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` one-time setup (`InitReconfigOwner::Caller`), 1 row | ergonomics | **too-hard** (caused by instrumentation) | The default Chain mode already emits setup before its first wait (`chain.inl:3196-3200, 3307`). The need came only from Perf 1's hoisted wait (D1). `Caller` then meant rebuilding `copy_init` + each `init()` by hand: `chain.hpp:182` says only "`<emit the chain's one-time setup once, before the loop>`" and names no API. **helper 2193 vs raw 2139 ns (−2.5%, inside the ±5–8% band, `changelog.md:889`): no speed gained; the whole cost was working around the API.** | Doc line in `chain.hpp`: "Chain mode emits setup at entry, before the first wait; don't hoist the first wait if you want overlap." Add `eltwise_chain_setup(elts...)` (sketch A). |
| `noc_async_read_page` / `noc_async_write_page`, 1 row | capability | **missing** | `dataflow_api.h:1263-1264, 1448-1449` hard-code `noc_async_*_impl<NOC_MAX_BURST_SIZE + 1>` with no `max_page_size` parameter. `noc_async_read<max_page_size>` (`:546`) has one but marks the kernel OPAQUE (`:553`). The op now calls `_impl` and `tensor_accessor::detail::` internals (`page_io.hpp:33-58`). Each side alone is ~equal (reader −52..−127, writer −58..−94 ns, inside noise); only the bundle wins. | Add a `max_page_size` template parameter to the `_page` APIs (sketch B). |
| `compute_kernel_lib::Typecast` F32→F16b and F32/F16b→Int32, 2 rows | capability | **missing** (in the LLK, not the helper) | `misc.inl:90-93`: `Typecast` just forwards to `typecast_tile`, and the LLK has no SFPLOADMACRO schedule. 241→85 and 401→155 ns per tile; whole-op −4..−9% and −6%. | Upstream the schedules into BH `ckernel_sfpu_typecast`. `RneBf16` relies on the BH `SFP_STOCH_RND` RZ erratum, so it needs an arch guard. |
| `Typecast<Int32,F32>` + {`Typecast<F32,F16b>`, E4m3} fusions, 2 rows | capability | **missing** | Nothing fuses two conversions. `Typecast<Int32,Float16_b>` exists but does one rounding, ties away from zero, and that is not documented (D2). 248→156 and 327→182 ns per tile. | A rounding-policy parameter on `Typecast` (sketch C). Confidence: low (one call site). |
| no Float8_e4m3fn target, 1 row | capability | **missing** | typecast.h's pair list (`:38-72`) has no e4m3fn. 893→164 ns per tile. | Add an LLK `fp32 → e4m3fn grid (RNE, held in F32)` conversion, plus a `Typecast` mapping. |

**Record check.** Every SFPLOADMACRO element in `aten_typecast_lm_elements.hpp` and `page_io.hpp` has a row, so there is no unrecorded perf-phase bypass. R2's sfpi elements (`aten_typecast_elements.hpp:13-22`) predate the perf phase and are justified in their header.

```cpp
// A (too-hard) — the caller should not have to rebuild the chain's private boot setup
compute_kernel_lib::eltwise_chain_setup(CopyTile<in_block>{in}, Es{}..., PackTile<out_block>{out});  // exactly Chain-mode setup
{ MaybeDeviceZoneScope("compute_wait_first"); in.wait_front(block_tiles); }
eltwise_chain<InitReconfigOwner::Caller>(shape, CopyTile<in_block>{in}, Es{}..., PackTile<out_block>{out});

// B (missing) — single-packet page I/O that keeps the R/W note
template <typename AddrGen, bool enable_noc_tracing = true, uint32_t max_page_size = NOC_MAX_BURST_SIZE + 1>
void noc_async_read_page(uint32_t id, const AddrGen& g, uint32_t dst_l1, uint32_t offset = 0, uint8_t noc = noc_index);
noc_async_read_page<decltype(acc), true, in_page_bytes>(page, acc, l1_addr);

// C (missing, confidence: low) — torch's two-step int -> bf16 rounding in one element
Typecast<Int32, Float16_b, Dst::D0, IntToFloatRounding::ViaFloat32Rne>{}
```

## 4. Agent prompts

**P1: prompts require `--no-py-zones`, which this checkout's runner does not accept.** High.
- **What.** Without the flag in the runner, a profiled run produces no CSV and still reports PASS.
- **Evidence.**
  - These files mandate the flag: `perf-coordinator.md:66`, `perf-part-optimizer.md:92-94` ("Use `--no-py-zones` … even when…"), `ttnn-implementer.md:75`, and `perf-measure/SKILL.md:136`.
  - `scripts/run_safe_pytest.sh:37` (the usage line) does not list it.
  - Implementer breadcrumb (20:48:36): "silently passed through … produces no ops_perf_results CSV".
- **Recommendation.** Have the runner reject unknown pre-path flags, or make every prompt conditional, as `ttnn-implementer.md:246` already is.

**P2: `perf-part-optimizer.md:77-78` has no rule against stale output.** Med-high.
- **What.** The prompt says only "correctness-gated (vs torch or vs the baseline output)".
- **Evidence.**
  - A writer bug that never wrote the last page passed because the re-used output address still held the right values, and three domain runs were invalidated (breadcrumb 02:45:36).
  - A golden monkeypatch on a variant was silently a no-op (breadcrumb 03:20:30).
- **Recommendation.** Add to step 3: "Fill the output with a sentinel before every launch. When running golden against a variant, assert that the patched function is the one called."

**P3: the perf prompts depend on a header and a tool this checkout lacks.** Med.
- **Evidence.**
  - `perf-coordinator.md:50` names `perf_instrumentation.hpp`. It was missing; Perf 1 restored it from `a0eb0c5ea51`, which is not an ancestor of HEAD, and committed it outside the op directory (`changelog.md:459`).
  - The `noc_estimate` CLI was "not built" in R3, R5, Perf 1 and Perf 2 (`changelog.md:273, 350, 493, 728`), so every `/perf-ceiling-dm` gate fell back to the DRAM-spec cap.
- **Recommendation.** Have the pipeline's setup check for both (or build the `noc_estimate` target), and say in the prompts what to do when either is absent.

**P4: `.claude/eval/pipeline.py:633` injects "`--dev` exclusively for all testing".** Med.
- **What.** Measured perf refinements need production-mode device-ns, and `--dev` distorts those timings.
- **Evidence.** Verifier breadcrumb (21:06:41): "I had to decide for myself to profile without --dev."
- **Recommendation.** Say "Use `--dev` for correctness; measure device-ns without `--dev`."

**P5: the task prompt misdescribes the stock f32→bf16 path.** Low.
- **What.** `.claude/eval/prompts/aten_typecast.txt:47` says "the packer path is fine for float32 <-> bfloat16". But the BH packer rounds ties away from zero, so RNE needs the SFPU (`changelog.md:541`).
- **Evidence.** That sentence fed R3's "packer-rounding lever" note (`op_requirements.md:231`), and Perf 1 spent one option disproving it.
- **Recommendation.** Reword to "stock `typecast` (SFPU RNE) is fine; the packer's own F32→F16b rounding is ties-away".

**P6: CLAUDE.md is silent that the precompile collect pass runs test bodies on stub tensors.** Low.
- **Evidence.** Under `-s`, the first copy of the printed numbers is fake ("pcc=0.999999 … rel_rms=nan"; verifier breadcrumb 21:06:41).
- **Recommendation.** Add one sentence to the precompile paragraph of `.claude/CLAUDE.md`.
