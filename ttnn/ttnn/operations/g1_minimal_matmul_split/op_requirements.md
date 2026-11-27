# Operation Requirements: g1_minimal_matmul_split

## Definition
- **Formula**: `Y = A @ B (+ bias)`; epilogue none → `Z = Y`, gelu → `Z = gelu_exact(Y)`, swiglu →
  `Z[..., 32j + c] = silu(Y[..., 64j + c]) · Y[..., 64j + 32 + c]`; `outputs[ch] = Z[..., ch·w : (ch+1)·w]`,
  `w = width(Z) / chunks`. A's leading dims fold into M (each image tile-padded on its own); B is one (K, N) matrix.
- **PyTorch Reference**:
  ```python
  def ref(a, b, chunks=3, bias=None, gelu=False, swiglu=False):
      y = a.float() @ b.float()
      if bias is not None:
          y = y + bias.float().reshape(-1)          # (…, 1, N) broadcast over rows
      if gelu:
          y = torch.nn.functional.gelu(y)            # exact (erf) GELU
      if swiglu:                                     # (gate, up) tile pairs
          *lead, n = y.shape
          t = y.reshape(*lead, n // 64, 2, 32)
          y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)
      return list(torch.chunk(y, chunks, dim=-1))
  ```
- **Import Path**: `from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split`
- **Function Signature**:
  `g1_minimal_matmul_split(input_tensor, weight_tensor, *, chunks=3, dim=-1, bias_tensor=None, fused_activation=None,
  config=None, memory_config=None, dtype=None, compute_kernel_config=None, fuse_swiglu=False) -> list[ttnn.Tensor]`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16, bfloat8_b, float32]
- **SUPPORTED weight_dtype**: [bfloat16, bfloat8_b]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED fp32_dest_acc_en**: [True, False]
- **SUPPORTED bias**: [False, True]; **activation**: [none, swiglu]
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, m_non_aligned}; chunks ∈ {single, split};
  chunk_tiles ∈ {even, odd}
- **EXCLUSIONS**: `{dtype: float32, fp32_dest_acc_en: False}`, `{weight_dtype: float32, fp32_dest_acc_en: False}`
  (permanent, precision convention); `{bias: True, activation: swiglu}` (Phase 0 only → Refinement 1)
- **Cores**: full grid; regimes R1 / R1a (2-D line multicast) / R1b / R1b-bank (bank-run weight streaming, A
  broadcast, swiglu partner exchange) / R1e (tall-narrow, B multicast) chosen per call by `plan()`
- **Compute config**: caller's `ComputeConfigDescriptor`; default HiFi2 / fp32 DEST / no approx
  (`default_compute_kernel_config()`)
- **Golden baseline**: 256 supported_pass, 710 xfail_expected, 72 invalid_skipped, 0 supported_fail, 0 xpass_drift,
  0 xfail_wrong_mode (`verifier_report.json`); all 5 LOOSE_CASES and 9 FEATURE_CASES pass

**Perf-1 contract (anchor).** The first perf-flagged LOOSE_CASE — A (1, 2304, 6144) bf16 × B (6144, 9216) bf16,
3 chunks, no bias, activation none, TILE, DRAM interleaved, HiFi2, `fp32_dest_acc_en=True`,
`math_approx_mode=True` — is entirely inside Phase 0 SUPPORTED (the second flagged case, M = 256, likewise). No
generality unlock is needed to reach it, so Refinements 1 and 2 are ordered by difficulty alone.

### [x] Refinement 1 — Fused epilogue completion: exact GELU, and bias with SwiGLU

**Goal**: add `"gelu"` to `SUPPORTED["activation"]` and delete the Phase 0 EXCLUSION
`{"bias": True, "activation": "swiglu"}`, both natively in the compute kernel on the accumulated block before the
pack (prompt rule: no second pass over the output, no host / ttnn post-processing):
- **gelu** (`fused_activation=(GELU, False)` / `UnaryWithParam(GELU, 0)`): accurate GELU
  (`GeluActivation<0>`, `gelu_tile_pack<false>`) in the `Activation` slot of `matmul_block<…, Out, …>` (no bias:
  the last K-block's pack) and of `add_bias_bcast_rows` (bias), init once at boot; on every K-walk the host can
  select — the helper walk, the raw K-walk with the streamed identity copy (`GM_NONE_RAW_WALK`, whose copy's
  pack must apply it), the one-K-block direct pack (`cb_interm = cb_output_tiles`), operand residency, R1e.
  (op_design.md, "TARGET values as regimes": phase addition, no blocking change.)
- **bias + swiglu**: the bias in B's (gate, up) column layout, read with B's own column map (the pair-unit
  permutation, or the bank stride under the partner exchange), added **in place** to `cb_partials`
  (`epilogue_bias_inplace`: `add_bias_bcast_rows` with `out_buf == partials_buf`, real row-group credit on the
  exact-one-block ring) before the swiglu chain; under the exchange each partner biases its own columns before
  exporting them (op_design.md, Block Operation Realization 5d, Inter-Tensix contracts).

Cells unlocked: every `activation=gelu` cell inside the current dtype / alignment SUPPORTED set (168 cartesian
xfails today, plus those that also need Refinement 2), the `bias=True × swiglu` cells (63 today, the fp32 ×
16-bit-DEST ones stay in the permanent EXCLUSION), and the translated `test_linear_split_swiglu[bias-*]`.

**Verifier notes**: no skill in the inventory covers epilogue fusion; work from op_design.md (API Mapping rows for
`GeluActivation<0>` and `add_bias_bcast_rows`, Block Operation Realization 5b / 5d). It goes first as the more
invasive of the two generality refinements (it touches compute, the reader's bias read for the swiglu column maps
and the exchange's export order; Refinement 2 only widens formats and a gate). The gelu and bias+swiglu paths are
compile-time branches: the epilogue-none walk of the perf-flagged shape must compile to the same program (no
device-ns regression on PERF FOCUS 1 / 2). The bias in the swiglu column layout makes `cb_bias_row` follow B's
column map, so the l1_ledger row and `_footprint` stay unchanged in size but its read path changes — update the
ledger's data-movement budget for the bias read under the exchange. Exact GELU via `erf` is the precision
reference; gate with `helpers.TOLERANCES` / `LOW_FIDELITY_TOLERANCES` as the suite does.

**Done when**: `"gelu"` is in `SUPPORTED["activation"]`, the `{bias: True, activation: swiglu}` EXCLUSION is
gone, every golden cell inside the new SUPPORTED passes (0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode),
the translated `test_linear_split_swiglu[bias-*]` pass, and the regime tests cover gelu and bias+swiglu on at
least R1a, R1b-bank (incl. the swiglu partner exchange) and R1e.

### [x] Refinement 2 — fp32 weights and K not tile-aligned

**Goal**: add `ttnn.float32` to `SUPPORTED["weight_dtype"]` and `"k_non_aligned"` to `SUPPORTED["alignment"]`.
- **fp32 B**: `cb_weight_tiles` page format = B's dtype (4 KB tiles; the L1 solve and `split_cost` already read
  `b_tile_bytes`), the bank-local stream's aligned-page == tile requirement holds for fp32, the matmul helper / raw
  K-walk own the unpacker reconfig. The bias tile format follows the bias tensor. `{weight_dtype: float32,
  fp32_dest_acc_en: False}` is already the permanent EXCLUSION. Confirm the solve keeps the fp32-B footprint
  inside L1 on every INPUTS / LOOSE / FEATURE shape (prompt rule: an OOM there is a correctness failure) and that
  `DEST16_BLOCK_K_MAX` / the raw walk's SrcA tf32 path stay within `(float32, True)` tolerances; if an fp32-output
  cell misses, `UnpackToDestFp32` on the partials reload is the lever.
- **k_non_aligned**: `tensor_k_tiles = ceil(K / 32)` is already the geometry; A's padding columns and B's padding
  rows are zero as `ttnn.from_torch` writes them, so the padded K tile is multiplied as is (prompt rule; the stock
  op does the same). Remove the gate and cover it in tests across regimes (one-K-block, ragged last K-block,
  R1b-bank).

Cells unlocked: the `weight_dtype=float32` cells (157 cartesian xfails today with fp32 DEST, plus those that also
need Refinement 1), the `alignment=k_non_aligned` cells (78 today), the translated
`test_linear_split_dtypes[fp32]` and `test_linear_split_variable_chunks[15-15-96-*]`.

**Implementation skill**: /numeric-formats-metal, /memory-layouts

**Verifier notes**: `/numeric-formats-metal` is the primary skill (fp32 B is a format widening on the existing
descriptor). `/memory-layouts` is attached **only for its non-aligned rule** (zero-padded last tile); no `layout`
value changes in this refinement. Run the cartesian across all activations after Refinement 1 lands, so the
`gelu × fp32 B` and `gelu × k_non_aligned` cells unlock here too. No new EXCLUSION is expected; any fp32-B cell that
fails on precision stays failing and is named, not excluded.

**Done when**: `ttnn.float32` ∈ `SUPPORTED["weight_dtype"]`, `"k_non_aligned"` ∈ `SUPPORTED["alignment"]`, the
golden suite has 0 supported_fail / 0 xpass_drift / 0 xfail_wrong_mode, and the only xfail_expected cells left are
the two permanent precision EXCLUSIONS (`SUPPORTED` == `TARGET`).

### [x] Refinement 3 — Speed up the perf-flagged profile (single-block QKV): balance and block shape

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags A (1, 2304, 6144) bf16 × B (6144, 9216) bf16, 3 chunks, no bias,
activation none, DRAM interleaved, HiFi2, `fp32_dest_acc_en=True`, `math_approx_mode=True` as the mandatory perf
target (`roofline_ns` 1 225 608 ns, stock 1 244 630 ns; the spec asks to aim below roofline, toward the 858 µs FPU
peak). Phase 0 runs it at **1105 µs** on the 110-core p300c as R1a over an 11 × 10 `rect_t` grid, 7 × 29 tiles per
core, but the L1 solve splits that region into **two 7 × 15 N-blocks** (1 × 3 subblocks, 20 K-blocks of 10): 210
padded tiles per core instead of 203 (ideal 188.5), and A crosses the row lines twice (`nb_n = 2`). The run is
compute-bound (split_cost's K-walk term 1.41 M cycles ≈ 1045 µs against 0.76 M for the busiest core's reads), so the
busiest core's padded tile-K count *is* the runtime. Levers (knob-turns on the planner's block surface; op_design.md
perf lamps L1 / L2; `ttnn/ttnn/operations/examples/master.md` `matmul_output_subblock`, `compute_block_size`):
keep the whole 7 × 29 region one block (shrink `block_k` / the operand ring depths instead of the output block —
the fp32 `cb_partials` of 7 × 29 is 831 KB), drop the column padding, and co-tune the subblock area against the
balance (8 × 28 @ 1 × 4 vs 7 × 29 @ 1 × 1 vs a 7 × 28 block plus a 7 × 1 strip). No SUPPORTED change.

**Done when**: measured device-ns on the flagged shape improves beyond noise (> 3 %) from 1105 µs, its
`LOW_FIDELITY_TOLERANCES[(bfloat16, True)]` gate still holds, the golden suite is green, and there is no
regression across the config-spanning guard set (one representative per regime R1 / R1a / R1b-bank / R1e ×
epilogue none / bias / swiglu × DRAM / L1 placement — including the other four LOOSE_CASES).
**Outcome**: 1105.9 → 1055.9 µs (−4.5 %, one fresh-cache profiled run each, same session), relRMS 0.0044, the LOOSE
gate holds. Two levers on the epilogue-none raw K-walk: the column clip (`CLIP_PADDED_COLUMNS`: compute walks only a
block's valid columns, a 1 × tail subblock — 203 tiles per core, not 210; alone −2.8 %) and the K head ramp on that walk
(`NONE_RAW_WALK_RAMP`; alone −1.8 %). The whole-region / subblock-area alternatives the lamp named lose: forced 7 × 29
one block at 1 × 1 / bk 3 1186.6 µs (L1 forces bk 3 with the 831 KB fp32 accumulator, and 1 × 1 costs ~10 %), 7 × 32
region at 1 × 4 (2 × 7 × 16, bk 9) 1173.0, one 7 × 32 block bk 2 1194.7; 1 × 3 and 1 × 4 run at the same ~35 cycles
per tile-K at HiFi2. Bottleneck now: the K-walk itself (compute-only ablation 1015 µs = 203 tiles × 192 K × 35.2 cycles)
plus ~41 µs of exposed data movement (DM-only 857 µs; depth-3 rings / split lines measured flat). Next: Refinement 5's
non-uniform split (188.5 tiles per core) is the remaining compute lever; `split_cost`'s `padded_work` still prices the
nominal blocks (not changed here to keep every other shape's choice fixed) — making it clip-aware is a cost-model
follow-on for the tournament rounds. Guard set (µs, before → after): QKV img 2048 949.4 → 938.2, prompt 256 289.3 →
286.0, QKV 2304 + GELU 1459.8 → 1423.8, 4096 × 1536 × 5120 367.0 → 368.3, 512 × 5120 × 3072 145.4 → 145.8, QKV 2304
swiglu 1103.3 → 1103.3 (bias / swiglu / R1e / R1b-bank walks are compile-time unchanged).

### [x] Refinement 4 — Speed up the second perf-flagged profile (prompt-stream QKV): weight streaming at the DRAM roofline

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags A (1, 256, 6144) bf16 × B (6144, 9216) bf16, 3 chunks, no bias, HiFi2,
fp32 DEST, DRAM interleaved as the second perf target (`roofline_ns` 262 827 ns at 90 % of 512 GB/s; stock 452 850
ns). Phase 0 runs it at **283.5 µs** as R1b-bank (110 cores, 8 × 3 tiles each, 14 K-blocks of 14, rings of depth 4,
3 rotating A injectors): 113 MB of B at ≈ 400 GB/s, ≈ 83 % of peak. The remaining ≈ 7 % is DRAM stream efficiency:
co-tune the stream depth / K-block (`ACT_STREAM_DEPTH`, `block_k`), keep more B bank-run reads in flight
(`trid_double_issue`), and consider splitting the B bank runs across both DM RISCs (`split_reader`) and the bank
start stagger (`bank_stagger`) — op_design.md lamp L3, `ttnn/ttnn/operations/examples/master.md`. `time_mod`
(the same regime at M = 1, 1436 µs against a 1409 µs roofline) belongs in this refinement's guard set and should
move with it. No SUPPORTED change.

**Verifier notes**: generality candidates are exhausted after Refinement 2, so the queue continues with perf
phases only; this is the second flagged shape (taken in order after Refinement 3's).

**Done when**: measured device-ns on the flagged shape improves beyond noise (> 3 %) from 283.5 µs toward
262.8 µs, its precision gate still holds, the golden suite is green, and there is no regression across the
config-spanning guard set (as Refinement 3's, `time_mod` included).
**Outcome**: prompt-stream QKV 291.7 → **256.2 µs** (−12 %; median of 5 runs before ≈ 290, of 3 after 256; below the
262.8 µs roofline), `time_mod` 1432 → **1300 µs** (−9 %, below its 1409 µs roofline), PCC 0.999994 / relRMS 0.0046
unchanged (placement only). The bottleneck was not stream depth but one slow DRAM bank: per-class B ablation showed
bank 0's cores (mean 254 µs vs 248–251) setting the wall, because banks 0 and 4 share an endpoint row and the
shared-row split by |x − home x| put bank 4 cores west of its home, whose NoC0 responses wrap east round the row
through bank 0's first links. Lever: `BANK_LOCAL_ROW_METRIC = "east"` (host-only: shared-row split, fill order and
run order by NoC0 eastward distance) — B-only floor 268 → 236 µs with all eight classes within 232–236 µs. Named
levers measured and parked: `ACT_STREAM_B_AHEAD` (trid double-issue of the B bank runs; implemented, default 1 =
byte-identical stream) lost under the old placement (289.7 → 301.9 / 339 µs at 2 / 3) and is flat-to-worse after it
(254.1 µs, time_mod 1325); `ACT_STREAM_DEPTH` 5 / 6 / 8 (249.9–253.6 µs) is inside this board's ±2–4 % run noise, kept
at 4. Guard set (manhattan → east, µs): mid 512×5120×3072 145.4 → 143.9, prompt bias+GELU 337.3 → 307.5, prompt
swiglu exchange 545.2 → 497.6, M = 128 bias 138.7 → 118.3; R1a / R1e shapes untouched (no bank split). Remaining:
~20 µs between the B-only floor (236) and the op (256) is compute / A-round coupling on a few late cores; next is a
`split_cost` re-price of the bank split (`BANK_LOCAL_DRAM_BYTES_PER_CYCLE` 330 → ~355 measured) — not done here to
keep every other shape's regime choice fixed — and `split_reader` (B on both DM RISCs), not built because the B
stream is now balanced at the bank rate rather than issue-bound.

### [x] Refinement 5 — Single-block QKV toward the FPU peak: a non-uniform region split

**Type**: perf

**Goal**: the same flagged shape as Refinement 3, after its knob-turns. Every built split gives each core an equal
`core_m × core_n` region, so 72 × 288 output tiles on 110 cores cannot get below 7 × 27 = 189 tiles per core
without padding or idle cores (Refinement 3's best uniform shape is 203). Reaching the 188.5-tile balance needs a
split whose regions differ per core (mixed 6- and 7-row regions over the 11 lines, or 26- / 27-column regions,
with the R1a line multicasts and the grid-uniform walk adapted to ragged lines), aimed at the FPU peak of 858 µs.
This is a ⭐⭐⭐ T3 restructure of the work split and line multicast (`mcast_topology`, `shared_input_reuse` in
`ttnn/ttnn/operations/examples/master.md`): one lever, one phase. No SUPPORTED change.

**Verifier notes**: run only after Refinement 3; if Refinement 3's measurements show the busiest core's tile count
no longer sets the runtime (e.g. the line multicast does), re-target this phase at that bottleneck on the same shape.

**Done when**: measured device-ns on the flagged shape improves beyond noise (> 3 %) over Refinement 3's result,
its precision gate still holds, every repeat stays bit-identical (`test_regression.py`), the golden suite is green,
and there is no regression across the config-spanning guard set.
**Outcome**: built the non-uniform split as a **fold** (`FOLD_SPLIT`): a 12 × 9 logical grid on 108 cores, an 11 × 9
rect_t plus the 12th M-band in the spare physical row. Every core gets 6 × 32 = 192 tiles, against ≥ 203 for any rectangle
split; regions are equal, so the walk and kernels are unchanged (host-only diff). The irregular B lines (row plus extra cell)
inject from the extra cell (`FOLD_EXTRA_CELL = "inject"`). Flagged shape (HiFi2, epilogue none): 1059.9 / 1059.3 / 1058.4 →
**1038.9 / 1037.1 / 1037.5 µs (−2.0 %)**, under the 3 % bar. The same shape with bias moves −6.4 % (1110.8 → 1039.7),
with swiglu −8.4 % (1104.3 → 1011.8), with GELU −5.4 % (1418.8 → 1342.0). The 512 × 5120 × 3072 bfp8-B swiglu HiFi4 call
moves −17 % (178.4 → 148.4). PCC 0.999994 / relRMS 0.0044, unchanged and bit-identical. Bottleneck now: compute only runs
965.7 µs (= 192/203 of the rectangle walk), data movement only 884.7. The remaining ~72 µs is the drain of the last 6 × 16
block, about 21 MB written by all cores at once. Its NoC0 share runs 80 µs on the top-left cores vs 32 µs on the rest, so
core ends range from 986 to 1037 µs. `TAIL_NC_PCT` 0 / 20 / 50 (vs 36) and smaller N-blocks (6 × 8, 6 × 12) all measured
worse. Next: a per-core tail NoC share for R1a (the bank split's `TAIL_POLICY`, by hop count) and an output order that
starts the last block's writes earlier. Not done here: the first needs the per-page bank-to-endpoint map extended to R1a's
interleaved output columns, and the second changes the walk. Measured and parked: "receive" (1043.0, extra B copy
serialized on the injector) and "self_read" (1100.1, +113 MB of DRAM B). The fold is gated to compute-bound splits
(`FOLD_MIN_WALK_RATIO` 1.5): on balanced splits it lost (512 × 5120 × 3072 fp32-A HiFi4 173 → 215 µs).
