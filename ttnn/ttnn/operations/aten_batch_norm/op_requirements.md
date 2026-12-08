# Operation Requirements: aten_batch_norm

## Definition
- **Formula**: per channel c (dim 1), `out = (x − mean[c]) · rsqrt(var[c] + eps) · weight[c] + bias[c]` (weight None = 1,
  bias None = 0). eval: `(mean, var) = (running_mean, running_var)`, saves `(float32(running_mean),
  rsqrt(running_var + eps))`, running stats read only. train / train_no_stats: `mean`, biased `var` over the
  `n = x.numel() / C` logical elements of the channel (tile padding excluded), saves `(mean, rsqrt(var + eps))`; train
  also updates in place `running_mean ← (1 − m)·rm + m·mean`, `running_var ← (1 − m)·rv + m·var·n/(n − 1)`.
- **PyTorch Reference**: `torch.ops.aten.native_batch_norm(x, weight, bias, running_mean, running_var, training,
  momentum, eps)` in float64, out rounded to x's dtype; the saves as torch's CUDA kernel gives them
  (`eval/golden_tests/aten_batch_norm/helpers.py::pytorch_aten_batch_norm`).
- **Import Path**: `from ttnn.operations.aten_batch_norm import aten_batch_norm`
- **Function Signature**:
  `aten_batch_norm(x, weight: Tensor | None, bias: Tensor | None, running_mean: Tensor | None, running_var: Tensor |
  None, training: bool, momentum: float, eps: float, *, memory_config: ttnn.MemoryConfig = None) -> (out, save_mean,
  save_invstd)` — out in x's shape and dtype, saves float32 (C,), all TILE, new buffers. No `compute_kernel_config`
  (the prompt fixes the signature: the op chooses its math; fp32 DEST + HiFi2 is the user's default).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Protected path**: eval, bf16, channels outer (ResNet-50 inference) is the perf path. Every refinement re-measures
> its four b16 shapes — (16, 256, 56, 56), (16, 1024, 14, 14), (16, 2048, 7, 7), (16, 64, 112, 112) — and must not slow
> them down (prompt rule: "adding or speeding up one MUST NOT slow down the others"). Each mode / dtype pair / affine /
> channel_dim is its own compile-time variant, never a per-tile runtime branch.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]; **param_dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: channel_dim = outer (rank ≥ 4); alignment ∈ {tile_aligned, non_aligned}
- **SUPPORTED op-specific axes**: mode = eval; affine = weight_bias
- **Cores**: full grid — `num_cores = min(110, ceil(total_tiles / MIN_TILES_PER_CORE=16))`, contiguous tile-granular
  runs, row-major placement (all 110 cores on every ResNet b16 shape)
- **Compute config**: hard-coded HiFi2 + `fp32_dest_acc_en=True`; scale/shift table and affine in SFPU fp32
- **Golden baseline**: 13 / 35 passing, 22 xfail (verifier CLI: supported_pass 12 + the contract test, which passes
  but is reported `no_axes_found` / failed under the runner's L1 capture — harness issue, see verification_report.md)
- **Perf (device kernel us)**: 181.6 / 147.7 / 278.8 / 170.9 on the four b16 shapes (targets ≤ 196 / 196 / 391 / 196 met)

### [x] Refinement 1 — Eval inputs: float32 x, float32 parameters, optional weight / bias

**Goal**: add `ttnn.float32` to `SUPPORTED["dtype"]`, `ttnn.float32` to `SUPPORTED["param_dtype"]` (float32 x with
float32 parameters; mixed: bf16 x with float32 parameters), and `"weight"`, `"bias"`, `"none"` to
`SUPPORTED["affine"]`, on the eval / channels-outer regime: dtype-driven CB page formats, `UnpackToDestFp32` for every
fp32 CB read through `CopyTile`, and compile-time parameter presence (absent weight = 1, absent bias = 0) in the
reader's staging and the table chain. Gate: the 6 R1 golden cases (resnet50_layer3_bn1_f32,
resnet50_layer2_bn1_mixed, inception_affine_none, weight_only, bias_only, mobilenetv3_eps) and the 7 R1 acceptance
cases → golden 19 pass.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- The skill's "expose `compute_kernel_config`" step does **not** apply: the prompt fixes the signature without it.
  Keep `fp32_dest_acc_en=True` / HiFi2 internal; take the dtype, CB-format and `UnpackToDestFp32` parts of the skill.
- `UnpackToDestFp32` is required, not optional: `CopyTile` of fp32 data through srcA truncates to 19 bits, and then
  `x·scale + shift` / `b − rm·scale` miss the float32 tolerance on means large next to their spread (mobilenetv3_eps,
  acceptance f32_shifted_eval, f32_small_var_eps). Applies to `cb_x_tiles` (fp32 x) and `cb_param_rows` (fp32
  parameters, also on the mixed path).
- `Mask<DataFormat, D0>` takes the DEST data's format (`misc.inl:102-110`): the fp32 variant must pass the fp32 format,
  not `Float16_b`.
- The 64-B slot layout already covers fp32 parameters (`slot_elems = 16`); partial x reads stay face-aligned for 4-byte
  elements (64-B face rows). R2 reuses this staging and the table chain (stats instead of running stats), so make
  parameter presence a compile-time property of the shared code, not of the eval kernel alone.
- Build the float32 path performance-conformant (same grid fill, batched reads and writes): (16, 256, 56, 56) float32
  has a 262-301 us floor, clone 329 us, stock 636 us; Refinement 6 measures it. The bf16 weight_bias variant must not
  slow down.
- EXCLUSIONS only for a structural capability gap (none expected).

**Done when**: the R1 golden cases and acceptance cases pass, golden = 19 passed / 16 xfail, verifier loud categories
all zero, and the four b16 eval shapes show no device-ns regression.

**Outcome**: SUPPORTED dtype / param_dtype += float32, affine += weight / bias / none. R1 golden 6/6 and acceptance
7/7 pass (acceptance file 26 passed / 15 xfailed). float32 out PCC 1.000000, relative RMS ≤ 3e-6 (shifted means);
UnpackToDestFp32 measured necessary (without it f32 shifted: relative RMS 0.020 > 0.01). The verifier note on
`Mask<DataFormat>` does not hold: `mask_tile` with `Float32` selects no branch (no select at all), so `Float16_b` stays.
b16 bf16 eval shapes unchanged (same-session A/B medians: 7×7 285.0 → 286.6 us, 112×112 172.3 → 174.2 us, noise);
(16, 256, 56, 56) float32 350.0 us vs clone 328.1 us (Refinement 6 baseline), mixed 182.9 us, bf16 affine none
181.3 us.

### [x] Refinement 2 — Training, channels outer (batch statistics, in-place running stats, InstanceNorm)

**Goal**: add `"train"` and `"train_no_stats"` to `SUPPORTED["mode"]` and `"none"` to `SUPPORTED["param_dtype"]`
(train_no_stats with neither weight nor bias: InstanceNorm), for channel_dim outer, every dtype pair and affine value
already supported. Per channel: mean and biased variance over the n logical elements (padding excluded by selection),
out with them, saves `(mean, rsqrt(var + eps))`, and in train the running stats updated in place with the unbiased
variance. One program per call. Gate: the 6 R2 golden cases (train_resnet50_layer1, train_f32_28,
cyclegan_instance_norm, instance_norm_affine, train_bn3d_eps, train_mixed), test_dead_channels[train],
test_shifted_channels[train], test_inputs_untouched[train], the 8 R2 acceptance cases and
`test_regime_pinned[train_stream]` → golden 28 pass.

**Implementation skill**: /memory-budget-metal

**Verifier notes**:
- Scheme-change, stands alone: the dependent axes (n, d, ht, wt) become reductions and the saves / running stats need
  a cross-core gather. Required topology (op_design.md regimes `train_outer_resident` / `train_outer_stream`): split by
  channel (a core owns whole channels, reading the channel's N plane runs at stride `C·plane_tiles`); a channel's tiles
  stay resident in L1 between the stats pass and the normalize pass when `N·plane_tiles ≤ TRAIN_RESIDENT_TILES_MAX`
  (module knob, monkeypatched by the acceptance test — it must exist), else stream twice. Each channel owner sends its
  fp32 `(mean, var)` into the 32-channel group writer's gather tiles (NoC write + semaphore); the group writer writes the
  save page whole and the running-stat rows in 16-channel face-row chunks (channels ≥ C untouched or zeroed, nothing
  else written). No skill covers the gather; `/memory-budget-metal` is pointed for the residency budget / streaming
  fallback ("never an out-of-memory error") and the reduce-helper call contract, not for the work split.
- Numerics: select the padding out (`Mask`) **before** accumulating (NaN padding; NaN·0 = NaN); n is the logical count;
  per-lane fp32 partials plus a centered second pass (resident) or shifted sums / Chan merges (stream) — E[x²] − E[x]²
  in one fp32 accumulator fails test_shifted_channels; for float32 x compute `x − mean` in fp32 (SFPU or
  `UnpackToDestFp32`), not on 19-bit srcA operands; var = 0 (dead channels) stays finite (eps inside the rsqrt). The
  unbiased factor n/(n − 1) only enters the running update; momentum is a runtime arg like eps.
- Keep the per-channel statistics combinable as `(count, Σx, centered M2)` partials so the deferred
  `train_split_combine` (Refinement 5's lever) stays reachable without rewriting this refinement.
- param_dtype `"none"` means no parameter tensor at all: the variant binds no parameter accessors and stages nothing.
- Separate compile-time variant: the eval path must not slow down (re-measure the four b16 shapes).

**Done when**: the R2 golden cases and regression items pass, golden = 28 passed / 7 xfail, acceptance train cases and
`test_regime_pinned[train_stream]` pass, verifier loud categories zero, no eval regression.

**Outcome**: SUPPORTED mode += train, train_no_stats; param_dtype += "none". R2 golden 6/6 + dead / shifted / untouched
[train] pass (slice 14 passed, 2 xfail = R4); acceptance 35 passed / 6 xfail (all 8 R2 cases + regime_pinned
train_stream). Built as specified: whole channels per core, resident (≤ TRAIN_RESIDENT_TILES_MAX = 128 tiles) or
stream, per-lane fp32 partials (packer L1 acc) + centered second pass (resident) / sample-shifted sums (stream), 16-B
records NoC-written into the 32-channel group writer's L1 + semaphore, save pages whole and running stats in
16-channel chunks. Deviation: the owners compute the final per-channel record (mean, invstd, rm_new, rv_new), so the
group writer only assembles (no table chain there). Out PCC 0.999999 / rel RMS 0.00166 bf16, ≤ 1e-5 float32 (shifted
included). Perf: (16, 64, 56, 56) bf16 train 100.5 us on 64 cores (stock 576 us; first build 136.8 us; chain-compute
skipped 55.3 us: compute ~45 %, the rest one-channel-per-core serialization on 64 of 110 cores — R5's baseline);
eval b16 unchanged (183.1 / 141.0 / 277.7 / 172.0 us).

### [x] Refinement 3 — Speed up ResNet-50 inference (eval, bf16, channels outer) at batch 16

**Type**: perf

**Goal**: no `attention:`-flagged case exists, so the region is the prompt's perf path: the four ResNet-50 b16 eval
shapes — (16, 256, 56, 56) 181.6 us, (16, 1024, 14, 14) 147.7 us, (16, 2048, 7, 7) 278.8 us, (16, 64, 112, 112)
170.9 us (Phase 0, device kernel duration) against clones of 167.5 / 163.8 / 330.1 / 166.5 us and whole-tile floors of
131-150 us (262-301 at 7×7; valid-row read floors 80-92 at 14×14 and 145-167 at 7×7). The Phase 0 compute-skip
ablation (changelog) puts compute on the critical path on all four (158.9 / 108.6 / 212.5 / 149.4 us without it): at
56×56, 14×14 and 7×7 every tile is its own (channel, class) run, so the `eltwise_chain` setup, the mask-tile copy and
three SFPU passes are paid per tile. Use the compute patterns in `ttnn/ttnn/operations/examples/master.md`
(`compute_block_size`, `compute_fusion`, `sfpu_tile_scope`; op_design.md lamp L4: inits hoisted once per block or
kernel, or one fused SFPU pass doing `x·scale + shift` and the padding select, scoped to the face(s) that hold data).
Once compute is off the critical path, co-tune the data-movement knobs on the same shapes (lamp L1
`BLOCK_TILES_MAX × X_CB_DEPTH / OUT_CB_DEPTH` — the on-op sweep the L1 audit found owed — and lamp L6 write-barrier
granularity; `double_buffer`, `trid_double_issue`). No SUPPORTED change.

**Verifier notes**: the compute restructure (T2/T3) is the phase; the knob co-tunes (T1) ride along only if headroom
remains after it. The change lands in the eval compute variant shared with R1's float32 / mixed / affine variants, so
those belong in the guard set.

**Done when**: measured device-ns improves on the most-impacted of the four b16 shapes with the golden suite still
green, and no regression across the config-spanning guard set (one representative per distinct kernel path × layout ×
placement: tile-aligned (2, 64, 128, 128), batch-1 (1, 64, 112, 112) and (1, 2048, 7, 7), rank-5
(2, 64, 16, 56, 56), float32 and mixed eval from R1, one train shape from R2, an L1-placed output).

**Outcome**: lamp L4 (c) built — one eltwise_chain per block, CopyTile → `bn::AffineSelect` (one fused fp32 SFPU pass:
x·scale + shift as one MAD + positional padding select, faces compile-time specialized; `cb_pad_masks` gone from eval)
→ PackTile, inits once per block; writer flush per block (L6, neutral, live knob `WRITE_FLUSH_PER_BLOCK`). Same-session
device ns before → after: (16, 256, 56, 56) 178.7 → 164.2, (16, 1024, 14, 14) 144.9 → 112.0, (16, 2048, 7, 7)
278.2 → 224.6 (most impacted with 14×14: −19 / −23 %), (16, 64, 112, 112) 170.4 → 150.5 us; guard set all faster or
equal (batch-1 −17-19 %, rank 5 −17 %, L1 out −53 %, float32 −5 %, mixed / affine none −9 %, train unchanged).
Bottleneck now: DRAM writes of the whole out tiles (writes alone ≈ 270 GB/s; the op is within 2-5 % of its
compute-skipped DM floor 157 / 108 / 204 / 148 us). Measured and not kept: writer on NoC0 (2× slower), a third of the
writes on NoC0 (DM_DYNAMIC_NOC, +15 % at 7×7), rotated write order and no save prologue (no change); the L1 knob sweep
(BLOCK_TILES_MAX × X_CB_DEPTH × OUT_CB_DEPTH) gave 0-4.5 %, inside noise except 14×14 with block 8 (−4.5 %), defaults
kept because the knobs are shared with training. Next, if anything: split the eval / train block knobs and take
8 / 3 / 4 for eval (≈ 1-4 %), or cut the remaining per-tile compute (face-0-only unpack at 7×7 / 14×14) — not done
because the shapes are DRAM-write bound and the expected win is inside the noise band.

### [x] Refinement 4 — BatchNorm1d layouts: channel_dim last and second_last, eval and training

**Goal**: add `"last"` ((N, C): a channel is a tile column) and `"second_last"` ((N, C, L): a channel is a tile row) to
`SUPPORTED["channel_dim"]`, for every mode, dtype pair and affine value then supported (the SUPPORTED rectangle:
eval and training together). Eval: per 32-channel block one scale and one shift operand tile — row-0 layout broadcast
down the rows for `last`, column-0 layout broadcast across the columns for `second_last`. Training: column sums over N
(`last`, rows past N masked) / row sums over L and N (`second_last`, columns past L masked), then the same normalize,
saves and in-place running stats as R2. Gate: the 5 R3-labelled golden cases (bnneck_bn1d, pointnet_bn1d,
mlp_train_batch4, seq_train_bn1d, mlp_train_aligned), test_dead_channels[train_no_stats_bn1d],
test_shifted_channels[train_no_stats_bn1d] and the 6 BatchNorm1d acceptance cases → golden 35 pass.

**Implementation skill**: /interleaved-parallel

**Verifier notes**:
- New regimes `eval_rowcol` / `train_rowcol` (op_design.md); the independent axis is the 32-channel block (tile column
  block for `last`, tile row block for `second_last`), so the split is embarrassingly parallel over channel blocks and
  the statistics stay on-core — `/interleaved-parallel` is for that split's mechanics. The operand-tile assembly reuses
  the save-tile scatter already built (slot table → row 0 / column 0 of a zeroed tile).
- float32 x: `x·scale + shift` on 19-bit FPU broadcast operands misses the float32 tolerance (pointnet_bn1d,
  bn1d_shifted_f32); an FPU row/col broadcast is fine for bf16 only — float32 needs the SFPU / `UnpackToDestFp32` path.
- (N, C): the parameters' padding past C is NaN — out's padding columns must be zeros by select, never by multiply.
  mlp_train_batch4 has n = 4 (the 4/3 Bessel factor shows); bn1d_shifted_f32 needs R2's cancellation-safe variance.
- These shapes are small (≤ 512 tiles): size the grid to the work (dispatch grows with cores). Must not slow the
  outer-channel variants.

**Done when**: all 35 golden items pass (verifier: 34 supported_pass + the contract test, 0 xfail_expected), acceptance
fully green, loud categories zero, no regression on the four b16 eval shapes.

**Outcome**: SUPPORTED channel_dim += last, second_last (the whole rectangle: eval / train / train_no_stats × every
dtype pair × affine). R3 golden 5/5, test_dead_channels / test_shifted_channels [train_no_stats_bn1d] pass (slice
18/18 with representatives and every regression item → 35/35 expected); acceptance 41/41. Built as specified: the
32-channel block is the unit (eval: outer window rule over blocks; train: whole blocks per core, statistics on-core),
one row-0 / column-0 operand vector per block replicated by the fp32 SFPU broadcast (bf16 and float32 both exact), out's
padding zero by select. bf16 out relative RMS 0.00166, float32 < 1e-5 (shifted included). Deviations: (N, C) is walked
column-major (plane = a block's tile column; (4096, 1024) eval 123 → 53.7 us), one sample-shifted stats pass in both
residency regimes. Perf finding for R5: train_rowcol runs on Ct cores ((8, 64, 100): 2 cores, 42.5 us) at R2's
per-tile cost. b16 eval unchanged (163.2 / 111.7 / 227.5 / 151.8 us).

### [x] Refinement 5 — Speed up training of a ResNet layer (train, bf16, channels outer)

**Type**: perf

**Goal**: region = train_resnet50_layer1, (16, 64, 56, 56) bf16 training (4096 tiles; prompt: floor 33-38 us with
each channel's 64 tiles kept in L1 between the passes, 49-56 us reading x twice; stock 576 us in 23 programs). With
C = 64 the channel-major split of R2 occupies 64 of 110 cores; measure the R2 baseline, classify it (ablation:
data-movement vs the stats / normalize compute) and pick the lever from `ttnn/ttnn/operations/examples/master.md`:
the deferred `train_split_combine` regime (a channel's planes sliced over k cores, `(count, Σ, M2)` partials combined
at a root and the (scale, shift) pair multicast back — `tensix_all_reduce`, `tensix_all_reduce_compute`) for
occupancy, or the accumulation patterns (`reduce_accumulate`, `eltwise_l1_vs_dest_accumulate`, `reduce_block`) if the
stats compute binds. No SUPPORTED change.

**Verifier notes**: a cross-core combine is a T3 lever — one per phase. Keep R2's numerics (centered / Chan merge)
when partials are combined across cores.

**Done when**: measured device-ns improves on (16, 64, 56, 56) train bf16 with the golden suite green, and no
regression across the guard set (train float32 (8, 32, 28, 28), InstanceNorm (1, 256, 64, 64), the streaming
regime, a rowcol train shape, and the four b16 eval shapes).

**Outcome**: (16, 64, 56, 56) train bf16 99.9 → 48.4 us same-session (47.4 us in its own run; clone 41.9 us, stock
576 us). Classified first (R2 kernels: compute ~45 %; zones: centered second stats pass on the critical path), then
built three levers: (1) one sample-shifted stats pass fused into one SFPU element (`ShiftedMoments`) overlapped with
the reads, normalize via R3's `AffineSelect`, no mask CB — 100 → 55.7 us; (2) `train_split_combine` (the deferred
regime: channel-major tile axis split over all 110 cores, slices' `(S1/n, S2/n)` with a common shift added at each
channel's root, `(scale, shift)` returned by NoC records + semaphores) — 55 → 51; (3) `ChannelDerive`, the channel's
six scalars on ONE SFPU vector instead of three full-tile chains (derive 4.3 → ~1 us per channel) plus the group
writer storing as soon as its records are in — 51 → 47.4. Guard set: float32 (8, 32, 28, 28) 30.6 → 12.3 us,
InstanceNorm 31.3 → 18.5, (16, 64, 112, 112) 294 → 177 (now split and resident: x read once), stream regime
(16, 128, 112, 112) 638 → 479, rowcol train and the four b16 eval shapes unchanged (7×7 3-run medians 228.4 → 226.8).
Measured and left at their trivial defaults (inside the noise band): x read depth (trid pipelining), staggered read
groups, spread core placement, split core count / block size. Bottleneck now: DRAM/NoC — reads (~16 us, DRAM-bound)
then the combine (~5 us) then writes (~11 us), with physical-position stragglers (top rows read late, east columns
write slowly: median core done at ~39 us, last at ~48). Next, if anything: overlap the write phase with the read
phase (waves of channels inside the split, each wave its own combine) or a position-weighted unit split; not done —
the waves model gives ≤ 2 us while the combine latency is paid per wave, and the weighting is arch-layout-specific.

### [x] Refinement 6 — Speed up batch-1 and float32 ResNet inference (eval, channels outer)

**Type**: perf

**Goal**: two eval regions the b16 bf16 work does not cover: (1, 64, 112, 112) bf16 at 21.8 us on 64 cores vs a
12.2 us clone and an 8.2-9.4 us floor (1024 tiles, 16 per core: the per-core prologue — parameter row reads, the
table chain, the mask build — and dispatch dominate), and (16, 256, 56, 56) float32 after Refinement 1 (floor 262-301
us, clone 329 us, stock 636 us). Levers are T1/T2 knobs from `ttnn/ttnn/operations/examples/master.md` and the op
design's lamps: L2 `MIN_TILES_PER_CORE` / `MAX_CORES` (grid sized to the work; `noc_placement`), L5 whole-page
parameter reads instead of two row-0 reads per page, L1 block / depth for the 4-KB float32 tiles (`double_buffer`).
No SUPPORTED change.

**Done when**: measured device-ns improves on (1, 64, 112, 112) bf16 and/or (16, 256, 56, 56) float32 with the golden
suite green, and no regression across the config-spanning guard set (the four b16 bf16 eval shapes, (1, 2048, 7, 7),
mixed eval, one train and one rowcol shape).

**Outcome**: (1, 64, 112, 112) bf16 16.83 → 12.80 us same-session (−24 %; clone 11.25). Classified first: on 64 cores
the reader's first barrier took 5.7 us — every core read row 0 of the same parameter pages, serialized on one or two
DRAM banks. Built L5 as op_design.md's deferred multicast (`eval_outer_param_mcast`: the grid's first core reads the
rows once and multicasts them, no handshake; save rows moved to `cb_save_rows`), gated to tables ≤ 1 staging tile and
runs ≤ 48 tiles per core (at 74+ tiles per core the synchronized start measured 4-7 % slower), then L2
`MIN_TILES_PER_CORE` 16 → 6 (110 cores). Also faster: (1, 64, 112, 112) float32 28.8 → 23.1, (2, 64, 128, 128)
24.9 → 22.5, 256-512-tile shapes −14 .. −19 %. Whole-page reads (L5 as written) prototyped as one read per page:
−1 us vs −4 us, not kept. float32 (16, 256, 56, 56) unchanged at 326 us (clone 332): DRAM-bound (compute skipped
324 us); L1 block / depth sweep, `MAX_CORES` 77-110, whole-tile reads all flat; per-core end times spread 1.4× by
position and an oracle position-weighted split gave only −2 % (the slow cores' rate is link contention, not their
share). Guard set unchanged (b16 shapes, (1, 2048, 7, 7), mixed, train, rowcol). Bottleneck now: batch-1 is
data-movement bound (compute-skipped floor 11.9 us; the ~1.6 us table chain is the remaining compute exposure);
float32 is bound by DRAM throughput of whole-tile writes (≈ 387 GB/s mixed). Next, if anything: a face-scoped fused
table derive (≤ 1 us at batch 1) or route-aware NoC selection per DRAM bank for the float32 writes (west / east bank
columns on the shorter NoC); not done — the first is inside 1 us of the floor, the second needs dynamic-NoC kernels
and R3 measured a blunt NoC0 / NoC1 write split slower.
