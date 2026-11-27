# Operation Requirements: g1_minimal_matmul

## Definition
- **Formula**: `out = act(A @ B + bias)`. Every leading dim of A folds into M; each leading slice is tile-padded on
  its own. `A` may be `[prefix, suffix]`, read as one A along K with a padded-K seam (`B[-2] == pad32(K_p) + pad32(K_s)`).
  act ∈ identity | silu `y·σ(y)` | exact (erf) gelu | swiglu: `out[..., 32j+c] = silu(Y[..., 64j+c]) · Y[..., 64j+32+c]`.
  The bias is added first, then the activation; with swiglu it goes into both tiles of each (gate, up) pair.
- **PyTorch Reference**:
  ```python
  def ref(a, b, bias=None, act="none"):   # a: (..., M, K) or [prefix, suffix]; b: (..., K, N), leading dims 1
      if isinstance(a, (list, tuple)):
          pad = lambda t: torch.nn.functional.pad(t, (0, -(-t.shape[-1] // 32) * 32 - t.shape[-1]))
          a = torch.cat([pad(a[0]), pad(a[1])], dim=-1)
      y = a.float() @ b.reshape(b.shape[-2:]).float()
      if bias is not None:
          y = y + bias.reshape(-1).float()
      if act == "silu":   return torch.nn.functional.silu(y)
      if act == "gelu":   return torch.nn.functional.gelu(y)            # exact (erf)
      if act == "swiglu":
          g = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
          return (torch.nn.functional.silu(g[..., 0, :]) * g[..., 1, :]).reshape(*y.shape[:-1], -1)
      return y
  ```
- **Import Path**: `from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul`
- **Function Signature**:
  `g1_minimal_matmul(input_tensor, weight_tensor, bias_tensor=None, *, fused_activation=None, config=None,
  memory_config=None, dtype=None, compute_kernel_config: ttnn.ComputeConfigDescriptor = None, fuse_swiglu=False)
  -> ttnn.Tensor` (stock `ttnn.experimental.minimal_matmul`'s signature; `config` is never read).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED weight_dtype**: [bfloat16, bfloat8_b, bfloat4_b]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED fp32_dest_acc_en**: [True]
- **SUPPORTED bias**: ["none", "bias"] (verifier claimed `"bias"` on golden evidence; `{bias, swiglu}` is an EXCLUSION)
- **SUPPORTED activation**: ["none", "swiglu"]
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, m_non_aligned, k_non_aligned, n_non_aligned}
  (the verifier claimed k / n on golden evidence); a_input ∈ {tensor, concat_k}; a_batch ∈ {single, folded}
- **EXCLUSIONS**: `{dtype: float32, fp32_dest_acc_en: False}` (permanent, precision convention);
  `{bias: "bias", activation: "swiglu"}` (Refinement 1 removes it)
- **Cores**: full grid; the regime (R1 / R1a fixed or split lines / R1b / R1b-bank / R1e) and its split come from
  `choose_split()` over `device.compute_with_storage_grid_size()`
- **Compute config**: caller's `ComputeConfigDescriptor` honoured (fidelity, approx, dst_full_sync); default HiFi2 /
  fp32 DEST / approx off via `default_compute_kernel_config()`
- **Golden baseline**: 224 supported_pass, 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode, 2234 xfail_expected,
  64 invalid_skipped (per `verifier_report_summary.json`). Every LOOSE_CASE (36 / 36) passes.

### [x] Refinement 1 — Fused epilogue completeness: silu, gelu, and bias with every activation

**Goal**: add `"silu"` and `"gelu"` (exact erf GELU, param 0 / False) to `SUPPORTED["activation"]` and delete the
`{"bias": "bias", "activation": "swiglu"}` EXCLUSION, so that every `bias × activation` cell runs as **one** fused
epilogue pass that packs the output tile (op_design.md, Block Operation Realization #3a / #3b / #3c). This means:
- the helper walk with `matmul_block<…, Activation = SiluActivation | GeluActivation<0>>`;
- `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation>`;
- the swiglu chain with `BinaryFpu<Add, …, BroadcastDim::Row>` for the gate and up bias halves, ahead of `SwiGluMul`;
- a kernel-local exact unary element (`silu_tile`, `gelu_tile<false>`) on the raw-K-walk drain.

Every built regime has to carry it: R1 (with residency), R1a fixed / prefetch / split lines (head ramp), R1b,
R1b-bank including its swiglu partner exchange (bias + swiglu on the `cb_xchg` path), and R1e (bias row riding B's
tail). The `ACTIVATIONS` codes 1 / 2 the descriptor already reserves are the CT encoding; the `static_assert`s in the
compute and reader kernels that refuse silu / gelu / swiglu + bias go away.

**Verifier notes**:
- Unlock class: a phase addition, with no blocking change (op_design.md "TARGET axis values as regimes"). The block knobs, CBs and split are unchanged. Only `use_partials` (already true under any epilogue) and the epilogue body change.
- Hardest generality item, so it goes first. Refinement 2 widens dtypes over the epilogue code this refinement writes; doing them in the other order would mean re-touching every epilogue path.
- No inventory skill covers fused epilogues; the realization table in op_design.md is the spec.
- Mechanism cap (op_design.md): the chain's `Gelu<>` calls the **fast** `gelu_tile()`. Use `GeluActivation<0>` or a `gelu_tile<false>` element, or GELU fails the golden PCC silently.
- Keep the raw K-walk (`kw::matmul_accumulate_interm`) and `SwiGluMul` on every path where they run today. They are measured perf (op_design.md Raw-API entries); do not fall back to the helper walk to make room for the activation.
- **L1 ledger fold-in.** `cb_xchg` is allocated at a whole block (position-addressed) while its live set is the partner's half block under `BANK_LOCAL_SWIGLU_XCHG_SPLIT` (l1_ledger.md). This refinement reworks that exchange for bias anyway. Shrink the CB to the live rows (row-offset the writer's send address and the chain's Strided base), or record why not in the ledger.
- Perf guard: the identity and swiglu LOOSE_CASES (no bias, no unary) must not regress, since their CT path is unchanged. The VAE bias cases (LOOSE 34 / 35) are the bias representatives.

**Done when**: every golden `test_op` cell with `activation ∈ {silu, gelu}` or `bias = "bias", activation = "swiglu"` whose other axes are SUPPORTED passes. The translated `test_linear_swiglu[*-bias-*]` pass. `verify_supported` shows 0 loud categories. No device-ns regression on the identity / swiglu guard set (one LOOSE case per regime: R1a 4096×1536×5120, R1b-bank 512×5120×8704, swiglu FLUX FF1 256×6144×18432, segments 2048×12288×6144, R1e 16384×512×256 bias).

**Outcome**: landed. SUPPORTED["activation"] gained silu / gelu and the `{bias, swiglu}` EXCLUSION is gone. Golden: 132 / 132 supported target cells pass (the 44 xfails are `weight_dtype=float32`, Refinement 2; the 4 skips are INVALID). The 12 translated `test_linear_swiglu` pass, and 57 / 57 prior-passing bias / swiglu cells still pass. Guard (µs, before → after): 0 174.9 → 174.7, 1 226.6 → 225.9, 22 524.7 → 517.0 (HEAD re-measured on this box), 27 1189.5 → 1190.3, 34 4.9 → 5.0, 35 71.9 → 72.8, all within noise. `cb_xchg` is shrunk to the live rows. The L1 solve still prices it at the whole block, because pricing the live rows widened FF1's block_k 8 → 9 and cost +3.4 % (l1_ledger.md).

### [x] Refinement 2 — Numerical configurability: A dtypes, fp32 weights, 16-bit DEST

**Goal**: add `ttnn.bfloat8_b`, `ttnn.bfloat4_b` and `ttnn.float32` to `SUPPORTED["dtype"]`, `ttnn.float32` to
`SUPPORTED["weight_dtype"]`, and `False` to `SUPPORTED["fp32_dest_acc_en"]`, across every epilogue Refinement 1 built.
Concretely: `cb_act_tiles` (and the A staging / stream paths) take A's format; the L1 solve prices fp32's 4 KB tiles;
`cb_partials` / `cb_xchg` switch to Float16_b under 16-bit DEST, with `dest_limit = 8` and
`block_k ≤ DEST16_BLOCK_K_MAX` (the host knobs already exist). The `SwiGluMul` grade and the default output dtype
follow A. Cells that fail out of the box with a structural cause go to `EXCLUSIONS`, never to their own refinement.
The permanent `{float32, fp32_dest_acc_en=False}` EXCLUSION stays.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- Every value here is a knob-turn (op_design.md TARGET table): CB formats and tile bytes come from the tensors, and the DEST width sets `dest_limit` / `block_k_cap`. No new topology.
- It comes after Refinement 1 so that each new dtype is wired once through the finished epilogue set.
- 16-bit DEST changes the solve. `block_k ≤ 8` means more K-blocks, and the R1a / R1b multicast gates (`MCAST_MIN_KBLOCK_BYTES`, `ACT_STREAM_MIN_KBLOCK_BYTES`) can flip regimes. fp32 A or B doubles the operand rings. The new paths must still fill the grid and keep both dataflow halves batched (performance conformance), so check `plan()` for a 16-bit-DEST and an fp32-A shape against their fp32-DEST / bf16 twins.
- Raw K-walk carve-out: `kwalk_expressible` sends `sb_h > sb_w > 1` under 16-bit DEST to the helper walk. That fallback is legitimate, but it must not leave cells unrunnable.
- **L1 ledger fold-in.** `_footprint()` prices `cb_weight_tiles` at `depth_weight` (2) even under R1e, where one slot is allocated. With fp32 B that over-price doubles. Price R1e's one-slot B in the solve while touching the tile-byte pricing.
- Targets beyond the cartesian: FEATURE `out_bfp8` (swiglu, 16-bit DEST, bfp8 output); translated `test_linear_dtypes`, `test_linear_dtype_compute_config`, `test_linear_swiglu_bf16_dest`.

**Done when**: every golden cell whose new axis values are now SUPPORTED passes, or sits in `EXCLUSIONS` with a stated structural reason. `OOM` and `numerical-precision` failures are never excluded; they stay failing and get a follow-up `Refinement 2b`. FEATURE `out_bfp8` passes, and `verify_supported` shows 0 loud categories. Phase 0 cells don't regress: no device-ns regression on the guard set named in Refinement 1.

**Outcome**: landed with no new EXCLUSION. `SUPPORTED` dtype now has bf16 / bfp8 / bfp4 / fp32, weight_dtype adds
fp32, and fp32_dest_acc_en adds False. The CB formats, tile pricing and the DEST16 knobs were already
format-generic.

One precision near-miss was fixed rather than excluded: bf8b 512³ at 16-bit DEST measured 0.0221 against a 0.02
limit. `matmul_block<Out>`'s last-K-block partials reload had voided the `DEST16_BLOCK_K_MAX` cap. The fix,
`DEST16_NO_RELOAD`, folds every K-block in L1 and gives 0.0176. It is 16-bit DEST only and also −6 % on Qwen gate_up
at 16-bit DEST.

Ledger fold-in: R1e is now priced at its one resident B slot, path-gated by `R1E_MAX_B_SHARE`. VAE to_out with fp32
B goes from 106.2 to 79.4 µs, and the 835 other plans are unchanged.

The guard set is unchanged within noise. Golden after the fix: 2000 passed. Translated dtype / compute-config /
bf16_dest and FEATURE `out_bfp8` pass.

### [x] Refinement 3 — Speed up PERF FOCUS 1: Qwen3.8 prefill MLP gate_up at 512 tokens

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` is flagged `attention: PERF FOCUS`: `(1, 512, 5120) @ (5120, 8704)`, bf16 A,
**bfp4 B**, **LoFi**, **fp32 DEST**, no bias, no activation, `memory_config=DRAM`, `dtype=bf16`. Its roofline is
107.2 µs (compute) and stock runs 214.4 µs. Phase 0 measures **174.9 µs** (1.63× roofline). Optimize this exact
config toward the roofline, using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED
change.

Measured profile (BH 11×10, verifier):
- `plan()` picks **R1b-bank on all 110 cores** (1 × 110 N split, 16 × 3 tiles per core, 1 × 3 subblocks, K-blocks of 8 → 20 broadcast rounds, ring depth 4).
- DM-only (`SKIP_COMPUTE`): 162.0 µs.
- Operand reads stubbed (`GM_ABLATE_A+GM_ABLATE_B`): 149.8 µs.
- Modeled K-walk: ~100 µs.

The time therefore goes to the data-movement / synchronization schedule of a split that already moves the DRAM minimum
(39.2 MB at ~242 GB/s effective), not to occupancy and not to bytes. In master.md, the data-movement entries
(bytes in flight / `trid_double_issue`, `shared_input_reuse` / broadcast round cost, `bank_stagger`) and
`compute_block_size` apply. The cheap knob-turns:
- a coarser `block_k` (fewer broadcast rounds; whole tiles only, coarser amortizes);
- the `ACT_STREAM_INJECTORS` / `ACT_STREAM_DEPTH` / `ACT_STREAM_AHEAD` co-tune.

The op_design.md R1f two-zone scheme is the scheme-change candidate. Its premise (lift R1a from 88 to 110 cores) is
stale for this shape, so R1f has to beat R1b-bank on device-ns, not R1a on paper. The perf probe
`test_g1_minimal_matmul_loose_perf.py` (`G1MM_LOOSE_ONLY=0`, `G1_MINIMAL_MATMUL_KNOBS=<ablation>`) reproduces these
numbers under `--profile`.

**Verifier notes**: the anchor holds. This case's full contract (bf16 A, bfp4 B, LoFi, fp32 DEST, DRAM, identity) is
SUPPORTED at Phase 0, so Refinements 1 and 2 are not prerequisites; the perf slot follows the 2:1 cadence. A lever
that changes the R1b-bank schedule also moves the other M = 512 Qwen projections (LOOSE 2–5, 1.46–1.82× roofline),
so check them as most-impacted siblings.

**Done when**: measured device-ns improves on LOOSE_CASES[0] toward the 107.2 µs roofline, and the golden suite stays
green. No regression across the config-spanning guard set: one representative per distinct kernel path × placement.
That means R1 residency, R1a fixed, R1a split lines, R1b, R1b-bank (± swiglu exchange), R1e, concat segments, and an
L1-placed A.

**Outcome**: LOOSE_CASES[0] **174.6 → 158.7 µs** (−9.1%, 1.48× roofline), BH p300c 11×10. The win is a ranking fix: the
bank split's A stream (every core receives all 5.24 MB of A: 152.8 µs alone) is now priced
(`BANK_LOCAL_A_STREAM_BYTES_PER_CYCLE`), so `plan()` picks the R1a split-lines 8 × 10 split (2 × 28 per core, same
39.2 MB). It is the only plan change over all 75 golden / LOOSE / FEATURE cells; LOOSE 2–5 are unchanged (74.7 / 44.3
/ 80.8 / 73.1 µs). Also landed: per-injector A channels on R1b-bank (`ACT_STREAM_CHANNELS`, on: bank split of this shape
174.6 → 168.7, FLUX FF1 256 tokens 532.6 → 522.8, the other bank cells flat), and R1f two-zone built but parked
(`R1F_TWO_ZONE = False`): 161.7–169.3 µs here, worse on every cell the ranking hands it, because the zones contend for
DRAM (DM-only 147 µs vs 102 / 90 µs per zone alone) and read A twice. Knob-turns `ACT_STREAM_DEPTH` 3, `INJECTORS` 2,
`AHEAD` 1/3, and on R1a `MIN_K_BLOCKS`, `R1A_LINE_WINDOW`, `OUT_WRITE_BATCH_ROW_GROUPS`, raw walk, rect_t / 8 × 9 /
8 × 11 were flat or worse. What binds now: R1a 8 × 10 is balanced (compute-only 138 µs: 56 tiles × 160 K at LoFi plus
the output tail; DM-only 130 µs: ~300 GB/s effective on 576 B bfp4 B tile reads), so both halves must shrink. Next:
bank-run coalescing of the B column-line reads (read_coalescing) together with a 110-core walk. Not done here because
it needs a bank-strided column map on the R1a lines (a new walk), well beyond this refinement's knob scope.

### [x] Refinement 4 — Speed up PERF FOCUS 2: Qwen3.8 prefill o_proj / GDN out_proj at 4096 tokens

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[1]` is flagged `attention: PERF FOCUS (2nd)`: `(1, 4096, 1536) @ (1536, 5120)`,
bf16 A, **bfp4 B**, **LoFi**, **fp32 DEST**, no bias, no activation, `memory_config=DRAM`, `dtype=bf16`. Its
roofline is 151.3 µs (DRAM-bound: a 42 MB bf16 output) and stock runs 298.8 µs. Phase 0 measures **226.6 µs**
(1.50× roofline). Optimize this exact config, using the relevant patterns in
`ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

Measured profile (verifier):
- `plan()` picks **R1a fixed, rect 10 × 11** (13 × 15 tiles per core, `block_k` 8 → 6 K-blocks, 1 × 3 subblocks).
- Operand reads stubbed: 222.1 µs, so the reads do not bind.
- DM-only: 182.4 µs.

The output stream trails the short K-walk instead of overlapping it, which is the "Overlap (output tail)" perf lamp
in op_design.md. The scheme-change candidate is op_design.md's deferred **R1g** (`interleaved_b_resident_stream_out`).
That is R1a with the B slab delivered once down the column line and held resident (`WaitAndRetainOnLastBlock`),
walking M-blocks so that block i's rows are written while block i+1 multiplies. It needs no new CB and is
predicate-guarded, with R1a as the fallback. The knob-turns to measure alongside it are `OUT_WRITE_BATCH_ROW_GROUPS`
and `DEPTH_OUT` (the writer's batch) and `BLOCK_K_FLOOR`.

**Verifier notes**:
- Generality candidates run out after Refinement 2, so the queue continues with perf slots only.
- R1g is a new walk topology (a scheme-change), which is why it is a whole phase on its own. It shares nothing with Refinement 3's lever.
- The same shape at M = 1024 / 2048 (LOOSE 7, 12: 1.94× / 1.69× roofline) is the most-impacted sibling; check that it moves too.

**Done when**: measured device-ns improves on LOOSE_CASES[1] toward the 151.3 µs roofline, and the golden suite stays
green. No regression across the config-spanning guard set named in Refinement 3.

**Outcome**: LOOSE_CASES[1] **226.0 → ~166 µs** (−26%; five runs 165.2–174.7, 1.10× roofline), BH p300c 11×10. The
siblings moved too: M = 2048 (LOOSE 12) 128–130 → 100.0 µs (−22%), M = 1024 (LOOSE 7) 75.0–75.5 → 70.3 (−7%), and the
fp32-A twin of the focus shape 431.5 → 354.1 (−18%). The guard set is flat. What landed:
- **R1g built.** The B-resident R1a walk (`_r1g_blocking`) takes one-row M-blocks of all of K, with the slab in one
  `cb_weight_tiles` slot.
- **Both-NoC writes on every block.** The tail split is widened to every R1g block (`TAIL_SPLIT_BLOCKS = 0`). Without
  it R1g measured only 212–217 µs: on NoC1 alone the output stream is 139 µs, and the congested lines stall through the
  A line's lockstep.
- **Ranking.** The slab start is priced into R1g's walk, and K-walks pay their trailing output (on R1g-walkable,
  output-heavy shapes only). Together they pick 10 × 11 (13 × 15, 169 µs) over 10 × 10 (196–202). R1g runs on "rect"
  only: transposed R1g lost both times it was measured.
- **Write bank stagger** (−3% on the focus shape).

Parked (correct, measured flat or worse): the stateful bank-ordered slab read (still one-core read-bandwidth bound,
18 µs), the operand read stagger, and NoC0 shares of 19 / 25 / 50% (each NoC is congested on a different set of grid
rows). What binds now: compute alone is 122 µs and compute + output 129.6 µs, so the output hides. The remaining
~40 µs is the walk start: the column injector reads the 415 KB slab at one core's ~24 GB/s, then multicasts it. Next:
spread the slab read over the column line (rotating senders, one K-chunk per line core) with a chunked
receive. Not done here: it needs a new multi-round resident delivery protocol on the B line, beyond this refinement's
scope.


### [x] Refinement 4b — Speed up PERF FOCUS 2: Qwen3.8 prefill o_proj / GDN out_proj at 4096 tokens (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 4 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 2 FAIL: acceptance/refinement tests failing:
  - tests/ttnn/unit_tests/operations/g1_minimal_matmul/test_g1_minimal_matmul_dest16_debug.py::test_dest16_reload_equals_one_chain - assert False
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.
**Outcome**: fixed. The op was not at fault. Refinement 4's `SPLIT_TRAILING_OUTPUT` ranking moved the debug test's
one-chain 512³ walk (bfp8, 16-bit DEST, fp32 output, so output-heavy) to an 8 × 8 act-resident split with 1-wide
N blocks. The test's monkeypatched `choose_subblock` forces a 2 × 2 subblock, and sb_w = 2 does not divide block_n = 1,
so the blocking was illegal and the output garbage. The real `choose_subblock` always divides the block, and that plan
is correct: rel-RMS 0.0143, the same as the reload walk. The test now pins `SPLIT_TRAILING_OUTPUT = False`, the split
ranking its bit-identity comparison was written against. Device code is unchanged, so no perf change. Full golden
suite: 2183 passed, 96 skipped, 286 xfailed, 0 failed, no hangs. Unit directory: 213 passed, 1 skipped.
