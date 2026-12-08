# Operation Requirements: aten_binary

## Definition
- **Formula**: `out = a + alpha·b` (add), `a − alpha·b` (sub), `a·b` (mul), `a / b` (div, true division). `b` is a tensor right-aligned broadcastable to `a.shape` (each dim equal or 1) or a Python number. `out.shape == a.shape`, `out.dtype == a.dtype`, TILE. bfloat16 = torch CPU (fp32 compute, round to nearest even); float32 = IEEE (add/sub/mul correctly rounded, div within one ULP); int32 = exact with two's-complement wraparound (no int32 div: INVALID).
- **PyTorch Reference**:
  ```python
  def pytorch_aten_binary(a, b, op, alpha=1):
      if op in ("add", "sub"):
          return {"add": torch.add, "sub": torch.sub}[op](a, b, alpha=alpha)
      return {"mul": torch.mul, "div": torch.div}[op](a, b)
  ```
- **Import Path**: `from ttnn.operations.aten_binary import aten_binary`
- **Function Signature** (fixed by `eval/prompts/aten_binary.txt`; do not add parameters, including no `compute_kernel_config`):
  ```python
  aten_binary(a: ttnn.Tensor, b: ttnn.Tensor | int | float, *, op: str, alpha: int | float = 1,
              memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: broadcast = none only; alignment ∈ {tile_aligned, non_aligned} (`non_aligned` lifted by the verifier: no kernel change, bit-exact)
- **SUPPORTED op-specific axes**: op ∈ {add, sub, mul, div} (`div` lifted by the verifier: no kernel change, ULP p99 = 1); `alpha != 1` refused (`UnsupportedAxisValue`)
- **Cores**: full grid (110 on P150b), `split_work_to_cores(row_wise=True)`, one contiguous flat-tile range per core
- **Compute config**: hard-wired HiFi4, `fp32_dest_acc_en=True`, `math_approx_mode=False`; `UnpackToDestFp32` on both input CBs
- **Golden baseline**: 6 / 33 (supported_pass 6, xfail_expected 23, invalid_skipped 2, xfail_wrong_mode 2 = `test_bfloat16_round_half_to_even` and `test_int32_wraparound`, both refused by validate() and cleared by Refinement 1)
- **Measured device kernel time (fp32 add)**: 48 tiles 2.6 µs; `(1,128,3072)` 384 tiles 14.4–14.8 µs (13.5 µs with compute skipped); `(1,1,1024,1056)` 31 µs; `(1,1,2048,4096)` 8192 tiles 226 µs ≈ 446 GB/s (compute fully hidden)

### [x] Refinement 1 — Numeric surface: bfloat16 with torch rounding, int32 with wraparound, and alpha

**Goal**: add `ttnn.bfloat16` and `ttnn.int32` to `SUPPORTED["dtype"]`, and lift the `alpha != 1` refusal for add/sub with a tensor `b`. Use the chain variants that `op_design.md` ("Block Operation Realization" and "Numerics per dtype") already specifies:
- bf16: `Typecast<Float32, Float16_b>` (RNE) before `PackTile`, fp32 DEST, default unpack on bf16 input CBs.
- int32: `AddIntBinary` / `SubIntBinary` / `MulIntBinary<Int32>`, with Int32 CB formats and `UnpackToDestFp32`. The host already tags `UnpackToDestFp32` for int32.
- float alpha: `FillBitcast(1.0)→D2` plus `Addcmul<Float32, D0, D2, D1>{±alpha}`, so the result is one fused MAD, which is torch's `fmadd`.
- int32 alpha: `FillInt(alpha)→D2`, `MulIntBinary`, then add/sub.

Cells this moves to passing:
- Golden `(1,15,1024)` broadcast none non_aligned: bf16 add, sub, mul and div; int32 add, sub and mul (7 cells).
- LOOSE_CASE `(1,15,1024)` add bf16 `alpha=2`.
- `test_regression.py::test_bfloat16_round_half_to_even` and `::test_int32_wraparound`, which are the two current `xfail_wrong_mode` entries.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- This bundle folds the prompt's R1 (bf16), R5 (int32) and R6 (alpha). The prompt's R3 (non_aligned) and R4 (div) were lifted by the verifier because they needed no kernel change.
- **Alpha must land together with bf16.** Once bf16 is in SUPPORTED, every axis of the alpha=2 LOOSE_CASE is supported. The current `alpha != 1` `UnsupportedAxisValue` would then make it a `supported_fail`. Alpha is not an axis, so EXCLUSIONS cannot fence it off. Alpha with a Python-number `b` belongs to Refinement 2's `scalar_arg` regime.
- **Do not expose `compute_kernel_config`**, although the skill's default bundle does. The prompt fixes the signature exactly. `fp32_dest_acc_en` stays hard-wired `True`: the bf16 RNE contract depends on it, and so do IEEE mul specials (in bf16 DEST, `MulBinary` forces `0·x = +0`).
- **The explicit RNE `Typecast` is required.** The verifier ran the Phase 0 kernel on bf16 with validate bypassed and no Typecast. The packer's default fp32→bf16 narrowing is not round-to-nearest-even:
  - add/sub: about 10% of elements are 1 ULP off;
  - the ties test fails (PCC 0.906);
  - mul and div happened to pass.
  Route all four ops through the Typecast.
- **The DEST quantum changes for alpha.** The float alpha chain has three DEST slots, so `q = 1`. Make the host `COMPUTE_SYNC_QUANTUM` per-variant. The compute kernel now `static_assert`s it against `chain_max_block_v`, so a stale value fails to compile instead of hanging.
- Python-number alpha travels as `float32(alpha)` bits, because torch's opmath for bf16 is fp32. int32 range and integrality checks already exist in `validate()`.
- **Keep the Phase 0 grid split, CB depth and batching untouched.** Refinement 3's perf target (bf16 prefill) runs on exactly this path, so it must ship already filling the grid.
- Known deviation, not a gate: the SFPU returns `+0` for a zero mul/div result whose IEEE sign is negative (`-0·5`, `-0/5`). Golden metrics are blind to it. The concrete lever is in `verification_report.md`; it is worth taking while the mul/div chain variants are open.

**Done when**:
- The 7 golden cells, the alpha LOOSE_CASE, and the bf16-ties and int32-wraparound regression tests pass.
- `verify_supported` reports `supported_fail`, `xpass_drift` and `xfail_wrong_mode` all at 0.
- Every unit test passes, including the contract tests.
- The precision baseline is extended to bf16 (ULP p99 0) and int32 (exact).

**Outcome**: landed. dtype is now [float32, bfloat16, int32], and alpha works with a tensor b. Golden: 16/33 pass, which is every supported cell; the rest are 15 xfail-expected and 2 INVALID. bf16 is bit-exact (ULP max 0), int32 exact, fp32 unchanged. Torch rounds alpha to bf16 for bf16 tensors, and the host does the same. Known deviation: bf16 NaN→inf and −0→+0 in the packer and unpacker hardware, pinned by a strict xfail. fp32 alpha is within 1 ULP of torch's exactly fused result, not bit-exact. Details are in changelog.md and op_design.md "Refinement 1 amendments".

### [x] Refinement 2 — Broadcast row, col and scalar, natively for every dtype

**Goal**: add `"row"`, `"col"` and `"scalar"` to `SUPPORTED["broadcast"]` for bf16, fp32 and int32 and for every op. The reader delivers the b operand natively, using the regimes defined in `op_design.md` ("Regimes" and its selection function):
- `stream_bcast_index`: already built. It needs only the selection function and validate().
- `stream_bcast_expanded`, modes ROW, COL and SCALAR: a reader-private `cb_b_stage` holding one cached expanded tile, in-place expansion, and a local copy into `cb_b_tiles` once per a tile.
- `scalar_arg`: a Python number travels as a compute RT word into `FillBitcast` / `FillInt` → D1. No b CB and no b reads.

Cells this moves to passing:
- Golden `(2,8,64,128)·(1,8,64,1)` col: bf16 and fp32 add, sub, mul and div; int32 add, sub and mul (11 cells).
- LOOSE_CASES:
  - bias row `(1,32,1024)+(1024,)`, bf16;
  - scale `(4,64,64)·0.0884`, bf16;
  - `(1,32)+1`, int32;
  - one-element tensor `(1,1,1,128)−(1,)`, fp32.

**Verifier notes**:
- No skill in the inventory covers broadcast operand delivery, so this entry is verifier-authored.
- The prompt says MUST NOT expand b in memory, and nothing may wrap the op in `ttnn.expand` / `repeat` / any other ttnn op. Everything lives in the one program.
- **`stream_bcast_index` is already proven on device.** The verifier ran it with validate bypassed and got bit-exact fp32 results on 5 lead-broadcast shapes, including rank 5 and non-aligned `(2,8,15,40)+(1,8,15,40)`. The real work is the expanded regime and `scalar_arg`.
- **`"scalar"` means both a Python number and a one-element tensor** (SCALAR expansion). Both must land here, because the axis value cannot be split.
- **Scalar div** must be `FillBitcast` + `DivBinary`, which is true division. Never use `DivUnary`, which multiplies by a host reciprocal.
- **Alpha with a Python-number b:**
  - float: `Addcmul` with `D1 = FillBitcast(b)`;
  - int32: the host-wrapped `alpha·b` as a single `FillInt` scalar.
- **non_aligned × broadcast**: expand only from b's row 0, column 0 or element (0,0). Clamp the extents to a's valid rows and columns (`expand_rows` / `expand_cols`) so padding never leaks.
- **Build it performant, because Refinements 4 and 5 optimize these regimes.** Keep the flat full-grid split. Follow the design's stall-shadow plan: issue the a-block reads first, put the b stage read under its own trid, expand while the a reads are in flight, and close with one barrier per block.
- **Add `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_regimes.py`**: one case per regime × expand_mode, using the list in `op_design.md`. The golden suite never reaches `stream_bcast_index`.
- `mcast_b` and `b_row_cache` stay deferred. The design gives positive reasons: every broadcast target is latency-bound at ≤ 4 tiles per core.

**Done when**:
- The 11 col golden cells and the 4 LOOSE_CASES pass.
- The regime-pinned tests pass for every regime × expand_mode × dtype.
- `verify_supported` loud categories are all 0.
- The `MAX_B_LEAD_GROUPS` refusal is still in validate().

**Outcome**: landed. `broadcast` is now [none, row, col, scalar] for every dtype and op, natively in the one program. Golden: 31/33 pass, which is every supported cell (all 11 col cells and the 4 broadcast LOOSE_CASES); the other 2 are INVALID.
- Accuracy: bit-exact against torch, except fp32 div at ULP p99 1. int32 is exact.
- `test_aten_binary_regimes.py` pins regime × expand_mode × dtype × op, and the `MAX_B_LEAD_GROUPS` refusal.
- Two deviations from the design, both measured:
  - The block's first b fetch is issued *before* the a reads, with the read command buffer drained before the trid poll. The design's a-first order let the trid barrier return before the b page landed under the b-page hotspot.
  - The expansion uses unrolled contiguous face-row stores instead of per-row `fill_l1_range` (COL bf16 128t: 6.33 → 4.40 µs).
- Starting points for R4 and R5: index decode is already 2.38 µs (R4 target: 2.7 µs). COL `(2,8,64,128)` bf16 mul is 4.40 µs, against a 3.37 µs floor with the expansion stubbed.
- Details are in changelog.md and op_design.md "Refinement 2 amendments".

### [x] Refinement 3 — Speed up the bf16 prefill shape (1,128,3072)·(1,128,3072)

**Type**: perf

**Goal**: no LOOSE_CASE carries a perf flag, so the region is chosen from the op prompt's Performance section. That section names this shape as the DRAM-bound prefill target and asks for SOL / measured / gap.

- **Contract**: bf16, broadcast none, tile_aligned, op mul (also measure add, the residual case), interleaved DRAM, fp32 DEST. All of it is in SUPPORTED after Refinement 1.
- **Verifier baseline (fp32 analog, Phase 0)**:
  - 14.4–14.8 µs full, 13.5 µs with compute skipped (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`).
  - 110 cores, 3–4 tiles per core, one block per core, so each core's read, SFPU compute and write run back to back.
  - The 8192-tile shape sustains about 446 GB/s with compute fully hidden. That is the practical SOL: bf16 prefill moves 2.36 MB, which is about 5.3 µs (4.6 µs at the nominal 512 GB/s).
- **Levers from `ttnn/ttnn/operations/examples/master.md`**:
  - `double_buffer` / `trid_double_issue`: overlap a core's reads with compute and write (the design's "overlap" lamp). The implementer measured `BLOCK_TILES_CAP = 2` as slower on fp32, so prefer trid-ordered sub-block reads over extra barriers.
  - `compute_fusion` / `tensix_all_reduce_compute`: SFPU vs FPU. bf16 operands are exact in srcA/srcB, but an FPU path must still pass `test_bfloat16_round_half_to_even` and the bf16 goldens bit-exact.
  - `bank_stagger`.
  - Co-tune `BLOCK_TILES_CAP` × `BUFFER_DEPTH` from their single host source.

No SUPPORTED change.

**Done when**:
- Measured device-ns on the bf16 prefill shape (mul and add) improves beyond noise (more than 3%), and SOL / measured / gap is recorded in `changelog.md`.
- The golden suite is green, with bf16 ULP p99 still 0.
- No regression on the config-spanning guard set: one representative per kernel path × dtype × regime, each larger than 32 tiles:
  - fp32 none `(1,1,1024,1056)`;
  - int32 none;
  - bf16 `stream_bcast_index` `(1,16,1,128)·(1,1,1,128)`;
  - bf16 COL-expanded `(2,8,64,128)·(1,8,64,1)`;
  - bf16 `scalar_arg`, at a shape larger than 32 tiles.

**Outcome**: landed. Two data-movement levers are on by default; median of 3 on Blackhole P150b.
- Results:
  - bf16 mul `(1,128,3072)`: 9.14 → 7.31 µs (−20 %).
  - bf16 add: 8.90 → 7.45 µs (−16 %).
  - Against the 5.3 µs practical SOL (446 GB/s), the gap is now 1.38×, down from 1.72× (nominal 4.6 µs).
  - Guard set: flat or faster everywhere. fp32 1056t is −6 %, int32 384t −10 %, `stream_bcast_index` is flat, COL −4 %, `scalar_arg` 384t −9 %.
- The two levers:
  - `HANDOFF_TILES_CAP = 2`: per-sub-block read trids, so reads, compute and the writer overlap inside a core's single block.
  - `EXTRA_TILE_CORES_LAST = True`: the 4-tile cores move off grid rows 2–6, which were measured as the slowest NoC0 read rows.
- Parked: `BF16_FPU_BINARY = False`. The FPU mul is faster but flushes an fp32-overflowing product to 0, and the FPU add drops low bits.
- What binds now: the slowest DRAM channels' queues (ch 0–2 land ~1.5–2 µs late), plus ~0.8 µs of exposed compute on each core's last sub-block.
- Next, not done here:
  - a fused SFPU mul+RNE, or FPU mul with an exact overflow guard (needs custom SFPU work);
  - reads split across both NoCs, which needs dynamic-NoC mode.

### [x] Refinement 4 — Speed up the decode broadcast (1,16,1,128)·(1,1,1,128), bf16 mul

**Type**: perf

**Goal**: this is the only decode shape in the prompt above the 32-tile measurement floor. It is 64 tiles in the `stream_bcast_index` regime, with a's H = 1 (non_aligned).

- **Target** (prompt): below the stock ttnn binary op's ~2.7 µs device kernel time.
- **Why the fixed cost dominates**: at 1 tile per core on 64 cores, the per-call fixed cost is the whole budget.
  - Each of b's 4 pages is read by 16 cores (the design's `b_page0_hotspot` lamp).
  - The per-tile SFPU chain sits on the critical path. Verifier fp32 analog at 1 tile per core, `(1,15,1024)`: add 2.4 µs, div 3.2 µs.
- **Relevant levers in `master.md`**:
  - `bank_stagger` / `noc_placement` for the shared b pages;
  - `compute_fusion` (FPU bf16 mul, under the same numerics gate as Refinement 3).
- **Not levers**:
  - Do not reduce the core count: `width_split` shows 1 tile per core is already optimal at this size.
  - `mcast_b` is not expected to pay at 1 tile per core (design).

No SUPPORTED change.

**Done when**:
- Measured device-ns on this shape improves beyond noise, and the result against the 2.7 µs target is recorded in `changelog.md`, together with the ablation floor if the target is not reached.
- The golden suite is green, and the Refinement 3 guard set shows no regression.

**Outcome**: landed. Median of 3 on Blackhole P150b, against the Refinement 3 tree.
- Results:
  - bf16 mul `(1,16,1,128)·(1,1,1,128)`: 2409 → 1963 ns (−18.5 %), 27 % under the stock 2.7 µs.
  - bf16 add: 2402 → 1966 ns. fp32 mul: 3225 → 2412 ns.
  - Guard set: flat or faster. COL is −6 %, `scalar_arg` 384t −4 %, and prefill, fp32 1056t and int32 are flat.
  - Golden 31/33, which is every supported cell. Bit-exact.
- The three levers, all on by default:
  - `BF16_FUSED_RNE`: bf16 add/sub/mul run the op and the RNE in one SFPU pass, through a kernel-local chain element. It is bit-identical to op + Typecast.
  - `ROW_TRIM_READS`: when a_H < 32, only a and b's valid rows are read, and each CB slot's padding rows are zero-filled once. This beats the 16-readers-per-page b hotspot.
  - Lean reader setup: the walker's lead-group args load lazily, saving ~110 ns before the first DRAM read.
- Ablation floor (everything stubbed): 589 ns. Compute-only 1.10 µs, DM-only 1.26 µs.
- What binds now, at one tile per core: read, compute and write serialize on each core.
  - DRAM read latency is 520–960 ns depending on grid position, plus up to ~275 ns of dispatch skew.
  - Compute is ~450 ns. The unpack inits come after the CB wait and cannot be hoisted, because srcA is fed from two CBs.
  - The write round trip is ~300 ns.
- Next, not done here:
  - The walker's uniform words as CT args: ~45 ns, but it costs a kernel compile per shape.
  - Placing the work on the fastest cores: grid-specific.
  - FPU mul: still parked, because an exact overflow guard needs the operands in DEST.

### [x] Refinement 5 — Speed up the col-broadcast expanded regime (2,8,64,128)·(1,8,64,1), bf16 mul

**Type**: perf

**Goal**: this is the prompt's `x · rstd` call pattern: 128 tiles in `stream_bcast_expanded` COL mode. After Refinement 2 it pays per distinct b tile, plus once per a tile:
- one b DRAM read per tile-row run;
- one RISC-V COL expansion per distinct b tile;
- one L1→L1 local copy per a tile.

Candidate levers:
- The design's lamps:
  - **compute-held b**: a chain input with `Upfront`/`AtEnd` lifecycle and `Scalar` mapping, so the reader pushes once per run and the per-a-tile copy disappears;
  - **unpacker broadcast**: `UnaryBcast<Col>` into D1, exact for bf16 only;
  - **`sfpu_bcast<COL>`**: fp32 DEST; add, sub and mul only.
- `master.md`: `compute_fusion`, plus `sfpu_tile_scope` for scoping the expansion to column 0.

Lever difficulty is ⭐⭐ to ⭐⭐⭐, so pick one or two levers, not all of them.

No SUPPORTED change.

**Done when**:
- Measured device-ns on this shape improves beyond noise for bf16 mul (and fp32 mul, if the chosen lever applies to it).
- The golden suite is green and bit-exact.
- The Refinement 3 guard set shows no regression.

**Outcome**: landed. Median of 3 on Blackhole P150b, interleaved against the pre-R5 path in the same build.
- Results:
  - bf16 mul `(2,8,64,128)·(1,8,64,1)`: 3947 → 2800 ns (−29 %). bf16 add: 3952 → 2792 ns. fp32 mul: 5187 → 4353 ns (−16 %).
  - Other COL shapes are −4 % to −30 %; 16384 tiles is flat.
  - R3 guard set, ROW and SCALAR-tensor: flat (±1 %).
  - Bit-exact. Golden: every COL cell, the LOOSE_CASES and the regression tests pass.
- The two levers, both on by default:
  - `COMPUTE_BCAST_MODES = ("COL",)`: the unpacker's `UnaryBcast<Col>` into D1 replaces the reader's RISC-V expansion. On Blackhole it is exact for bf16, fp32 and int32 (unpack-to-DEST column path), not bf16 only. This lever is most of the win.
  - `HOLD_B_PER_RUN = True`: compute holds one raw b page per a-tile-row run, and the reader reads it straight into `cb_b_tiles`. No stage CB, no per-tile L1 copy. It is flat on the target, −4.5 % on 2-tile runs, and +3.7 % median (noise-edge, bimodal) on `(1,128,3072)·(1,128,1)` against the staged raw page.
- What binds now: data movement, at 1–2 tiles per core with read, compute and write serial. Ablation: compute stubbed 2.32 µs, data movement stubbed 1.35 µs, everything stubbed 0.57 µs; ~0.5 µs of compute is exposed.
- Next, not done here:
  - read only b's faces 0 / 2 (the only faces the COL broadcast unpacks);
  - `UnaryBcast<Row|Scalar>` for ROW and SCALAR-tensor, which still pay the RISC-V expansion.
  - Both are outside this refinement's COL / target scope.
