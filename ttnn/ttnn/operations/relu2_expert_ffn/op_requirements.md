# Operation Requirements: relu2_expert_ffn

## Definition
- **Formula**: for e in 0..15, r in [off[e], off[e]+cnt[e]): `y[r] = relu(16·tanh((x[r] @ W1[e]) / 16))² @ W2[e]`
- **PyTorch Reference**:
  ```python
  def ref(x, w1s, w2s, offs, counts):
      y = torch.zeros(x.shape[0], w2s[0].shape[1])
      for e, (o, c) in enumerate(zip(offs, counts)):
          if c:
              y[o:o+c] = torch.relu(16 * torch.tanh(x[o:o+c].float() @ w1s[e] / 16)) ** 2 @ w2s[e]
      return y
  ```
- **Import Path**: `from ttnn.operations.relu2_expert_ffn import relu2_expert_ffn`
- **Function Signature**: `relu2_expert_ffn(x, expert_offsets, expert_counts, w1s, w2s, *, compute_kernel_config=None) -> ttnn.Tensor`
  (x [R, L] bf16 ROW_MAJOR; offsets/counts [16] uint32 device-resident; 16 × W1 [L, I] / W2 [I, L] bf8 TILE; y [R, L] bf8 TILE)

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. A `[~]` partial files its follow-up as `Refinement Nb`, `Refinement Nc`, … placed immediately after the parent. The runner's parser matches exactly `Refinement \d+[a-z]?`.

TARGET (feature_spec.py) is a single cell — bf16 x, bf8 weights, ROW_MAJOR x, fp32_dest_acc_en=False — and Phase 0
already supports it, so there is no generality gap: every refinement below is a measured perf refinement on the
perf-flagged LOOSE_CASES (typical 1600 rows: 2.0 ms → target ≤ 1.333 ms; hot 4000 rows: 4.4 ms → ≤ 2.933 ms).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]; **weight_dtype**: [bfloat8_b]; **x_layout**: [ROW_MAJOR]; **fp32_dest_acc_en**: [False]
- **SUPPORTED shape-derived axes**: geometry=mappable (L/32 divisible by 8, L/256 ≤ 8, I/32 = 8·N1·G with a rectangle layout of G groups + prep group)
- **Cores**: 120 (14 gather groups of 8 + 8 x-prep cores) on 12×10; weights read once per expert, x multicast, `a` in L1
- **Compute config**: LoFi, 16-bit DEST (exposed via `compute_kernel_config`)
- **Golden baseline**: 8 / 8 cells passing (supported_pass 8, xfail 0, supported_fail 0)
- **Perf baseline**: typical 1 790 µs (target 1 333), hot 2 620 µs (target 2 933) — see op_design.md "Perf baseline"

### [x] Refinement 1 — Keep the x pipeline flowing across expert boundaries (typical profile)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `((1536, 7168, 1600), counts=(96, 112, …, 73))` (achievable 2.0 ms, minimum speedup 1.5 → ≤ 1.333 ms). Measured 1.79 ms: the compute cores' reader blocks ≈ 450 µs reserving the next expert's weight slot (W_DEPTH=2) and cannot ack x rounds meanwhile, so the x pipeline drains at every one of the 16 expert boundaries (compute's weight wait itself is only 65 µs). Levers: decouple the weight prefetch from the x receive (W_DEPTH=3, or a non-blocking reserve interleaved with the x rounds), deepen / widen the x stream (X_DEPTH, KB → fewer lockstep rounds per chunk), and check the per-round multicast handshake cost. Patterns: `double_buffer`, `trid_double_issue`, `shared_input_reuse` in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged typical shape (toward ≤ 1.333 ms), PCC ≥ 0.995 / rel-RMS ≤ 0.06 still hold, the golden suite is green, and no regression across the guard set (small 256×512 path, model 32-each, hot 4000).

**Outcome**: typical 1 790 → 1 264 µs (target ≤ 1 333 met), hot 2 620 → 1 972 µs, model 32-each 1 630 → 1 130 µs, single-expert 2048 760 → 685 µs (golden metrics plugin). Levers kept: W_DEPTH 2→3 (reader never blocks on the next expert's slot, so x rounds keep flowing; −440 µs typical) and KB 8→16 (3 instead of 6 lockstep x rounds per chunk; −75 µs typical). Now: mm1 still waits on x (~45 µs/chunk incl. wait vs ~25 µs compute) and the weights-only diagnostic shows weight streaming at ~330 GB/s; next levers are R2 (per-chunk compute/rendezvous) and R3 (DRAM efficiency). X_DEPTH=3 not tried: it exceeds the L1 budget at KB=16 (1.36 MB).

### [x] Refinement 2 — Per-chunk compute and rendezvous cost (hot profile)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `((1536, 7168, 4000), counts=(1500, 80, 0, …, 70))` (achievable 4.4 ms → ≤ 2.933 ms; measured 2.62 ms, 3.8× its 685 µs SOL). A chunk costs ≈ 48 µs (mm1 25, mm2 11-19, owner sum 12 µs mostly rendezvous wait) for 768 tile matmuls per core ≈ 70 cycles per tile matmul (LoFi ideal 16). Levers: a larger row block `M_BLK` (amortizes the S gather rounds, the G-way reduce and the inits; needs L1 — A_DEPTH=1 frees 70 KB), `matmul_block_k` / Blackhole row MOP (`matmul_block_k` entry), DEST full-sync for larger subblocks, and lagging the owner sum by one chunk so the reduce-scatter rendezvous overlaps the next chunk's mm1. Patterns: `matmul_block_k`, `compute_block_size`, `matmul_output_subblock`, `tensix_all_reduce` in master.md. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged hot shape, precision gate holds, golden green, no regression on the guard set (typical 1600, model 32-each, small path).

**Outcome**: hot 1 972 → 1 807 µs, typical 1 264 → 1 157 µs (golden metrics; zone spans 1 789 / 1 158). The win came from the reader, not the compute: issuing the next expert's 192 weight reads is bandwidth-paced (≈ 200 µs of blocked issue per expert), which held back the x acks; WEIGHT_ISSUE_SPREAD=1 issues them in one piece per x round (kept, default on). The lag-1 software pipeline of mm2 + owner sum (MM2_LAG knob, writer publishes "ready" before the gather) is correct but measured neutral-to-worse (typical 1 193 vs 1 158, hot 1 752 vs 1 789 µs: noise band) → parked at MM2_LAG=0. Larger M_BLK not tried: 8 tile-rows needs ≈ 1.5 MB per core with W_DEPTH=3 (over budget). Bottleneck now: mm1 still waits on x (prep cores spend ~90 % receiving other rounds; x rounds are lockstep over 120 cores) and the owner-sum rendezvous (≈ 440 µs on hot, mostly arrival wait); compute itself runs ≈ 70 cycles per tile matmul vs 16 ideal.

### [ ] Refinement 3 — Weight streaming DRAM efficiency

**Type**: perf

**Goal**: the weights-bound diagnostic (16 experts × 32 rows) takes 1.63 ms vs a 731 µs DRAM SOL (~230 GB/s of 512). After R1 removes the x stalls, the typical flagged shape becomes weight-streaming-bound; raise achieved DRAM bandwidth: more bytes in flight per core (one barrier per expert today, all 192 reads of 1088 B issued at once), bank-staggered issue order across cores, transaction ids so the next expert's reads overlap, and splitting the weight reads over both data-movement RISCs. Patterns: `bank_stagger`, `trid_double_issue`, `split_reader`, `noc_placement` in master.md. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged typical shape, golden green, no regression on the guard set.

### [ ] Refinement 4 — Ragged last chunk (compute only the valid tile-rows)

**Type**: perf

**Goal**: Phase 0 computes the nominal `M_BLK` tile-rows in every chunk (≤ M_BLK−1 wasted tile-rows per expert, ≈ 20-30 % of the typical profile's matmul work). Compute `m_t` rows on the last chunk (runtime matmul shape, x / partial pushes kept ring-safe), and skip prep reads/tilize of empty rows. Targets both flagged shapes. No SUPPORTED change.

**Done when**: measured device-ns improves on both flagged shapes, golden green, no regression on the guard set.
