# Operation Requirements: rms_norm_rows

## Definition
- **Formula**: `out[r, :] = x[r, :] / sqrt(mean(x[r, :]^2) + epsilon) * gamma`
- **PyTorch Reference**:
  ```python
  def ref(x, gamma, eps=1e-5):
      xf = x.float()
      return xf / torch.sqrt((xf * xf).mean(-1, keepdim=True) + eps) * gamma.float().reshape(-1)
  ```
- **Import Path**: `from ttnn.operations.rms_norm_rows import rms_norm_rows`
- **Function Signature**: `rms_norm_rows(input_tensor: ttnn.Tensor, *, gamma: ttnn.Tensor, epsilon: float = 1e-5, compute_kernel_config: ttnn.ComputeConfigDescriptor = None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. Follow-ups append a lowercase letter (`Refinement 1b`). The runner's parser matches exactly `Refinement \d+[a-z]?`.

TARGET is fully covered by Phase 0 SUPPORTED (one dtype, one layout, interleaved DRAM, gamma present) and every golden cell passes,
so there are no generality refinements: per the 2:1 cadence rule, once generality candidates are exhausted every phase is perf.
All perf refinements target the perf-flagged loose case `(1, 1, 640, 5632)`, HiFi4, fp32_dest_acc_en=True, PCC >= 0.9999
(ttnn.rms_norm 90.7 us; target ~30 us; DRAM SOL ≈ 28.4 us at 512 GB/s).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]; gamma_dtype [bfloat16]
- **SUPPORTED layout**: [TILE]; gamma_layout [TILE]
- **SUPPORTED memory_layout**: [INTERLEAVED] (DRAM)
- **SUPPORTED shape-derived axes**: alignment=tile_aligned, rank=4
- **SUPPORTED op-specific axes**: gamma_mode=gamma, fp32_dest_acc_en=True (math_fidelity: any)
- **Cores**: full grid — 2-D split (tile-row groups x hidden blocks) with an in-program row-group exchange of fp32 partial sums of squares; 120/120 cores on 640x5632 (20 x 6, block 1 x 30)
- **Golden baseline**: 9 / 9 cells passing (8 INPUTS + 1 loose perf case); perf case 43,183 ns device kernel time

### [x] Refinement 1 — Take the gamma fetch off the reader's critical path

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `(1, 1, 640, 5632)` (HiFi4, fp32 DEST, PCC >= 0.9999, achievable 90.7 us → aim ~30 us) as the mandatory perf target. The Phase 0 zone breakdown shows the reader issues gamma's 60 row-0 reads (32 B each) only after its x reads, costing p50 6 us / max 10 us per core on the critical path (`RD-gamma` starts at p50 16.9 us; `CO-gamma` waits on it). Overlap it: fetch gamma on the idle data-movement RISC (BRISC/writer is idle until the partial is ready) concurrently with the x reads, or otherwise hide it (patterns: `split_reader`, `double_buffer` in `ttnn/ttnn/operations/examples/master.md`). No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged shape beyond the 2–3% noise band, PCC >= 0.9999 holds, the golden suite is green, and no regression across the guard set (one representative per kernel path: 640x5632, 1280x5632, 32x5632, 640x1408).

**Outcome**: measured null. Knob `GAMMA_FETCH_RISC` built with three settings, one device run each on 640x5632: reader_after (Phase 0) 43,310 ns, reader_first 45,330 ns, writer 44,741 / 45,783 ns. Parked at `reader_after` (Phase 0 dataflow). On the writer the x reads get faster (RD-x max 30.0 → 18.5 us) but the 32 B gamma reads on NoC1 take p50 15.6 us, delay the writer's exchange, and every core then writes at once: the write phase stretches to ~20 us (WR-out max 19.4 us). Ahead of x, the 7,200 tiny gamma reads (20 cores per hidden block hit the same gamma pages) take p50 13.6 us and delay x. Bottleneck now: read and write phases each DRAM-bound at ~360–400 GB/s and serialized by the combine. Next: read gamma once per hidden block and multicast it down the column (reuse-shared broadcast), and overlap the write phase with the reads; both left to the tournament, which starts from a fresh breakdown.

### [x] Refinement 2 — Balance and widen the DRAM read and write streams

**Type**: perf

**Goal**: on the flagged `(1, 1, 640, 5632)` shape the x-read phase is badly imbalanced across cores (`RD-x` max 30.0 us vs p50 16.2 us vs min 3.0 us; 7.2 MB in 30 us ≈ 240 GB/s against a 512 GB/s peak) and the write phase likewise (`WR-out` max 5.0 vs p50 1.4 us, phase ends at 43 us). Close the gap toward the DRAM SOL using the relevant `master.md` levers: NoC selection / core placement (`noc_placement`), bank-staggered issue order (`bank_stagger`, the `BANK_STAGGER` knob already exists), more bytes in flight per barrier / transaction ids (`trid_double_issue`, `double_buffer`), splitting the issue across both data-movement RISCs (`split_reader`). Reader and writer levers are reported as a pair. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged shape beyond noise, PCC >= 0.9999, golden green, and no regression across the guard set above.

**Outcome**: levers measured (device ns, 640x5632 unless noted): bank stagger off 45,208 vs on 44,909 (null, kept on); NoC swap (reads NoC1 / writes NoC0) 73,561 (much worse, kept reads NoC0 / writes NoC1); gamma reads on NoC1 from NCRISC hang in dedicated-NoC mode (dropped). Kept: `GAMMA_FETCH_RISC = "writer_shared"`, where each gamma tile is fetched once per hidden-block column (1/num_row_groups of the row-0 fetches per core) and forwarded to the column peers over the NoC: gamma DRAM requests 7,040 → 352. Flagged shape 41,873 / 42,436 / 42,432 vs reader_after 43,310 / 43,874 / 43,345 (median −2.5%, inside noise); guard 1280x5632 83,527 → 74,953 (−10%), 32x5632 12,387 → 12,384, 640x1408 13,616 → 13,293. The bottleneck now: the read phase (RD-x max 23 us) and the write phase (23 → 42 us) are each DRAM-bound at ~350–400 GB/s and serialized by the row-group combine; the write phase is where all cores contend at once. Next: overlap the writes of one round with the reads of the next (Refinement 3 / tournament), and per-core read balance (RD-x min 2.8 vs max 23 us).

### [ ] Refinement 3 — Overlap the write phase with the read phase

**Type**: perf

**Goal**: on the flagged shape every core's writes wait for its row-group's combine, which waits for the slowest group member's last read, so the read phase and the write phase run back to back (reads end ≈ 30 us max, writes run ≈ 28–43 us). Overlap them: split each core's block into two or more combine rounds (regime R3 in `op_design.md`: double-buffered gather slots, per-round semaphore target `round*num_col_blocks`) so the writes of round k overlap the reads of round k+1, or rebalance the split so groups finish together (`tensix_all_reduce` for combine topologies, `compute_block_size` for the per-round fixed cost). No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged shape beyond noise, PCC >= 0.9999, golden green, no regression across the guard set.
