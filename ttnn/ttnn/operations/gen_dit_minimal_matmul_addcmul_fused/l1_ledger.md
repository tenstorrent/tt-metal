# L1 Ledger: gen_dit_minimal_matmul_addcmul_fused

Schema and audits: `.claude/references/l1-footprint-discipline.md`. This ledger replaces the seed's. The seed's per-refinement history is in `changelog.md`.

Block axes, from the Blocking Model in `op_design.md`:

| Axis | Extent | Note |
|------|--------|------|
| lead | folded into m | — |
| m | `block_m_tiles` | — |
| n | `block_n_tiles` | out width `out_block_n_tiles = block_n_tiles / 2` for swiglu, else `block_n_tiles` |
| k | `block_k_tiles` | `num_k_blocks` blocks; delivery width `kv ≤ block_k_tiles` |

Every regime of the op (R1, R1a, R1b, R1b-bank, R1e, R1g; parked R1f; deferred R1c) uses this one inventory. A regime only decides which of the rows below are allocated and with which depth.

## CB table

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_act_tiles` (0) | `depth_act · block_m · block_k` | one delivery in compute + `depth_act − 1` in flight (R1a prefetch: one more being multicast) | `{lead: folded, m: spans → block_m, n: streams (re-delivered per N-block unless act_resident), k: spans → block_k (one delivery window)}` | A dtype | reader; writer under the R1a split lines and R1b (one producer per program) | compute | kernel | **None.** It is in0 of the matmul while `cb_weight_tiles` is in1; both are live together, and the helper needs distinct CBs. The depth is double buffering (R1a prefetch 3: the injector's kb+1 in flight; R1b 4: three K-blocks of slack against the broadcast lockstep). |
| `cb_weight_tiles` (1) | `depth_weight · block_k · block_n`; under R1e (`r1_b_mcast`) depth **1** (B is resident, one delivery) `+ row_tail = ceil(block_n · bias_tile / b_tile)` with a bias | one delivery + in flight. Resident walks (weight_resident, R1e, R1g): the whole `K × block_n` slab. | `{lead: folded, m: streams (resident across m-blocks under weight_resident / R1e / R1g), n: spans → block_n, k: spans → block_k (R1g / R1e: all K)}` | B dtype (the R1e tail holds raw bias-dtype bytes, never pushed) | reader | compute | kernel | **None.** It is in1 of the same matmul, live with `cb_act_tiles`. The depth is double buffering. The R1e tail rides B's one-shot multicast, so the bias costs no separate delivery. |
| `cb_bias_row` (2) | `block_n` (allocated iff `has_bias`); `2 · block_n` under the R1b-bank swiglu exchange (the gate bias then the up bias of the block's column positions: each partner adds both halves of its pairs) | the whole N-block row, read for every row group of the block | `{lead: folded, m: streams (row-broadcast), n: spans → block_n (×2 under the exchange), k: streams (unused)}` | bias dtype (independent of A / B; fp32 allowed) | reader | compute | one block | **None.** It is live across the whole epilogue, concurrent with `cb_partials` and `cb_output_tiles`. Single slot: one fetch per block; when `nb_n == 1` the reader re-pushes the same slot without re-reading. A second slot is a perf lamp. Refinement 1: read in B's column order (swiglu: gate half then up half), so every epilogue (#3b bias helper, #3c `BinaryFpu<Add, Row>`) indexes it by block column. The exchange's second half cannot come from the partner (it never holds this core's columns' partner bias): the reader reads it (`c & ~1`, `c | 1`). |
| `cb_act_stage` (6) | `block_m · block_k` (R1a split lines only) | this core's next A-line turn, from its first chunk read until its send | `{lead: folded, m: spans → block_m, n: streams, k: spans → block_k}` | A dtype | writer (scratch) | writer (multicast source) | kernel | **None.** It cannot be a ring slot of `cb_act_tiles`: a slot frees only when compute pops the round `depth_act` earlier, which put the read on the critical path (seed Refinement 16, measured 84 → 75.6 µs). |
| `cb_weight_stage` (7) | `block_k · block_n` (R1a split lines only) | this core's next B-line turn | `{lead: folded, m: streams, n: spans → block_n, k: spans → block_k}` | B dtype | reader (scratch) | reader (multicast source) | kernel | **None.** Same reason (the B line's twin). It cannot alias `cb_act_stage`: both lines' turns are in flight at once on different RISCs. |
| `cb_output_tiles` (16) | `DEPTH_OUT · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · out_block_n` | one row-group batch being packed + one draining | `{lead: folded, m: streams (row groups of sb_h), n: spans → out_block_n, k: streams (written once per block)}` | output dtype (`dtype` override, else A's) | compute | writer (the reader's tail share reads its L1 without popping, under the post / done handshake) | kernel | **None.** Packing straight into this destination is already pattern 1. It cannot alias `cb_partials`: the formats differ (Float32 vs output) and both are live during the epilogue / last K-block drain. The depth is double buffering against the writer. |
| `cb_partials` (24) | `block_m · block_n` **exactly** (mechanism cap: packer L1 accumulation needs the ring to return to the block base). Allocated iff `num_k_blocks > 1` or an epilogue pass exists (`Blocking.epilogue_pass`: `has_bias`, swiglu, or silu / gelu on the raw K-walk; silu / gelu without bias on the residency helper walk ride `matmul_block`'s packer-thread Activation and need no pass). | the whole block: every output tile's running sum is live across all K-blocks | `{lead: folded, m: spans → block_m, n: spans → block_n, k: streams (accumulated in place)}` | `Float32` if `fp32_dest_acc_en`, else `Float16_b` (audit 2: matches DEST width) | compute | compute | one block | **None.** It cannot fold into DEST (a block of up to ~200 tiles against 4–8 DEST tiles), which is why it exists. It cannot share with `cb_output_tiles` (format, concurrency). With one K-block and no epilogue pass it is **omitted**, and `cb_output_tiles` is the helper's interm placeholder. |
| `cb_xchg` (25) | `GM_SWX_ROWS · block_n` (`xchg_rows(blk) · block_n`; R1b-bank swiglu exchange only) — Refinement 1 shrank it from the whole block | the partner's rows of the accumulated block = the rows this core keeps (`GM_SWX_ROWS` on the gate core, `block_m − GM_SWX_ROWS` = the same under `BANK_LOCAL_SWIGLU_XCHG_SPLIT` on the up core), row 0 = the receiver's first kept row | `{lead: folded, m: spans → kept rows, n: spans → block_n, k: streams (arrives once, K-accumulated)}` | partials format (Float32 under fp32 DEST) | writer (the partner's NoC write lands it; the local writer completes the CB handshake) | compute | one block | **None.** It is live together with this core's own `cb_partials` (the epilogue reads both). It cannot reuse `cb_act_tiles` / `cb_weight_tiles`: the next block's deliveries may already be landing in their rings. **Live-set sized (Refinement 1, verifier audit closed):** the sender row-offsets its write (`(r − send_lo) · block_n`), and the compute chain reads it at Strided base 0; capacity = live set (half the block under the split exchange; the whole block only for the one-sided exchange, where the gate core keeps every row). **Solve pricing stays at the whole block** (`_footprint`): pricing the live rows freed enough L1 for the solve to widen FLUX FF1 256×6144×18432's `block_k` 8 → 9 (22 K-blocks, ragged last 3), measured 524.7 → 542.3 µs; priced conservatively, the plans are byte-identical and the freed L1 is unspent headroom (a lever for the `block_k` perf refinements, not this one). |

**Removed from the seed's inventory:**
- `cb_gate_row` (3) and `cb_residual_tiles` (4): addcmul is not in this API.
- `cb_act_shard` (5) and `cb_output_shard` (17): the sharded regimes are unreachable.

The indices stay free.

**Deferred regimes' delta (priced now so they do not churn the inventory):**
- **R1f:** no CB change. Each zone allocates the rows above at its own extents, on its own core set (built in Refinement 3 as merged per-zone programs; parked off by default).
- **R1g (built, Refinement 4):** no new CB.
  - `cb_weight_tiles` holds the slab `tensor_k_tiles · block_n` at **depth 1** (`Blocking.depth_weight = 1`, the single source for the
    CB size and the solve's price; one delivery). It is predicate-guarded (`_r1g_blocking`): R1g is selected only when
    its exact footprint fits, and S2's whole-region K-walk is the fallback.
  - `cb_act_tiles` holds `depth_act · block_m · tensor_k_tiles` (`block_m = R1G_BLOCK_M_TILES = 1`: one A row of all of K).
  - `cb_partials` is omitted unless an epilogue pass exists (then `block_m · block_n`, one row).
  - `cb_output_tiles` unchanged (`DEPTH_OUT` row groups); the reader's NoC0 share of every row reads it in place under the
    tail-split mailbox (no copy).
  - Qwen3.8 out_proj 4096×1536×5120 on 10 × 11 (13 × 15): slab 48·15·576 = 415 KB + A 2·48·2048 = 197 KB + out
    2·15·2048 = 61 KB = 673 KB.
- **R1c:** adds `cb_partials_in` / `cb_partials_out` (one block each, Float32). They cannot share with `cb_partials`: during the combine, the local block and the incoming slice are both live.

## Symbol table (non-block parameters and their bounds)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `depth_act`, `depth_weight` | 2, or 3 (R1a prefetch), or 3–4 (R1b) | host constants `DEPTH_*`, `R1A_PREFETCH_DEPTH`, `ACT_STREAM_DEPTH` / `ACT_STREAM_MIN_DEPTH`, carried in `Blocking` |
| `DEPTH_OUT`, `OUT_WRITE_BATCH_ROW_GROUPS` | 2, 1 (a larger batch only if it fits) | host constants |
| `sb_h` | `1 ≤ sb_h ≤ dest_limit`, `sb_h ∣ block_m` | `choose_subblock()`, `dest_limit = 4` (fp32 DEST) / 8 |
| `a_tile`, `b_tile`, `o_tile`, `bias_tile` | ≤ 4096 B (fp32 tile); bfp8 1088, bfp4 576, bf16 2048 | `tensor.buffer_page_size()` / `ttnn.tile_size(dtype)` |
| `p_tile` | 4096 (fp32 DEST) or 2048 | `fp32_dest_acc_en` |
| `block_m` | ≤ `core_m = ceil(tensor_m_tiles / grid_m)` | L1 solve S1–S3 keeps `F ≤ l1_cb_budget` |
| `block_n` | ≤ `core_n` (multiple of `q_n`; even for swiglu) | L1 solve |
| `block_k` | `min(tensor_k_tiles, BLOCK_K_FLOOR) ≤ block_k ≤ block_k_cap` | S2 floor; `block_k_cap = tensor_k_tiles` (fp32 DEST) or `DEST16_BLOCK_K_MAX = 8` (16-bit DEST) |
| `tensor_k_tiles` | in a capacity only under R1e / R1g (`block_k = K`) | the regime predicate requires the slab to fit the budget (predicate-guarded resident fast path; the streaming R1a walk is the fallback) |
| `tensor_m_tiles`, `tensor_n_tiles` | **not** in any capacity expression | op dimensions enter only through the bounded extents |
| `l1_cb_budget` | `min(lowest allocated L1 block offset, bank_size − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES` | host `l1_cb_budget()`. `l1_tensor_bytes_per_core` counts every L1-interleaved tensor of the call: A segments, B, bias **and the output when it defaults into L1**. |

## Total per-core footprint (closed form)

```
F(block_m, block_n, block_k) =
      depth_act    · block_m · block_k · a_tile                    # m·k
    + depth_weight · block_k · block_n · b_tile                    # k·n
    + P · block_m · block_n · p_tile                               # m·n;  P = [num_k_blocks > 1 or an epilogue pass] (the solve: or any epilogue)
    + DEPTH_OUT · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · out_block_n · o_tile   # n
    + has_bias · (1 + X) · block_n · bias_tile                     # n;  the exchange carries gate + up bias halves
    + S · block_k · (block_m · a_tile + block_n · b_tile)          # m·k + k·n;  S = [R1a split lines]
    + X · GM_SWX_ROWS · block_n · p_tile                           # m·n;  X = [R1b-bank swiglu exchange] (live rows;
                                                                   #       the solve prices block_m · block_n, see cb_xchg)
  ≤ l1_cb_budget
```

`F` is affine in `block_k` for fixed (m, n), so S2's `block_k_max` is one division. Every term is a product of block extents and bounded symbols.

**R1e pricing (Refinement 2 fold-in, `R1E_EXACT_PRICE`).** `_footprint()` prices `cb_weight_tiles` at `depth_weight`
(2); the R1e walk allocates one slot. `_choose_blocking` now also admits R1e when its exact allocation fits: one B
slab `tensor_k · block_n` + the bias row tail + `depth_act · block_m · K` of A + the output / partials / bias terms.
The old whole-region depth-2 gate still admits every plan it admitted before. The exact price applies only while the
slab is at most `R1E_MAX_B_SHARE` (0.5) of the CB budget. A slab that fills most of L1 delivers serially ahead of a
short walk and loses: FLUX proj_out 2048×3072×128 bf16 measured 57.7 µs as R1a → 62.2 µs as R1e. Of 836 plans
(LOOSE + golden INPUTS × dtypes × DEST width), the only one that changes is VAE to_out 16384×512×256 + bias with
fp32 B. It goes R1a 88 cores → R1e 64 cores, 106.2 → 79.4 µs, because fp32 B doubled the over-price that had pushed it
off R1e.

**Tile bytes (Refinement 2).** Every operand term is priced at its tensor's tile size (`ttnn.tile_size(dtype)`:
fp32 4096, bf16 2048, bfp8 1088, bfp4 576 B), and `cb_partials` / `cb_xchg` at the partials format. That format is
Float32 under fp32 DEST and Float16_b under 16-bit DEST, where `dest_limit = 8` and `block_k ≤ DEST16_BLOCK_K_MAX`
(8) apply. Under 16-bit DEST a multi-K-block walk always folds every K-block into `cb_partials` (`DEST16_NO_RELOAD`,
op_design.md mechanism caps). So `cb_partials` is allocated exactly as before (`num_k_blocks > 1`), only its
consumer changes.

## Data-movement budget

Per regime, for the chosen split (`nb_m`, `nb_n` = blocks per core along m / n; 1 by default):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A | R1: `grid_n' · nb_n` (`act_resident`: `grid_n'`). R1a: `nb_n`. R1b / R1b-bank / R1e / R1g: 1. R1f: 1 per zone. | A is reuse-shared along n. Without multicast every core of a row reads it; a row line reads it once. | R1a: each delivery to `grid_n' − 1` line receivers. R1b: each delivery to the whole split. |
| B | R1: `grid_m' · nb_m`. R1a: `nb_m`. R1b / R1b-bank: 1. R1e: one per rectangle (≤ 2). R1g: 1. | B is reuse-shared along m (and is never batched: leading dims 1). | R1a: each delivery to `grid_m' − 1` receivers. R1e / R1g: one multicast per line / rectangle. |
| output | 1 | written once. The K-sum stays in `cb_partials`, so there is no DRAM read-modify-write. | none (the tail split moves part of the write to NoC0: the last block, or every block under R1g) |
| bias | once per block per core (`≤ block_n` tiles; `2 · block_n` under the swiglu exchange: both pair halves); R1e: once per rectangle | the row is reuse-shared and tiny (one tile row) | none |

**PERF FOCUS 1:** Qwen3.8 gate_up, 1 × 512 × 5120 @ 5120 × 8704. A bf16 5.24 MB, B bfp4 25.07 MB, out bf16 8.91 MB.

| Split | DRAM | Cores used / busiest core |
|-------|------|---------------------------|
| R1a, 8 bands × 11, `nb = 1` (seed) | A 5.24 + B 25.07 + out 8.91 = **39.2 MB** (the minimum) | 88 cores, 50 tiles on the busiest |
| **R1a split lines, 8 bands × 10, 2 × 28, `block_k` 18, `nb = 1` (what `plan()` picks after Refinement 3; 158.0 µs)** | **39.2 MB** (the minimum: A once per row line, B once per column line) | 80 cores, 56 tiles on the busiest |
| R1f, zone 1 8 × 11 over N1 = 220 plus zone 2 2 × 11 over N2 = 52 (built Refinement 3, parked: `R1F_TWO_ZONE = False`; 164.4 µs) | **44.5 MB** (A twice) | 110 cores, 40 tiles on the busiest |
| R1b-bank 1 × 110 (Phase 0's pick; 174.6 µs, 168.7 µs with the per-injector A channels) | **39.2 MB** (the minimum: A broadcast once, B bank-local once) | 110 cores, 16 × 3 = 48 tiles on the busiest |

> **Verifier note (2026-11-27, measured on BH 11×10).** The split the op actually selects for PERF FOCUS 1 is R1b-bank on all
> 110 cores, not the 88-core R1a the table above starts from, so R1f's occupancy argument no longer applies to this
> shape. Device time 174.9 µs; DM-only ablation (`SKIP_COMPUTE`) 162.0 µs; operand reads stubbed
> (`GM_ABLATE_A+GM_ABLATE_B`) 149.8 µs; modeled K-walk ~100 µs. The gap is the broadcast / handshake schedule of the
> DRAM-minimum split (39.2 MB at ~242 GB/s effective), not bytes and not occupancy (Refinement 3).
>
> **Refinement 3 (measured).** Every core of the bank split receives all 5.24 MB of A (the A stream alone, compute and B
> stubbed: 152.8 µs), which the ranking did not price; with `BANK_LOCAL_A_STREAM_BYTES_PER_CYCLE` it now picks the
> R1a 8 × 10 split above (same 39.2 MB, 158.0 µs). R1f (44.5 MB) loses on device: the two zones contend for DRAM
> (data movement alone 147 µs against 102 / 90 µs per zone run alone). No CB row changed.

- NoC under R1a: 52 MB of A deliveries plus 175 MB of B deliveries summed over receivers.
- Core-local: each delivery is read once from its CB, and the partials are packed once per K-block.

**PERF FOCUS 2:** Qwen3.8 out_proj, 1 × 4096 × 1536 @ 1536 × 5120. A 12.58 MB, B bfp4 4.42 MB, out 41.94 MB.

| Split | DRAM | When the output is written |
|-------|------|----------------------------|
| R1a 10 × 11, 13 × 15, 6 K-blocks of 8 (Phase 0 – Refinement 3; 226.0 µs) | **58.9 MB** (the minimum) | after the region's last K-block: ~105 µs of tail |
| **R1g 10 × 11, 13 × 15, 1 × 15 M-blocks of all K (Refinement 4; ~166 µs)** | **58.9 MB** (the minimum: A once per row line, B once per column line, held resident) | streamed during the walk, every row on both NoCs |

> **Refinement 4 (measured).** R1g moves the same bytes; what it buys is overlap. Compute alone is 122 µs on 10 × 11, and
> the output stream alone runs 139 µs on NoC1 only (~300 GB/s), so the reader's NoC0 share of every row is what lets it
> hide under the walk (compute + output with the operand reads stubbed: 129.6 µs). What remains (~166 µs) is the walk
> start, ~40 µs before the first row is written: the column injector reads the 415 KB slab at one core's ~24 GB/s, then
> multicasts it.

**Totals per tier for the built default (R1a, `nb = 1`):** DRAM = A + B + out + bias row, each once. Cross-core = `(grid_n' − 1)·A + (grid_m' − 1)·B` of line multicast payload. Core-local = each delivery read once from its CB, and `num_k_blocks` partial packs per output tile.

> Cheapest-traffic split considered: `R1a interleaved_2d_mcast` (with `R1b` / `R1e` where M or N is small). Every tensor crosses DRAM once, which is the minimum.
> Implemented: the same (`R1a` / `R1b` / `R1b-bank` / `R1e`, chosen per shape by `split_cost`). The implemented split **is** the cheapest-traffic split.
> The deferred `R1f` deliberately spends +1× A of DRAM (+5.2 MB on PERF FOCUS 1) to lift occupancy from 88 to 110 cores on compute-bound 16-tile-row shapes. It is deferred because it is a layout on top of R1a's walk, CBs and compute (built in the PERF FOCUS 1 round), and R1a's per-zone channels keep it reachable.
> `R1g` (built, Refinement 4) moves the same bytes as R1a. It buys write / compute overlap, not bytes.
>
> **Verifier note (R1c deferral reason).** op_design.md defers R1c because "no LOOSE or FEATURE case under-fills the
> grid (`grid_m'·grid_n' < C/2`)". That is not true on 11×10: FLUX.2 proj_out 2048×3072×128 (N = 4 tiles) runs on 44
> cores (< 55), 56.8 µs against a 30.2 µs roofline (1.88×). R1c is an occupancy lever, not a traffic one (same DRAM
> crossings), so the ledger's cheapest-traffic conclusion stands. The deferral now rests on the perf queue targeting
> the two PERF FOCUS shapes first (`verification_report.md`, Recommendations).

**Implementation status (gen_dit_minimal_matmul_addcmul_fused Phase 0).** The descriptor allocates exactly the rows above (`cb_act_tiles`,
`cb_weight_tiles`, `cb_output_tiles`; `cb_partials` iff `num_k_blocks > 1` or an epilogue pass; `cb_bias_row` iff a
bias; `cb_act_stage` / `cb_weight_stage` iff the R1a split lines; `cb_xchg` iff the R1b-bank swiglu exchange), every
page count from the `Blocking` fields. The solve's `_footprint()` prices the output row group at the taller of the
operand-aware and the area-first subblock height (conservative by at most one row group of `cb_output_tiles`). The
data-movement budget above is unchanged: no regime's crossings changed in the port.
