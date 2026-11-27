# L1 Ledger: g1_minimal_matmul_split

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Rewritten for g1_minimal_matmul_split's API from the
seed ledger (genify_matmul): the sharded-placement CBs (`cb_act_shard`, `cb_output_shard`) and the addcmul CBs
(`cb_gate_row`, `cb_residual_tiles`) are gone with their regimes. Block axes, from the Blocking Model in `op_design.md`:

- **m**: `block_m_tiles` (A's leading dims are folded into m)
- **n**: `block_n_tiles`; output width `out_block_n_tiles` = `block_n_tiles / 2` for pair-unit swiglu, else `block_n_tiles`
- **k**: `block_k_tiles`, with `num_k_blocks` blocks
- **chunk**: not a block axis (an output addressing partition); listed so every row accounts for it

Tile bytes: `a` (A), `b` (B), `r` (bias), `o` (output `dtype`), `p` (partials: 4096 with fp32 DEST, 2048 otherwise).

## CB table

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_act_tiles` (0) | `depth_act · block_m_tiles · block_k_tiles` | one K-block in compute + `depth_act − 1` in flight | `{m: spans → block_m_tiles, n: streams (re-read per N-block), k: spans → block_k_tiles (one K-block window), chunk: streams}` | A dtype (bf16 / bfp8_b / fp32) | reader (writer when it is the A injector: R1b, R1a split lines) | compute | kernel | **None.** `depth_act > 1` is the read/compute overlap (2; 3 under R1a prefetch; `ACT_STREAM_DEPTH = 4` on R1b K-walks — DRAM-bound streams, `trid_double_issue`). Concurrent with `cb_weight_tiles` as in0/in1 of the same matmul. |
| `cb_weight_tiles` (1) | `depth_weight · block_k_tiles · block_n_tiles`; R1e (`R1_B_MCAST`): `1 · block_k_tiles · block_n_tiles + ceil(block_n_tiles · r / b)` (B resident: one slot, plus the bias row riding the B multicast as B-format pages) | one K-block + in flight; R1e: all of B (resident, `num_k_blocks == 1`) | `{m: streams (re-read per M-block; R1e: resident across M-blocks), n: spans → block_n_tiles, k: spans → block_k_tiles, chunk: streams}` | B dtype (bf16 / bfp8_b / fp32 — Refinement 2: 4 KB tiles; the solve and `split_cost` price `b`, so an fp32 B shrinks `block_k` / moves the cost model toward the bank-run stream rather than overflowing L1) | reader | compute | kernel | **None.** Same concurrency as `cb_act_tiles`. The R1e tail is a transfer quantum: one handshake-free multicast carries `[B | bias row]`. |
| `cb_bias_row` (2) — only with `bias` | `block_n_tiles` | `block_n_tiles` (the N-block's row, read by every row group) | `{m: streams (broadcast over m), n: spans → block_n_tiles, k: streams (unused), chunk: streams}` | bias dtype | reader | compute | one block | **None.** Live through the whole epilogue while `cb_partials` and `cb_output_tiles` are in use. Single slot: pushed after the block's last K-block so it never stalls the next block's prefetch. Refinement 1: read in B's own CB column map (`read_row` = `read_weight`'s map: the swiglu gate / up permutation, the bank stride; under the swiglu exchange each partner reads only its own columns' bias), so row tile `c` biases CB column `c` on every path. Size unchanged. |
| `cb_act_stage` (6) — R1a split lines only | `block_m_tiles · block_k_tiles` | one round's A K-block | `{m: spans, n: streams, k: spans, chunk: streams}` | A dtype | writer (L1 scratch, no CB handshake) | — (multicast source on the same RISC) | one round | **None.** The injector reads its turn ahead of the ring slot being free (`R1A_LINE_WINDOW`); it cannot land in `cb_act_tiles`, whose slot is still held by compute. Priced by the solve; a walk that cannot fit it runs without split lines. |
| `cb_weight_stage` (7) — R1a split lines only | `block_k_tiles · block_n_tiles` | one round's B K-block | `{m: streams, n: spans, k: spans, chunk: streams}` | B dtype | reader (scratch) | — | one round | **None.** As `cb_act_stage`, for the B line. |
| `cb_output_tiles` (16) | `depth_out · write_batch · sb_h · out_block_n_tiles` (`write_batch` = the largest divisor of `block_m / sb_h` that is ≤ `OUT_WRITE_BATCH_ROW_GROUPS` and fits; `depth_out` = one whole block where the solve can pay for it, Perf 1) | one block being packed while the previous drains (≥ one batch being packed + one draining) | `{m: streams (row groups of sb_h), n: spans → out_block_n_tiles, k: streams (written once after the last K-block), chunk: streams (a row group may straddle chunks; the writer splits runs)}` | `dtype` | compute | writer (the reader's tail share is handed sub-ranges by semaphore; credit stays on the writer) | kernel | **None.** Packing straight into this destination is pattern 1. Cannot alias `cb_partials`: different format and both live on the last K-block / through the epilogue. |
| `cb_partials` (24) — if `num_k_blocks > 1` or epilogue ≠ none | exactly `block_m_tiles · block_n_tiles` (mechanism cap: in-place packer L1 accumulation needs the ring to return to the block base) | the whole block (every running sum live across all K-blocks) | `{m: spans → block_m_tiles, n: spans → block_n_tiles, k: streams (accumulated in place), chunk: streams}` | `Float32` when `fp32_dest_acc_en` (keeps fp32 DEST precision across K-blocks), else `Float16_b` | compute | compute | one block | **None.** Cannot share with `cb_output_tiles` (format, concurrency). Bias + swiglu (Refinement 1) adds **no** buffer: off the exchange the bias add is folded into the swiglu chain's operand loads (`BinaryFpu` row-broadcast instead of `CopyTile`, one pass); under the exchange each partner transforms its block **in place** (pattern 2, real per-tile credit: a streamed `BinaryFpu` → `PackTile` chain on the exact-one-block ring) before the export. |
| `cb_xchg` (25) — R1b-bank swiglu exchange only | `block_m_tiles · block_n_tiles` | the partner rows at their block positions (half the block with shared rows, all of it one-sided) | `{m: spans → block_m_tiles, n: spans → block_n_tiles, k: streams, chunk: streams}` | partials format | writer (local reserve/push; payload NoC-written by the partner's writer) | compute | one block | **None.** Live together with `cb_partials` (the epilogue reads both). Sized to the whole block so the partner writes at the same block position on every core (one L1 address, no per-core offset table); with shared rows half of it is written — accepted for the address uniformity. |
| `cb_xchg_token` (26) — exchange only | 1 (16 B) | 1 | `{m, n, k, chunk: streams}` (constant) | — | compute | writer | one block | **None.** A one-page credit; orders the writer's export of `cb_partials` before compute's pop. |

## Symbol table (non-block parameters and their bounds)

| Symbol | Bound | Established by |
|--------|-------|----------------|
| `depth_act`, `depth_weight` | ≤ 4 | host constants (`DEPTH_*`, `ACT_STREAM_DEPTH`, `R1A_PREFETCH_DEPTH`) |
| `depth_out` | `DEPTH_OUT` (2) ≤ `depth_out` ≤ `(block_m / sb_h) / write_batch` (one block) | `_out_block()` (Perf 1): a whole block, paid by a smaller `block_k` (≥ the floor, same block and operand mode) on a multi-block, multi-K-block walk that is not the R1b stream; else the largest depth the free L1 holds |
| `write_batch` | ≤ `OUT_WRITE_BATCH_ROW_GROUPS` = 1 | `choose_blocking()` (largest fitting divisor of the row-group count) |
| `sb_h` | ≤ `dest_limit` ≤ 8 | `choose_subblock` |
| `block_k_tiles` | ≤ `tensor_k_tiles`; ≤ 8 with 16-bit DEST | the solve (S1–S3) against `l1_cb_budget`; `DEST16_BLOCK_K_MAX` |
| `block_m_tiles`, `block_n_tiles` | ≤ `core_m_tiles`, `core_n_tiles`; footprint `F ≤ l1_cb_budget` | `choose_blocking()` S1–S3 (S4 raises) |
| R1e `block_k_tiles = tensor_k_tiles`, `block_n_tiles = tensor_n_tiles` | `F ≤ budget` with B resident | R1e predicate (`weight_resident` only when it fits) |
| `l1_cb_budget` | `min(lowest allocated L1 offset, bank − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES` | host, per call; `l1_tensor_bytes_per_core` counts A / B / bias / every output chunk that is L1-resident |

## Total per-core footprint (closed form)

```
F = depth_act · block_m · block_k · a                       (scales with m, k, depth_act)
  + depth_weight · block_k · block_n · b                    (scales with k, n, depth_weight)
  + [num_k_blocks > 1 or epilogue ≠ none] block_m · block_n · p   (scales with m·n)
  + depth_out · write_batch · sb_h · out_block_n · o       (scales with n)
  + [bias] block_n · r                                      (scales with n)
  + [split lines] (block_m · block_k · a + block_k · block_n · b)   (scales with k and m / n)
  + [exchange] block_m · block_n · p + 16                   (scales with m·n)
  + [R1e] ceil(block_n · r / b) · b − block_k · block_n · b   (B resident: depth 1, not depth_weight; plus the bias tail)
```

The solve's `_footprint()` prices R1e's B ring at `depth_weight` (2) slots although R1e allocates one: a conservative
over-estimate by one B block (never an under-count), kept so one footprint function serves every regime.

The `m·n` terms (partials, exchange) are what push the S3 shrink on compute-bound 2-D splits (PERF FOCUS 1: a 7 × 29 or
8 × 28 region is 0.8–0.9 MB of fp32 partials alone); the `k` terms set `block_k` on weight-streaming splits.

## Data-movement budget (chosen splits, the five model calls)

Bytes per tensor (DRAM, every model call DRAM interleaved):

| Case (regime) | Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|---------------|--------|----------------|---------------|--------------------------|
| single-block QKV, A (1, 2304, 6144) × (6144, 9216), 3 chunks (R1a) | A 28.3 MB | `nb_n` (1 when the region is one block) | line injectors read each A row group once per N-block of the region | A multicast to `grid_n' − 1` line peers |
| | B 113.2 MB | `nb_m` (1 when the region is one block) | column-line injectors read each B column group once per M-block | B multicast to `grid_m' − 1` line peers |
| | outputs 42.5 MB (3 × 14.2) | 1 | written once, straight into their chunk | none |
| double-block QKV img, A (1, 2048, 6144) (R1a) | A 25.2 / B 113.2 / out 37.7 MB | `nb_n` / `nb_m` / 1 | as above | as above |
| double-block QKV prompt, A (1, 256, 6144) (R1b-bank) | A 3.1 MB | 1 | one rotating injector set reads each A K-block once | A broadcast to the whole grid rectangle |
| | B 113.2 MB | 1 | every B column belongs to exactly one core; read in bank runs | none |
| | outputs 4.7 MB | 1 | — | none |
| `time_mod`, A (1, 1, 6144) fp32 × (6144, 52224), bias, 17 chunks (R1b-bank) | A 0.79 MB (one fp32 tile row) | 1 | as above | A broadcast to the grid |
| | B 641.7 MB | 1 | as above | none |
| | bias 3.3 MB / outputs 3.3 MB (17 × 0.19) | 1 / 1 | bias read with B's column stride | none |
| bias + swiglu, R1b-bank partner exchange (Refinement 1; e.g. FLUX FF1-shaped calls with a bias) | bias `N · r / 32` (one tile row) | 1 | each core reads only its own columns' bias tiles (bank stride, one-column units), once per block (`nb_n = 1`: kept across M-blocks); the partner gets its columns already biased inside the existing export | none added (the export payload is unchanged) |
| bias + swiglu, pair units (R1a / R1 / R1e / flat R1b) | bias one tile row | 1 per block (kept across M-blocks when `nb_n = 1`; R1e: rides the B multicast tail) | read with B's (gate, up) permutation into the row's gate / up halves | R1e: in the B multicast |
| VAE mid-block QKV, A (1, 1, 16384, 512) × (512, 768), bias (R1a as chosen on the 11 × 10 p300c: 9 × 8 rectangle, region 57 × 3 tiles in two 29-row M-blocks, 2 K-blocks of 8) | A 16.8 MB | 1 (`nb_n` = 1) | each row line's injector reads its rows once | A multicast to the 7 line peers |
| | B 0.79 MB + bias 49 KB | `nb_m` = 2 per column line (B: 1.6 MB); bias once per block per core | column-line injectors re-read B per M-block | B multicast to the 8 column peers |
| | outputs 25.2 MB | 1 | — | none |
| (R1e, the lamp-L7 alternative: M-only split, B resident per rectangle) | A 16.8 / B ≤ 1.6 / out 25.2 MB | 1 / ≤ 2 / 1 | as R1e | B + bias multicast per rectangle |

Totals per tier (one-block regions): single QKV 184 MB DRAM, double img 176 MB, prompt 121 MB, `time_mod` 649 MB, VAE
43 MB; NoC adds the operand multicasts above (no partial-sum combine anywhere).

> Cheapest-traffic split considered: per case, the row above is the minimum (every tensor crosses DRAM once) except R1a's
> `nb_n` / `nb_m` re-reads when the L1 solve cuts the region (≤ 1 extra A pass on PERF FOCUS 1, 28 MB; one extra B pass on
> VAE, 0.8 MB) and R1e's second B rectangle (0.8 MB). Implemented: R1a / R1b-bank / R1e as selected by `split_cost`.
> R1b-bank now also serves chunked outputs (`out_chunks::write_row` walks the bank-strided output columns across chunk
> boundaries), so the prompt QKV and `time_mod` rows above are what runs, not the flat R1b fallback. Every implemented split is also the
> cheapest-traffic split among the candidates for its case; split-K (R1c) moves the same operand bytes plus a combine and
> stays deferred because no model call under-fills the grid.

**Refinement 3 (no L1 change).** The column clip (`CLIP_PADDED_COLUMNS`) and the epilogue-none K head ramp
(`NONE_RAW_WALK_RAMP`) change no CB size, depth or page format and no DRAM crossing: `cb_partials` /
`cb_output_tiles` keep the nominal `block_m · block_n` / row-group capacity and the same push / pop counts; a clipped
block simply leaves its padded columns unwritten (the writer already drops them). The ramp's short deliveries still
occupy one nominal slot each. The data-movement budget above is unchanged.

**Refinement 4 (no L1 change).** `BANK_LOCAL_ROW_METRIC = "east"` only re-assigns which core owns which bank-class run
of the R1b-bank split (same units, same per-core widths, same CBs); every B column is still read exactly once, so the
data-movement budget above is unchanged (prompt QKV B 113.2 MB, `time_mod` B 642 MB, one crossing each). The parked
`ACT_STREAM_B_AHEAD` knob (default 1) addresses slots inside the existing `cb_weight_tiles` ring (`depth_weight`
K-blocks, reserved before issue) and adds no buffer.

**Refinement 5 (no L1 change).** The fold (`FOLD_SPLIT`, placements fold_t / fold) changes only which core owns which
equal region and the line topology; every CB keeps its formula. Single-block QKV on the 12 × 9 fold_t: region 6 × 32,
two 6 × 16 N-blocks, `block_k` 11 (18 K-blocks), depth-2 rings — `cb_partials` 6 × 16 fp32 (384 KB) instead of 7 × 15.
Data movement: A crosses DRAM `nb_n` = 2 times (12 row lines), B once (9 column lines), outputs once — as the
rectangle split. Cross-core: each B K-block goes to the 11 cores of its row (injected from the line's extra cell under
`FOLD_EXTRA_CELL = "inject"`, which is itself the line's twelfth receiver); "receive" adds one more full copy of every
B K-block from the injector to the extra cell (NoC, not DRAM); the parked "self_read" instead makes the 9 extra cells
read their own B (B crosses DRAM twice: +113 MB, measured slower).

**Perf 1 (whole-block output CB).** `_out_block()` grows `cb_output_tiles` to one whole block (`depth_out` write
batches) so a block's output no longer has to drain before the next block's K-walk starts. Single-block QKV: 6 × 16 bf16
= 192 KB (was 64 KB), paid by `block_k` 11 → 9 (A ring 264 → 216 KB, B ring 704 → 576 KB, partials 384 KB: 1,368 KB
of CBs against the 1,460,288 B budget; `block_k` 10 with a whole block needs 1,490,944 B and does not fit). Where the free L1 already covers it (e.g. 4096 × 1536 × 5120:
12 row groups) nothing else changes; the R1b stream only takes free L1 (prompt QKV unchanged, mid 512 × 5120 × 3072:
4 row groups). DRAM crossings unchanged (A still `nb_n` passes, B `nb_m`); `block_k` 9 adds K deliveries (more,
smaller line multicast rounds), no bytes.
