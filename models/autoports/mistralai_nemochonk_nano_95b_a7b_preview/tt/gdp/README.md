# GDP mixer stage (Gated DeltaProduct, ARCH.md §2) — decode (fused kernel) and prefill (ttnn ops)

TP=4 on the 1x4 QB2 mesh: chip c owns global heads 6c..6c+5 (local h = 0..5). All layouts below are per chip.

## Shared layouts

**Projection output** `proj` — `[rows, 4640]` bf16, "j-major" columns (`decode.projection_weight(w, chip)` builds
the `[3072, 4640]` weight; the same weight serves decode and prefill):

| columns | content | tile ids (decode reader) |
|---|---|---|
| 0..767 | q: head h at 128h | 4h + kt |
| 768..3071 | k: update j of head h at 768 + (6j+h)*128 | 24 + (6j+h)*4 + kt |
| 3072..4223 | v: update j of head h at 3072 + (6j+h)*64 | 96 + (6j+h)*2 + vt |
| 4224..4607 | z (output gate): head h at 4224 + 64h | 132 + 2h + t |
| 4608..4639 | gates: col h = decay logit, col 8 + 6j + h = beta logit (h, j), others 0 | 144 |

Columns 0..4223 are the 4224 conv channels in this order (`decode.conv_taps` gives the taps in it). 8 zero weight
columns in all (the gate tile's padding).

**Package API** (`tt/gdp/__init__.py`): `allocate_gdp_state(mesh, gdp_blocks, max_slots) -> {block_idx: GdpState}`,
`prepare_gdp_weights(mesh, block) -> GdpPrefillWeights`, `gdp_prefill(w, h, state, slot, start_pos, n_valid)`;
the decode stage is `GdpDecode(mesh, GdpWeights(block), state=...)` (standalone program; its kernels are the
stage headers for the fused block program).

**Slot management** (`GdpState`, eager ttnn ops outside the trace, all in place so a captured decode trace stays
valid): `snapshot(slot) -> handle` (device copy), `restore(handle, slot)`, `reset(slot)` (zeros),
`move({dst: src})` (all sources read before any write), `remap(perm)` (new slot i takes old slot perm[i]; one
`move`). A slot is one contiguous region in each tensor, so a slot copy is one DRAM copy per tensor.
`gdp_prefill(..., start_pos=0)` ignores the slot's old contents (no reset needed before a fresh request);
`start_pos > 0` continues from the slot.

**State** (`decode.GdpState`, one per layer, both stages update it in place; slot = vLLM state slot):
- `rec` `[slots, 6, 128, 64]` fp32 TILE: per (slot, local head) S^T (k rows, v columns) = ARCH's `S[h]` transposed =
  `chunk_gated_delta_rule`'s `[B, HV, K, V]` state. 32 KB per head; tile (kt, vt) is page
  `((slot*6 + h)*4 + kt)*2 + vt`.
- `conv` `[slots, 3, 4224]` bf16 ROW_MAJOR: the last 3 raw projection rows (x_{t-3}, x_{t-2}, x_{t-1}) of the conv
  channels, projection column order = the `history` layout of `ttnn.experimental.kda.qkv_causal_conv1d_silu`.
  Page = one 8448 B row, page id `slot*3 + i`.
Per user per chip: 6 x 32 KB + 25 KB. Kept in DRAM (see "State placement").

## Decode stage (`decode.py`, `kernels/`)

One core per (user u, local head h) item; any item list per core works (items loop).

**Stage headers** (drop into a block program; CB ids in `kernels/gdp_cbs.h`, remappable with `GDP_CB_BASE`):
- `gdp_compute.h`: `gdp::wait_constants()` once, then per item `gdp::item()` =
  `dense_stage(); gate_stage(); recurrence_read(); output_stage(); state_update();` (p is pushed to `cb_out`
  before the state update starts, so the update is off the critical path).
- `gdp_dataflow.h`: `build_item_from_projection` (stand-in for the producers' writes), `expand_gates`,
  `read_conv_history` / `stage_to_tile` / `tile_to_stage` / `write_conv_history`, `zero_item_buffers`.

**Inputs the producers (projection streamers) write**, per item into the item core's L1:
- `cb_x` (1 bf16 tile): **item tile** — row r = the head's 32 conv channels of projection tile `proj_tile_of_row(h, r)`
  (rows 0-3 q, 4-15 k0..k2 (4 rows each), 16-21 v0..v2 (2 rows each)), user u's row of that tile; rows 22-31 zero.
  A streamer producing projection tile T writes user u's row of T (two 32 B face-row halves) to row r of `cb_x` on
  core (u, h(T)). 
- `cb_z` (2 bf16 tiles): z of the head at row 3 (32 columns per tile), other rows zero.
- the 4 gate logits (decay, beta0..2) of (u, h): the reader expands them into `cb_gt` (3 tiles, `expand_gates`).
In the standalone program the reader builds all three from `proj` `[1,1,32,4640]` in DRAM (row = user).

**Inputs the stage reads itself** (activation independent; the reader prefetches them before the projections exist):
state 8 fp32 tiles (`cb_s`/`cb_sc`, one allocation, two views), conv history 3 rows (21 NoC reads of 128-256 B into
staging, then into `cb_h` tiles), per-head constants `cb_hc` (conv taps in item-tile layout x4, -o_norm at row 3 x2;
bf16) and `cb_hf` (dt_bias, -exp(A_log) as full fp32 tiles), shared constants `cb_cb` (14 bf16 selection / mask
tiles) and `cb_cf` (2 fp32), read once per program.

**Output**: `cb_out` (2 bf16 tiles), p of (u, h) at row 3; the writer sends row 3 (4 x 32 B) to row u of out tiles
2h, 2h+1 of `out [1,1,32,384]` (the wo input, column 64h + d). In the block program the wo streamers consume it
from there. The writer then writes `cb_sn` (8 fp32 tiles) to the state slot; the reader writes the shifted conv
history back.

**Runtime args** (standalone): reader: 8 tensor addresses (proj, conv, rec, hconst_bf16, hconst_f32, const_bf16,
const_f32, slots), items, (u, h) pairs; writer: out, rec, slots addresses, items, (u, h) pairs; compute: items.
The slot of user u comes from `slots` `[1, 32]` uint32 on device (trace-safe: the generator rewrites it in place).

**Math** (`gdp_compute.h` header comment): conv+SiLU and the l2 norms on one dense item tile (SFPU fp32, group sums
by matmul), then the 3 Householder delta-rule updates and the readout in WY form from one pass over S:
`R = K4 S^T`, Gram `G`, `Winv = (I - NA)^-1` by Horner (NA 4x4 nilpotent), `U4 = Winv diag(b) Vr - Winv diag(bg) R`
gives u0..u2 and -o; `S^T <- g S^T + K3 U`. Matmul operands tf32 (FPU, HiFi4), fp32 accumulation; every SFPU op fp32;
the decay multiply of S is SFPU fp32 (S itself never passes through tf32).

## Prefill (`prefill.py`)

`gdp_prefill(w, h, state, slot, start_pos, n_valid=None) -> [1, 1, T, 3072]` per-chip partial (before the
all-reduce); `prepare_gdp_weights(mesh, block)`.
- `h` `[1,1,T,3072]` bf16 replicated, T % 32 == 0. **`n_valid`** (1 <= n_valid <= T, default T): the number of
  real rows; padded rows get log-decay 0 and beta 0 so they leave the state unchanged, and the conv history is the
  last 3 rows of [old history; the n_valid new rows] (chunks of 1 or 2 tokens work at any start_pos). Outputs of
  rows >= n_valid are garbage. Tested: chunks [0,37) [37,38) [38,40) [40,200) == one prefill [0,200).
- start_pos == 0 starts from zero state (the slot's old contents are ignored); > 0 continues from the slot
  (chunked prefill, prefix reuse).
- Ops: `linear` (proj) -> `qkv_causal_conv1d_silu` (history from the slot) -> `chunk_gated_delta_rule` on 3T expanded
  steps (row 3t+j = update j; g only on 3t, q only on 3t+2; flat raw q/k with the op's in-kernel l2 norm, chunk 32,
  `exact_state=True`) -> take steps 3t+2 -> `o * silu(z)` -> group RMSNorm (group sums by matmul) * o_norm -> `wo`.
- Hand-off: `slice_write` of the final fp32 state and the last 3 raw rows into the slot, in the decode layouts above.

## State placement
DRAM. Per decode step the stage reads and writes 6 x 32 KB fp32 per user per chip per layer (batch 1: 12 MB/step over
32 layers = 24 µs of DRAM time at 512 GB/s; batch 16: 384 µs). The reads are activation independent (prefetched at
program start) and the writes come after p, so neither is on the critical path; they cost DRAM bandwidth only. A
persistent-L1 variant would need 1 MB of L1 per (user, head) core for 32 layers and a copy in/out on every slot
change (prefix caching keeps states in DRAM anyway); not built.

## DRAM per chip
- Prefill weights (`GdpPrefillWeights`, per GDP block, head-split TP shard, not replicated): projection `wp`
  [3072, 4640] bf16 = 28.5 MB, `wo` [384, 3072] bf16 = 2.4 MB, taps / o_norm / gate constants / group-sum matrix
  ~0.4 MB: **31.2 MB per block, 1.0 GB for the 32 GDP blocks**. The decode projection streamers can read the same
  `wp` (j-major columns, K-major rows, interleaved tiles) and `wo` tensors: then there is no second copy.
- Decode constants (`GdpDecode`): 156 KB per block.
- State: 217 KB per slot per block (rec 192 KB + conv 25 KB) = 6.9 MB per slot for 32 blocks.
