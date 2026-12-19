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

## Measured (card lane, 1x2 mesh = heads 0..11; block 0, real text inputs; commit 816b3ba731c)
**Decode accuracy** (device vs fp64 reference fed the same bf16 projections, 300 teacher-forced steps):
S relative error per head max 2.8e-3 / median 1.6e-3 at steps 100, 200, 300 (flat: no drift); p relerr median
1.9e-3, max 1.4e-2 (bf16 output; the max is one small-norm head). Batch 1 and 16 identical. Matches the CPU
emulation of tf32 FPU operands (bounded ~1.6e-3). Conv state bit-exact.

**Decode time** (device profiler, per launch of the standalone program):

| | batch 1 | batch 16 |
|---|---|---|
| device span | 37.2 us | 74 us |
| host-timed per launch | 41 us | 90 us |
| compute, x arrival -> p out (critical path in the fused layer) | ~15 us | ~15 us (one item per core) |
| of which dense (conv, norms, selections) / gates / recurrence (R, G, Winv, U) / output gate+norm | 5.0 / 1.0-2.1 / 4.9 / 4.3 | same |
| state update after p (off the critical path) | 3.1 us | 3.1 us |
| standalone reader: state + conv prefetch before x / projection reads + item build | 15.5 / 1.3 + 4.7 us | 21 / 2.2 + 4.7 us |

The standalone span is dominated by its reader (prefetch staging, the stand-in item build from a DRAM projection);
in the fused block program the prefetch overlaps the projection streaming (~56 us of weights at 512 GB/s) and the
producers write the item tile, so the stage adds ~15 us per GDP layer after the projection (x 32 layers ~0.5 ms
per token). Floors: own DRAM traffic (state read+write, conv) 434 KB per chip per layer at batch 1 = 0.85 us,
13.6 us at batch 16; compute floor of the item math is a few us: the gap is SFPU transcendental work on fp32 tiles
and pack/unpack round trips (13 per item).

**Prefill accuracy** (vs fp32 reference): y relerr 6.0e-3 (T=128), continuation 5.8e-3, state 8.4e-3 (of which
7.7e-3 is chunk_gated_delta_rule itself vs exact math on the same bf16 inputs; phased/Horner variants the same;
exact_state=False 1.0e-2), conv history bf16-exact of the device projection. Projection at HiFi4 (7.5e-4 vs the
exact bf16 product; HiFi2 4.1e-3). Decode continuing from a prefilled state: p relerr median 2.2e-3.
Chunked prefill [0,37)[37,38)[38,40)[40,200) vs one prefill: y 2.9e-3, state 1.7e-3, conv identical.

**Prefill time** (ms per GDP layer per chip, synchronized stage marks):

| T | total | proj | conv | gates | k/v expand | q expand | recurrence | o select | gate+norm | wo |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 3.07 | 0.71 | 0.22 | 0.29 | 0.13 | 0.22 | 1.53 | 0.17 | 0.31 | 0.14 |
| 8192 | 12.45 | 2.71 | 0.72 | 0.74 | 1.12 | 1.47 | 5.36 | 0.52 | 0.96 | 0.40 |

FPU floor (proj + wo at HiFi4, 152 TFLOP/s at 1.35 GHz; recurrence negligible): 0.42 ms at 2048, 1.7 ms at 8192.
The recurrence (in-tree op, 3T serial expanded steps = 96 serial chunks per 1024 tokens) and the TILE re-layouts
of the 3x expansion are most of the gap.

## Measured, round 2 (card lane; commits 3bca30f..89b393c)
**Decode, SFPU on the used rows only** (attempt 9: rows 0..3 for the gate / WY / output-row passes, 4-row gate
expansion, NoC item copies). Expected 15 -> ~11 us on the item's critical path; measured (profiler zones, standalone):
gates 1.0-2.1 -> 1.2-1.5 us, recurrence 4.9 -> 3.5-3.6 us, output 4.3 -> 2.5-2.7 us; dense (conv, norms,
selections) unchanged ~5 us. Standalone device span 37.2 -> 30.8 us (batch 1), 74 -> 69 us (batch 16). Accuracy
unchanged: 300 steps S 2.35e-3 max / 1.63e-3 median at steps 100/200/300.
The lead's ~8 us target is not reached: what is left is the dense stage (conv over the 22 used rows of a full tile +
two l2 norms through matmul/rsqrt ~5 us) and the fp32 HiFi4 matmul passes of the WY solve (~3.5 us).

**Decode as a FusedProgram role** (`role.py`, `kernels/gdp_role.cpp`, `tests/test_gdp_role.py`: feeder multicasts the
landing images of real projections, a sink stands in for the wo streamers):

| | B=1 | B=8 (upc 1) | B=16 (upc 2) |
|---|---|---|---|
| p relerr median / max (incl. the 1+6-bit LoFi rounding) | 3.4e-3 / 9.0e-3 | 3.4e-3 / 1.5e-2 | 3.4e-3 / 1.5e-2 |
| p mean gain vs fp64 (bias) | 0.9995 | 0.9993 | 0.9993 |
| S relerr median after 20-30 steps; conv history | 1.6e-3; exact | 1.7e-3; exact | 1.6e-3; exact |
| landing complete -> p sent (trace, us) | 13.7 | | 14.9 (first item), +15 (second) |

Program-start prefetch (state, conv history) finishes before the landing when the projection streaming takes longer
than it (5 us at B=1; 13-30 us at B=16 with 48 cores sharing DRAM). Since then the layer-independent constants
(cb_cb, cb_cf: 36 KB per core) are resident L1 tensors (`GdpResident`), not read per program: -1.7 MB of DRAM reads
per GDP layer at B=16 (-0.34 MB at B=1).

**In the fused GDP mixer on 4 chips** (tt/fused/gdp_block.py, framework agent; `tt/fused/tests/test_gdp_block.py`
on LANE=all, TP=4, commit 781d9ba, 4 steps): PASS on all 4 chips, update PCC 0.999998+ vs the device model,
0.99999+ vs fp32, gain 1.0000 +- 2e-4. B=1: 74.2 us per program (2.3x its DRAM floor); B=16 (2 users per core):
203.8 us (6.4x). The B=16 gap is the GDP role's serial work after a slow projection delivery (README of tt/fused).

**Prefill expansion rework** (attempt 11, `tests/bench_gdp_expand.py`): q expansion by `repeat_interleave` (only rows
3t+2 matter) and k through ROW_MAJOR from T = 4096. Layer time 3.07 -> 2.97 ms at 2048, 12.45 -> 11.28 ms at 8192
(kv-expand 1.12 -> 0.68, q-expand 1.47 -> 0.44 ms). Accuracy unchanged (y 6.0e-3, chunks vs one-shot 2.9e-3).

## Chunked recurrence kernel (prefill): floor, design, measured
`chunked.py` (`ChunkedGdr`), kernels in `kernels/chunk/`, CPU model `chunked_ref.py` (`chunked_t` is the device's
order of work), tests `tests/test_gdp_chunked.py` (vs fp64 sequential, random inputs with decay spikes, one shot and
continuation), `tests/test_gdp_chunked_diag.py` (phase-1 intermediates vs exact), `tests/test_gdp_prefill.py
--recurrence chunked|op`. Default since commit 9002a92 (`prefill.RECURRENCE`).

Before: prefill ran the delta product as 3T expanded delta-rule steps through `chunk_gated_delta_rule` with TILE
re-layouts around it: at T=8192 k/v expand 0.68 + q expand 0.45 + recurrence 5.19 + o select 0.50 = 6.8 ms of the
11.3 ms layer. The kernel works on the conv op's token layout (`q [T,768]`, `k [T,2304]`, `v [T,1152]`).

**Math** per (head, chunk of C = 32 tokens = L = 96 sub-steps), rows t-major (r = 3t + j, so the sub-step order is
the row order), decode orientation S^T [128 k, 64 v]:
- P1, parallel over (head, chunk) items on the whole grid: N = diag(b) ((Kn Kn^T) * D * strict_lower),
  D[r, r'] = exp(G_r - G_r'); T = (I + N)^-1 is block lower triangular in 32-row tiles: diagonal tiles by recursive
  halving Inv_2k = Inv_k - Inv_k (N * M_k) Inv_k (k = 1 .. 16), the others by block forward substitution;
  W = T diag(b Gamma) Kn, U0 = T diag(b) V, A = Gamma_L I - K~^T W, B = K~^T U0 (K~ = exp(G_L - G) Kn).
- P2, the serial scan on 12 cores (head, v tile): S^T_{c+1} = A_c S^T_c + B_c, S kept exact in fp32 as hi + lo tf32
  parts; emits S^T_c per chunk and the final state into `state.rec[slot]`.
- P3, parallel again: U = U0 - W S^T_c, o_t = Gamma_t (Qn S^T_c) + sum_{r' <= 3t+2} exp(G_t - G_r') (Qn Kn^T) U.

**Floor** (FLOPs per (head, chunk), C = 32): Gram (6 lower tiles) 0.8 M, inverse 1.0 M, W 1.6 M, U 0.8 M, A 3.1 M,
B 1.6 M, P3 3.3 M = 12 MFLOP; T = 8192, 6 heads per chip: 18.5 GFLOP = 0.12 ms at the HiFi4 peak. Measured tile-mm
cost on one core (`tests/probe_gdp_chunk_mm.py`, fp32 HiFi4): 60-82 ns per 32x32x32 tile matmul (81-111 cycles),
so P1's ~170 tile-mm per item are ~12 us of matrix engine time; the scan is 32 tile-mm per chunk per core (2.2 us).

**What the device taught (each a measured failure, fixed):**
- *Unpacker truncation.* fp32 -> tf32 into srcA/srcB truncates (shrinks every value by 2^-11 on average); chained
  passes gave o a -0.4 % gain (relerr 4.5e-3, CPU model with rounding 1e-3). Every fp32 intermediate that is read
  through srcA/srcB again is rounded to the nearest tf32 on the SFPU before the pack (`gc_round_tf32`, `commit(n)`);
  relerr 4.5e-3 -> 2.1e-3.
- *Decay spikes.* Real layers have log decays down to -4e4 per token (the state is wiped). G = cumsum through the
  matrix engine (tf32) then lost G_t - G_t' entirely (exp(+-50) errors on real data). The gate tiles are now built
  on the writer RISC-V in double (`chunk_dm.h gate_tiles_p1/_p3`), the log decay clamped at -60 (exp(-60) = 9e-27),
  and every difference and exp runs on the SFPU in fp32.
- *Doubling is unstable.* The first build inverted I + N by the doubling product prod (I + P^(2^k)) (j-major rows,
  324 tile-mm). With real keys (aligned, b near 1) the powers grow like binomial coefficients: even fp64 lost 5 digits
  and tf32 gave relerr 1e6 on 3 of 6 heads. t-major rows make T block triangular; recursive halving uses true
  inverses of sub-blocks only (CPU model: 3.8e-4 on the same data) and costs 31 tile-mm instead of 324.
- *Reader cost.* t-major rows are a row permutation of the conv output tiles (32 B face rows). 32 B DRAM reads
  straight into place are not 64 B aligned (wrong data); RISC-V copies through volatile pointers took ~70 us per item;
  staged tiles + plain pipelined copies ~15 us, hidden. Per-element divisions in the gate-tile fills cost ~40 us per
  tile; row/column patterns fixed that, and the gate tiles moved to the writer, one item ahead.
- *Host time.* Building the three program descriptors took 0.47 ms per call; they are cached per T with the
  tensor addresses as common runtime args (0.04 ms).

**Measured** (card lane, one chip of the pair; `test_gdp_chunked.py --time`, `test_gdp_prefill.py --time`):

| | T=2048 | T=8192 |
|---|---|---|
| op path: expand + recurrence + select (ms) | 1.96 | 6.82 |
| chunked P1 + P2 + P3 (ms) | 0.68 + 0.37 + 0.43 = 1.48 | 1.74 + 1.34 + 1.07 = 4.15 |
| GDP prefill layer, op -> chunked (ms) | 2.97 -> 2.45 | 11.31 -> 8.29 |
| + gate / RMSNorm in P3's output stage (ms) | 2.27 | 7.45 |
| layer y relerr vs fp64 host (128 tokens), op -> chunked -> + fused norm | 6.0e-3 -> 5.5e-3 -> 5.7e-3 | |
| o relerr vs fp64 sequential (random, decay spikes, T=512 / 2048) | 2.0e-3 / 2.0e-3 | |
| final state relerr | 1.6e-3 | |

P1 profile per item (T=2048): gates 20 us, l2 norm + transpose 16, Gram 6, inverse 26, W/U0 15, A/B 15 = ~100 us
against ~12 us of matrix-engine time: the rest is SFPU passes (exp, rounding), packs and the 4-tile fp32 DST.
Expected at design time: recurrence + layout 6.8 -> ~1.5-2 ms at 8192; reached 4.15 ms.
What is left, by measured cost at 8192: P1 1.74 ms (per-item overheads above), the scan 1.34 ms (each of the 12
cores reads its 64 KB A per chunk: per-core NoC inbound bound; splitting A's rows over 4 cores per head would cut
it ~2x), P3 1.07 ms.
**Gate / RMSNorm fused** (`GDP_FUSE_NORM`, commit 78cdcbe): P3 reads z from the projection and the o_norm tiles,
computes p = o silu(z), the 64-sums of p^2 by one matmul with the ones tile, rsqrt, o_norm, and writes p in bf16
(the wo input). Expected: the 0.95 ms of ttnn ops at 8192 -> ~0.1 ms more in P3; measured layer 8.29 -> 7.45 ms at
8192 (P3 1.07 -> 1.19), 2.45 -> 2.27 ms at 2048.
Prefill layer at 8192 now: proj 2.64 (ttnn matmul, HiFi4), conv 0.64, gates 0.30, P1 1.88, P2 1.45, P3 1.19, wo 0.42.

## Round 3 (decode critical path, prefill under the L1 contract; HOURS rows 16-26)
**Decode role, B=1 critical path** (trace marks, AICLK cycles / 1350 = us; card): hub act ready 6.9, projection DRAM
reads done 32.7 (15.1 MB, floor 29.5), landing complete 33.6, item build 1.3, gate (now while x is built), dense
2.2, recurrence 5.6, output 2.8, p sent 46.7, then wo + CCL to ~53 (device span). Changes: gates / z land first,
K3 moved into the deferred state update, every item's p before the state updates (B=16), q / k l2 norms from the
diagonal of the Gram matrix (dense loses its norm passes; the norms enter as row / column factors: S relerr
1.66e-3 -> 0.80e-3, time neutral). B=16 upc2: 143.2 -> 136 us; with the framework's 2-NOC gather multicast the
landing skew went 13 -> 6 us.
**Binary size vs the kernel-config ring**: the role is 46.7 KB of objects per core at O3; the stock 69 KB ring
cannot hold the next program's binaries, which cost a 15.5 us dispatch gap per GDP program (71.2 us at B=1). The
mesh now opens with the ring enlarged by 64 KB (lead, common.KCFG_EXTRA_KB): 56.7 us. All TRISCs at Os fit the stock
ring (34 KB, gap 0.4 us) but run 1.6x slower (66.2 us); role.py builds O3 when the ring is enlarged, Os otherwise.
**Prefill under the L1 contract** (top 320 KB of every core reserved for decode residents; tests reserve it first):
the ttnn auto matmul config of the input projection shrank its blocks (2.26 -> 3.00 ms at 8192); a 2D-multicast
config with 2-row output blocks (`prefill.proj_program_config`, T >= 1024) runs 1.81 ms (0.503 at 2048).
**Chunked kernel**: K (P1) and Q / K (P3) norms from the Gram diagonals as row / column factors (no l2norm passes,
no transposes; Gram / QK by transposed-in1 matmuls of the raw bf16 tensors); the t-major row permutation by local
one-packet NoC reads (the RISC-V word copies made the P1 reader ~98 us per item, above the compute); the broadcast
gate tiles by a few stores + NoC replication (writer 47 -> 23 us per item). P1 profile per item (T=4096): norm 8.8,
gate 21.7, Gram 5.8, inverse 21.6, W/U0 15.2, A/B 16.1 = 89 us of compute (was 97.5), now the bound.
GDP prefill layer at 8192: 7.63 ms (reserved L1, auto projection) -> 6.38 ms (proj 1.88, conv 0.63, gates 0.28,
P1 1.64, P2 1.31, P3 1.10, wo 0.43; synced parts); chunked recurrence alone 4.15 -> 3.61 ms.

## Round 4 (after the 17:37 session loss)
**One-wave decode role after the gdp_compute.h refactor** (gdp_def_p3db, HEAD 4c98039, card): B=1 56.76 us/program,
update rel err vs the device model <= 1.06e-3, gain 1.00000..1.00005 (fp32 0.99976..1.00018): PASS; B=16 upc2 112.7 us,
rel err <= 1.40e-3, PASS.
**P3 double buffering** (NEMO_GDP_P3_DB=1): no gain (8192: P3 0.95 -> 0.92 ms chunked, 1.07 -> 1.01 in gdp_prefill,
within run-to-run noise; accuracy identical); off. With the GC_EXPT 3 result (no S reads: 1.04 -> 0.68 ms) and LO_BF16
(-16 KB per item: -0.07 ms) P3 is bound by its aggregate DRAM bytes (~350 GB/s marginal), not by read latency.
Remaining byte cuts measured on the CPU model (tf32 operands, decay spikes): W in bf16 o 4.84e-4 -> 5.33e-4
(acceptable, -24 KB per item, needs a rounding pass in the compute-bound P1), U0 in bf16 1.61e-3 (rejected).
**Conv rows** (NEMO_GDP_CONV_ROWS, default since 8b620de, job gdp_convrows2): the decode conv's SFPU passes (3 adds,
silu, tf32 round) only on the rows read later: wave 1 rows 0..15 (VectorMode::R), wave 2 the v rows (rows 0..7 of faces
2, 3 through a faces-2/3 SFPU wrapper; an SFPU iteration covers 4 rows x 8 even or odd columns, so 6 rows need 4
iterations). Updates bit-identical. B=1 two-wave trace: dense 3.0 -> 2.1 us, v conv + U4 2.7 -> 1.3 us, p sent 38.96 ->
37.54 us; per program 50.40 -> 49.20 us (B=1), 112.09 -> 106.15 us (B=16 upc2). What is left after the wave-2 landing at
B=1 (33.4 us): v conv + U4 1.3, output (gate, RMSNorm, o_norm) 2.6, p write 0.2; the state update ends at 42.1 us,
~2 us before the program ends (wo + CCL).

**Runtime slot / n_valid prefill** (NEMO_GDP_RT_HIST, default since 4c0bef9, job gdp_rt4 on f166930): EntryCopy conv /
rec state <-> pool bit-exact (others untouched); ConvTail n_valid 1..128 bit-exact vs host; RT vs legacy bit-exact from
zero and over continuations [0,37)[37,38)[38,40)[40,140)[140,173) and [0,128)[128,129)[129,300); bucket-padded T=320
vs 32-padded: state 5.3e-4 (tol 5e-3); new n_valid / start / slot compile 0 programs (legacy: 7).

**B=16 upc2 decode breakdown** (gdp_convrows2 trace, 106.15 us/program; floor 45.5 us = weights 32.0 + state 13.6):
hub to activation ready 27.9; wave-1 projection + gather to the GDP landing 46.8; GDP compute 46.8 -> 72.1 (2 items, 12.6
us each: gate 1.0-1.8, dense 2.0, recurrence 5.1, v conv + U4 1.5, output 2.5; no input waits); p -> wo landing 12;
wo 3.3; CCL tail. State prefetch done at 29.8 (max 42.9), writes after p: off the critical path.

**Interleaved items** (NEMO_GDP_ILV, default after gdp_ilv on 398b329; two waves): a core's items run section by section
in turn (gate, gate, conv, conv, sel, sel, R/G, R/G, NA, NA, X, X, Winv+M, ..., v conv, U4, output 1, output 2 per item).
Updates bit-identical to ILV 0. B=16 upc2 105.91 -> 103.57 us/program; landing -> item 1's p 25.3 -> 22.6 us
(recurrence for 2 items 8.3 vs 10.2 us). Less than the -6..-8 estimated: the sections are SFPU bound, so there is little
pack / unpack latency to hide. Item 1's gate waits for the x build (0x604, 3.5 us after the landing). CBs +60 KB per
core at upc 2 (359 -> 419 KB). B=1 (one item) unchanged: 48.96 us.

**Padding vs the fp32 golden** (gdp_padgold2, 93604ef, test_gdp_rt 3b; final state from zero, max over heads of the
state rel err vs reference/model.py): [0,288) unpadded 7.649e-3, padded to 320 / 640 / 1280 rows 7.629e-3 / 7.629e-3 /
7.606e-3; [0,64) 8.487e-3 -> 8.446e-3 at every padding; [0,300) at 320 rows 8.488e-3, 640 / 1280 8.175e-3. Legacy (host
row mask) and RT (kernel zeroing) identical; conv state identical. Pad rows change the state at the 1e-4..5e-4 level
(rounding: the padded state is never further from fp32), they do not leak into it. The CPU chunked model (tf32 operands,
conv-tail k / v in the first 3 pad tokens, g = beta = 0) gives bit-identical states at T = n, 320, 640. So greedy decode
diverging after a padded prefill compares two equally accurate states (rel diff ~5e-4 against an error of ~8e-3 each);
judge it by KL against the fp32 golden, not by padded vs unpadded agreement.

**Prefill conv chunk** (gdp_convchunk2, 2ffc067; default 64 since c9937d3): qkv_causal_conv1d_silu outputs bit-identical
for every channel_chunk_size; ms at 8192 / 2048: 384 0.563 / 0.171, 192 0.550 / 0.152, 128 0.527 / 0.147, 96 0.519 /
0.144, 64 0.483 / 0.135; 704..1408 slower, 2112 does not fit L1.

**B=16 hub, ring and parallel relays** (all B=16 upc2, card lane; us/program). Ring blocks with the default hub
(gdp_ring): 16 103.41, 24 106.40, 32 105.91, 40 105.88; streamer DRAM reads end 43.1 / 38.4 / 34.1 / 34.6, projection
outputs ~42-43 in every case (compute bound after the activation). Hub v2 (NCF_HUB_REDUCER=1 + NCF_HUB_GAMMA_LATE=1,
gdp_hubring, b7402ad): activation at the streamers 27.9 -> 19.6 us, projection outputs 0x281 med 43.3 -> 36.7 (ring 16)
/ 34.7 (ring 24), but the GDP landing mark 0x603 only 47.7 -> 47.4 / 46.3 and the program 103.28 -> 102.57 / 102.83.
Parallel relays (NCF_GDP_RELAYS=6, c8d4a15, gdp_relays / gdp_relays2; one free relay core per head column, wave 1 on
BRISC, wave 2 on NCRISC): accuracy identical, B=1 unchanged (49.09 vs 49.08); expected -6..-9 us at B=16, measured
102.75 -> 103.16 (noise). Wave-1 sends end 38.2 (1 relay) vs 36.7 (6), wave 2 39.8 vs 41.8.
**What gates the GDP landing** (gdp_relays2 full trace): not the relays. 0x602 (the reader's fp32 state + conv history
reads, issued at 0x601 = 2 us) med 46.6 max 50.5; the landing wait 0x603 returns 0.02 us after it. The landed
projection waits 7-10 us for the reader's own state reads, which end near the DRAM floor (45.5 us: the weight stream
shares the DRAM; with the default hub and ring 16 the state was in at 29.8). The compute needs the state first at r1;
gates + conv + sel (7.8 us at upc 2) are held behind it. Opt-in NEMO_GDP_STATE_BR=1 (45f5835): the BRISC (idle until
the first p) reads the states (mark 0x608), the NCRISC only the conv history and head constants. Expected landing at
~37-41, r1 at ~47-48 instead of 54.4, up to -6.5 us at GDP end. Job gdp_statebr.
gdp_statebr (45f5835; updates bit-identical in every config): STATE_BR 0 102.83, STATE_BR 1 104.92, + relays 6 103.51
us/program (B=1 49.19 vs 49.27). The BRISC's states are in at 12.4 us (0x608 med), but the NCRISC's remaining few KB
(conv history + head constants) still end at 48.0 (0x602) and the landing wait 0x603 follows them: the NCRISC's NoC
DRAM reads queue behind the weight stream, the BRISC's do not. The early state bytes slow the weights (projection
0x280 31.3 -> 33.9, 0x281 35.3 -> 37.8). STATE_BR: a miss (expected up to -6.5 us at B=16, measured +2.1); stays off. Opt-in NEMO_GDP_PRE_BR=1 (0dedf46, two waves): the BRISC
reads the conv history and head constants and sets a local semaphore (0x60A); the NCRISC keeps the states tagged trid 1
(out of the weights' way, ending near 46), barriers its landing reads on trid 2 and pushes the states after wave 1's x
(0x609). Expected landing ~38-40, r1 ~47 instead of 54.6: ~-7 us at B=16. Job gdp_prebr.
gdp_prebr (0dedf46; B=16 upc2, hub v2, ring 24; updates bit-identical in every config, PASS): PRE_BR 0 102.78, PRE_BR 1
96.81 (-5.97 us; expected ~-7), PRE_BR 1 + relays 6 93.93 (-8.85), PRE_BR 1 + STATE_BR 1 99.73; B=1 49.11 -> 49.04.
PRE_BR 1, relays 1: the BRISC's conv history / head constants in at 15.7 (0x60A med), landing 0x603 med 46.2 -> 40.2,
states pushed at 43.7 (0x609), sel done 53.9 -> 48.1, item 1's p 69.0 -> 63.1, CCL end 90.3 -> 82.5. With relays 6
the landing moves to 34.0 (max 36.5 vs 44.8): the parallel relays pay once the landing is not held by the reads;
item 1's p 56.9, CCL end 77.3. Opt-in until the whole-step runs (B=1 32K, B=16) and after the RC freeze.
