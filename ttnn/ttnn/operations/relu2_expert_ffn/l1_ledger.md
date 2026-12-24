# L1 ledger: relu2_expert_ffn

Block axes: `m` (rows, `M_BLK`), `k` (L, `KB`), `i` (I: `N1` per core / `I_I` per group), `l` (L out, `L_J`), `e` (expert, `W_DEPTH`).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_meta | 1 (constant: 16 offsets ‖ 16 counts, 128 B) | 1 | {m: none, k: none, i: none, l: none, e: none} | UInt32 | reader | compute | whole kernel | none: read every chunk by compute for the whole kernel |
| cb_x | `X_DEPTH·M_BLK·KB` | `M_BLK·KB` | {m: spans → M_BLK, k: streams → KB, i: none, l: none, e: none} | Float16_b (x is bf16) | reader (mcast landing) | compute | per K-block | depth 2 = double buffer (prep multicasts b+1 while mm1 consumes b); cannot share: live with cb_w*, cb_h_acc. Declared on prep cores too (one descriptor → same address as the senders' landing target); on prep cores it only absorbs the x rounds they receive and holds the writer's expert-table scratch |
| cb_w1 | `W_DEPTH·Lt·N1` (W_DEPTH=3) | `Lt·N1` | {m: none, k: spans → Lt, i: spans → N1, l: none, e: streams → W_DEPTH} | Bfp8_b | reader | compute | per expert | depth 2 = next expert prefetch; live for the whole expert (re-used by every chunk) |
| cb_w2 | `W_DEPTH·I_I·L_J` | `I_I·L_J` | {m: none, k: none, i: spans → I_I, l: spans → L_J, e: streams → W_DEPTH} | Bfp8_b | reader | compute | per expert | as cb_w1 |
| cb_h_acc | `M_BLK·N1` | `M_BLK·N1` | {m: spans, k: streams (accumulated), i: spans → N1, l: none, e: none} | Float16_b (16-bit DEST) | compute | compute | mm1 K-loop | exactly one block: L1-acc needs a fixed address; cannot alias cb_partial (L1-acc interm of chunk c+1 overlaps partial drain of c) |
| cb_a_local | `2·M_BLK·N1` | `M_BLK·N1` | {m: spans, k: none, i: spans → N1, l: none, e: none} | Bfp8_b (spec: a packed bf8) | compute | writer | per chunk | depth 2: compute packs chunk c+1 while the writer's gather round of c is pending; distinct from cb_a_gathered (that one is the multicast landing zone on every group member) |
| cb_a_gathered | `A_DEPTH·S·M_BLK·N1` | `S·M_BLK·N1` | {m: spans, k: none, i: spans → I_I = S·N1, l: none, e: none} | Bfp8_b | writer | compute | per chunk | depth 2: gather of c+1 overlaps mm2 of c (perf lamp: A_DEPTH=1 frees 70 KB for a bigger M_BLK) |
| cb_partial | `M_BLK·L_J` | `M_BLK·L_J` | {m: spans, k: none, i: reduced, l: spans → L_J, e: none} | Float16_b | compute | writer | per chunk | single: the writer drains it right after mm2; owner sum of the same chunk waits on it anyway |
| cb_red_in | `RED_DEPTH·T_OWN·G` | `T_OWN·G` | {m: spans via T_OWN = ceil(M_BLK·L_J/G), k: none, i: G contributors, l: spans via T_OWN, e: none} | Float16_b | writer (remote unicast landing) | compute | per chunk | depth 2: owners publish ready for c+1 before summing c (no stall on the slowest contributor) |
| cb_red_zero | 1 (constant zero tile for TileSum) | 1 | {all: none} | Float16_b | reader | compute | whole kernel | none: required by TileSum for the whole kernel |
| cb_y | `2·T_OWN` | `T_OWN` | {m, l: spans via T_OWN; k, i, e: none} | Bfp8_b (output dtype) | compute | writer | per chunk | double buffer DRAM write vs next sum |
| cb_x_rm (prep) | `2·M_BLK·KB` | `M_BLK·KB` | {m: spans, k: streams → KB, i, l, e: none} | Float16_b (RM in tile-sized pages) | reader | compute | per K-block | prep cores only; read ‖ tilize |
| cb_x_tilized (prep) | `2·M_BLK·KB` | `M_BLK·KB` | {m: spans, k: streams → KB, i, l, e: none} | Float16_b | compute | writer | per K-block | prep cores only; tilize ‖ multicast; cannot be cb_x (multicast source and landing must differ on a sender that also has cb_x) |

## Symbol table

| Symbol | Value (I=7168, L=1536) | Bound / predicate |
|--------|------------------------|-------------------|
| `M_BLK` | 4 | host const; footprint ≤ L1 |
| `KB` | 8 | largest divisor of `Lt` ≤ 8 |
| `S` | 8 | `Lt % S == 0` (validate) |
| `L_J` | 6 | `Lt/S ≤ 8` (DEST) |
| `N1` | 2 | smallest with `It % (S·N1) == 0`, `G ≤ (cores−P)/S` |
| `I_I` | 16 | `S·N1` |
| `G` | 14 | `It/I_I` |
| `T_OWN` | 2 | `ceil(M_BLK·L_J/G)` |
| `W_DEPTH, X_DEPTH, A_DEPTH, RED_DEPTH` | 2 | host consts |

## Footprint (compute core)

`X_DEPTH·M_BLK·KB·2048 + W_DEPTH·(Lt·N1 + I_I·L_J)·1088 + M_BLK·N1·2048 + 2·M_BLK·N1·1088 + A_DEPTH·S·M_BLK·N1·1088
 + M_BLK·L_J·2048 + RED_DEPTH·T_OWN·G·2048 + 2048 + 2·T_OWN·1088 + 128`
= 131 072 + 417 792 + 16 384 + 17 408 + 139 264 + 49 152 + 114 688 + 2 048 + 4 352 + 128 ≈ **892 KB** (Blackhole ~1.4 MB usable).
Scales with `M_BLK`: x, h, a_local, a_gathered, partial, red_in (T_OWN). With `N1`: w1, h, a_*. Weights: fixed per expert.

Prep core: `cb_meta + cb_x (address uniformity) + 2·(2·M_BLK·KB·2048)` ≈ 393 KB.

## Data-movement budget

| Tensor | DRAM crossings | Cross-core traffic |
|--------|----------------|--------------------|
| W1, W2 | 1× per expert (each core reads only its slice) | none |
| x | 1× (prep cores) | multicast to `G·S` compute cores: `Lt/KB` rounds of `M_BLK·KB` tiles per chunk |
| a | 0 (L1 only) | each member multicasts `M_BLK·N1` tiles to its 8-core group per chunk |
| partial y | 0 | `G·M_BLK·Lt` Float16_b tiles per chunk unicast to owners (≈ 2.7 K tiles at M_BLK=4) |
| y | 1× (owners, valid tile-rows only) | none |

Cheapest-traffic split considered: the built I-split is already the DRAM minimum (weights once per expert,
independent of row count). The 2-D M×N split with weight multicast would read weights once per row chunk and
was rejected; a 112-way mm2 K-split would cost 8× the partial traffic of the 14-way grouping.
