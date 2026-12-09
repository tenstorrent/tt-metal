# Operation Design: matmul_reduce_scatter

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (2D-multicast matmul + bidirectional-ring reduce-scatter SUM over Fabric 2D) |
| Goal | Each device multiplies its K-slice `A[g] @ W[g]`. The group of G devices along `cluster_axis` sums the partials and scatters the sum, all in **one** `ttnn.generic_op` dispatch. A piece of the output is sent as soon as its partial is complete, so the ring transport hides under the matmul. |
| Math | `P = Σ_{g∈group} A[g] @ W[g]`; `out[p] = P[..., p·M/G:(p+1)·M/G, :]` (scatter_dim −2) or `P[..., :, p·N/G:(p+1)·N/G]` (scatter_dim −1). The output is bf16. |
| Prescribed algorithm | `references/mrs-algorithm-proposal.md` + `references/mrs-ring-design.md`: the bidirectional ring (the ttnn op's RingBalanced schedule), ports on a **column strip** (x = gx−1), and the matmul on the (gx−1)×gy rectangle cut into two halves, one per direction. The chunk count C and where the adds run are knobs of the one kernel. The Line schedule is used when topology = Linear. |
| References | `references/mrs-algorithm-proposal.md`, `references/mrs-ring-design.md`, `references/fused-ccl.md`, `references/blackhole-fabric.md`, `references/blackhole-ccl-kernels.md`, `eval/prompts/matmul.txt` (2D multicast blocking), `ttnn/cpp/ttnn/operations/experimental/ccl/matmul_reduce_scatter_prefill/` (schedule `device/matmul_reduce_scatter_prefill_planner.cpp:74-152`, in-DEST finish `device/kernels/matmul_reduce_scatter_prefill_compute.cpp:172-213`, port sender `device/kernels/matmul_reduce_scatter_prefill_port_sender.cpp:96-213`), fabric examples on commit `1739c78a867` (`ttnn/ttnn/operations/examples/fabric_ring_exchange/`, `fabric_reduce_scatter/`, read with `git show`), perf-calculator runs in `ttnn/ttnn/operations/matmul_reduce_scatter/perf/` and `dm_estimates.json` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor (mesh) | yes | per device (…, M, K), rank 2-4, all leading dims 1, TILE, DRAM interleaved | — | RT (address) |
| weight | ttnn.Tensor (mesh) | yes | per device (K, N), TILE, DRAM interleaved | — | RT (address) |
| cluster_axis | int | yes (kw) | {0, 1}; the axis size G must be ≥ 2 | — | host (selects the peers) |
| scatter_dim | int | no | {−2, −1}; −2 needs M % (32·G) == 0, −1 needs N % (32·G) == 0 | −2 | CT (`SCATTER_ROWS`) |
| topology | ttnn.Topology | no | Linear, Ring (Ring needs G ≥ 3, a wrap link and a fabric config that wraps cluster_axis; a G = 2 Ring runs the Line schedule) | Linear | CT (`SCHEDULE` = RING / LINE) |
| num_links | int or None | no | 1 ≤ L ≤ usable links on every hop of the group (`ttnn.get_forwarding_link_indices`); None = all usable | None | host (port count) + CT `NUM_LINKS` |
| compute_kernel_config | ttnn.ComputeConfigDescriptor | no | any fidelity. `fp32_dest_acc_en` is a **floor**: the matmul kernel always compiles with fp32 DEST, because the cross-chip adds run in its DEST | HiFi2, fp32_dest_acc_en=True | CT (fidelity), kernel config |
| memory_config | ttnn.MemoryConfig or None | no | interleaved (DRAM or L1); sharded raises ValueError | DRAM interleaved | host |

Import-time defaults reference `from ttnn.operations.ccl import Topology` (not `ttnn.Topology`). `scatter_dim` is canonicalized to the negative convention before the support check (−2 / −1; a positive index is converted with `dim - rank`).

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | A: (…, M, K), leading dims 1, rank 2-4. W: (K, N). K of A == K of W. The shapes are identical on every device. |
| Dtype | A: bfloat16 (Phase 0; TARGET adds bfloat8_b). W: bfloat16 or bfloat8_b (TARGET adds bfloat4_b). |
| Layout | TILE |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | scatter_dim −2: (…, M/G, N). scatter_dim −1: (…, M, N/G). Leading dims as A. |
| Dtype | bfloat16 always |
| Layout | TILE |
| Memory | memory_config (default DRAM interleaved), allocated on every device before dispatch |

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. The cross-chip combine follows `references/fused-ccl.md`: the group axis is a dependent axis that the caller has already split. Its combine is the Phase 0 scheme, not a later scheme-change.

### Vocabulary (used everywhere below)

| Term | Definition |
|------|-----------|
| G, p | Group size along cluster_axis, and this device's position in the group (p = c for axis 1, p = r for axis 0). |
| Block r | Chip r's share of the output, in tiles: `(Mt) × (Nt/G)` for −1, `(Mt/G) × (Nt)` for −2. `blk_rows × blk_cols`. |
| Long side | The longer tile side of the block. If cols ≥ rows it is the columns (`along_cols = blk_cols ≥ blk_rows`). |
| Piece (h, ch) | Block r is cut along its long side into `2·C` contiguous strips, with an uneven split as in `_split` (`mrs_ring.py:62-64`): strips `0..C−1` are half h = 0 (East), strips `C..2C−1` are half h = 1 (West). The same cut applies to every block and every chip. A piece of owner o is `(o, h, ch)`. |
| Half rectangle H_h | The matmul cores that compute half h of every block: rect rows `y ∈ [0, gy/2)` for h = 0 and `[gy/2, gy)` for h = 1, with x ∈ [0, gx−1). On a Blackhole p150 (11 × 10 worker grid) each half is **10 wide × 5 tall = 50 cores**. |
| Strip | Column x = gx−1 (10 cells). It holds the 2·L port cores; the other `10 − 2L` cells are spare. |
| Orientation | How a piece maps onto a half. `M_ON_Y`: the 5 core rows split the piece rows and the 10 core columns split the piece cols. `M_ON_X`: the 10 columns split the rows and the 5 rows split the cols. Each split is `ceil` whole tiles per core (`_tile`, `mrs_ring.py:67-74`). One orientation is used for the whole call (host picks the one with the fewest summed tiles per core, then the smaller resident footprint). |
| Core extent | `(core_m, core_n)` of core (x, y) in a piece, from the uneven ceil split. It can be 0 (empty core). It is a **pure function** `core_extent(piece_rows, piece_cols, orientation, x, y)` in one shared header, used identically by host, matmul kernels and port kernels. |
| Step t, direction sign | Ring: on chip s, step t ∈ [0, G) of half h (sign = +1 for h = 0 East, −1 for h = 1 West) computes owner `o = (s − sign·(1+t)) mod G`. At t = 0 the chip **starts** the chain, at 1 ≤ t ≤ G−2 it **relays**, at t = G−1 (o = s) it is the **final** (owner) chip. Within a step the C chunks run in order. |
| Line slot | Linear (and G = 2): piece of owner b on chip p. If p < b it travels East, chain 0→…→b, slot = p, start if p = 0. If p > b it travels West, chain G−1→…→b, slot = G−1−p, start if p = G−1. If p = b it is final, with arrivals from p−1 (if p > 0) and p+1 (if p < G−1). Order: slot ascending, ties farthest owner first, own block last. Both halves use the same order, and a half's pieces may go either direction. |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| group (G devices, cluster_axis) | **dependent**: P sums over it, and the caller has already split it (each chip holds one K-slice) | none (the caller fixes G) | G = mesh axis size | `mesh_device.shape[cluster_axis]` | one chip per member. The combine is the ring (or line) chain over the fabric. | — (the combine is Phase 0) |
| owner block (scatter axis, G blocks) | **independent** in the output, but each block's partials must traverse the chain → it sets the transport order | none: block = 1/G of the scattered dim | fixed by G | host `plan.blk_rows/blk_cols` | every chip computes every block. Step t (or Line slot) fixes the order. | — |
| half (direction) | **independent**: halves h = 0/1 are disjoint output tiles | `halves` | 2 | host constant `HALVES = 2` | half h → rectangle H_h (50 cores). Ring: h = 0 East, h = 1 West. | 1 = the one-direction ring (a setting, rejected below) |
| chunk (long side of the half) | **independent**: chunks are disjoint output tiles. They set how soon a piece can be sent. | `C` (chunks per half) | `choose_chunks` (below) ∈ {1, 2, 4}, clamped up by the L1 cap | host `plan.C` → RT arg `num_chunks` | all cores of H_h work on every chunk. Chunks run in sequence. | knob-turn |
| M (piece rows) | **independent** for the matmul | `core_m` (per-core rows of a piece) | `ceil(piece_rows / lines_M)`, lines_M = 5 or 10 by orientation | host `core_extent` → per-piece RT table | split over a half's M lines (A-lines share rows) | knob-turn (orientation) |
| N (piece cols) | **independent** for the matmul; **reuse-shared** operand W along M lines | `core_n` | `ceil(piece_cols / lines_N)` | host `core_extent` | split over a half's N lines (W-lines share cols) | knob-turn |
| K (contraction, local) | **dependent** (the matmul accumulates over it). It is kept whole per core: the sum runs sequentially in DEST / spill. | `kb` (K tiles per K-block) | largest divisor of Kt that fits the L1 budget after residency (often = Kt, one K-block, no spill) | host `plan.kb` → CT `IN0_BLOCK_K`, RT `num_k_blocks` | not split across cores. Splitting K across cores is rejected below. | knob-turn (kb) |
| A operand (rows × K) | **reuse-shared** along a half's N lines; for −1 also across all owners (A does not depend on the owner) | residency `A_mode` ∈ {CALL, STEP, STREAM} | −1: CALL if it fits, else STREAM. −2: STEP if it fits, else STREAM. | host `plan.A_mode` → CT | one A-line sender per M line reads A from DRAM and multicasts it along the line | knob-turn |
| W operand (K × cols) | **reuse-shared** along a half's M lines; for −2 also across all owners (W does not depend on the owner) | residency `W_mode` ∈ {CALL, STEP, STREAM} | −2: CALL if it fits, else STREAM. −1: STEP when the chunks cut rows (W is then chunk-invariant) and it fits, else STREAM. | host `plan.W_mode` → CT | one W-line sender per N line reads W and multicasts it along the line | knob-turn |
| fabric send unit | the amount per send. Per fused-ccl.md this is a **block factor**. | `pkt_tiles` (bf16 tiles per packet) | `min(get_tt_fabric_max_payload_size_bytes() // 2048, core tiles of the piece)`: 7 under the production config, 2 under the default | host from `ttnn.get_tt_fabric_max_payload_size_bytes()` → CT `PKT_TILES` | each port packs one matmul core's piece tiles into packets | knob-turn |
| links | **independent** traffic split | `L` = num_links | the caller's value, or all usable | host | port (d, l) serves matmul cores with `core_index % L == l` | knob-turn |

**Every knob is a parameter.** C, kb, orientation, residency modes, depths, pkt_tiles, L, the grid and the port cells are all derived once on the host in `plan = make_plan(...)`. Every CB size, loop bound, runtime-arg table and semaphore count is computed **from `plan`**. No kernel holds a literal block or core count.

#### `choose_chunks` (Phase 0 host rule)

Phase 0 keeps the spare strip cells idle (see Regimes). The proposal's per-case C table is calibrated for **spare cells working as matmul cores**. With spare cells idle the calculator ranks C differently: at C = 4 a 20×7 piece tiles badly onto a 10×5 half. So Phase 0 uses the proposal's *rule* rather than its table:

1. For each `C ∈ {1, 2, 4}` (never more than 4) with `2C ≤ long side`:
   - `t_mm(C) = Σ_{pieces of one half} max_core_tiles(piece) · Kt · cyc(fidelity, dtypes)`, the whole-tile matmul critical path;
   - `t_dram(C) = bytes read per chip under the residency the plan gets at that C / DRAM rate`. This charges the re-reads of the streamed operand: chunks cut along the rows of a −1 block re-read W.
2. Take `C* = argmin max(t_mm, t_dram)`. Values within 3% are ties, and a tie goes to the **larger** C, because the first send starts earlier.
3. Clamp up: `C = max(C*, C_L1)`. `C_L1` is the smallest C whose per-core piece footprint passes `fits_l1` (Mechanism caps).

The rates come from `eval/ccl_sol.py`'s system constants. A private module override, `_PLAN_OVERRIDES` (keyed `"C"`, `"kb"`, `"orientation"`, `"spare_mm_cores"`, `"adder_cores"`, `"finish_lag"`, `"D_land"`), lets the perf rounds pin any knob per case without changing the signature. On the 18 production shapes and the perf-focus case this rule reproduces the calculator's best idle-spare C:

| Case | Rule's C (spares idle) | Calc (idle spares) | Proposal C (spare cells working) |
|------|------------------------|--------------------|----------------------------------|
| perf-focus 640×2048×7168 −1 | 2 (12 tiles per core at C 1, 2 and 3; 16 at C 4) | C1 126.4, **C2 98.4**, C4 123.2 µs | n/a (calc with spares: C4 97.3 µs) |
| deepseek_v3_o_proj | 2 | C1 183.2, **C2 178.3**, C4 228.0 | 1 (170.3 with spares) |
| kimi_k3_o_proj / k31 | 2 | C1 146.4, **C2 137.2**, C4 174.4 | 4 (135.1) |
| glm53_dense_ffn_down_packed2 | 1 (20 vs 24 vs 32 tiles per core) | **C1 245.2**, C2 266.1, C4 342.0 | 4 (225.1) |
| kimi_k27_dflash_fc / dspark | 2 | C1 120.4, **C2 87.8**, C4 109.5 | 4 (86.4) |
| mimo_v26_flash_mlp_down | 1 | **C1 234.1**, C2 258.6 | 1 (234.1) |

Command: `python3 .claude/tools/perf_calculator/opgraph.py <case>.json .claude/tools/perf_calculator/opgraph_examples/mrs_ring.py --opt algo=ring --opt chunks=C --opt add_on=workers --opt add_cores=0 --opt strip=col --opt spare=idle`. The perf-focus problem file is `perf/perf_focus_ring.json`. When the spare-cell regime is built, the host switches to the proposal's table and the knob carries it.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_weight_window (−1) / cb_act_window (−2), the streamed operand | `D_stream` | 2 K-windows | The multicast of K-block k+1 (or the next piece's first window) overlaps compute on K-block k |
| cb_act_window (−1, CALL/STEP), cb_weight_window (−2, CALL), the resident operand | none: capacity = the exact resident slab set | Σ slabs | Residency. It is refilled by credit only (see Block schedule). |
| cb_finished | `D_fin` | 2 piece slots | The port drains piece i while the matmul computes piece i+1 |
| cb_landing_fwd / cb_landing_bwd | `D_land` | `min(arrivals per core per call, floor(L1 left / (P_land·2048)))`: on every production shape this is **all** arrivals, so credits never block | A remote chip can run up to D_land pieces ahead. Below the arrival count, credits flow upstream. |
| cb_port_stage | `D_stage` | 8 packets | Port reader fills packet k+1 while the sender's fabric slot drains packet k (ttnn uses 2·4 packets: `..._program_factory.cpp:502-503`) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST capacity with fp32 DEST (`DEST_AUTO_LIMIT`, `dest_helpers.hpp:103`) | out_subblock_h × out_subblock_w | The subblock is chosen by the matmul auto-tuner (largest h·w ≤ limit that divides core_m × core_n). The block size (core_m × core_n) is the knob, not the subblock. | Assert at `matmul_block_helpers.inl:158` / DEST overwrite |
| Fabric max payload (`ttnn.get_tt_fabric_max_payload_size_bytes()`) | pkt_tiles | `min(payload // 2048, core tiles)` | Packets that exceed the channel buffer corrupt the router |
| Landing slot size | per-core piece tiles ≤ `P_land` | `P_land = max over pieces of core_m·core_n`; every arrival occupies exactly P_land pages | Slot overlap between arrivals, which gives wrong sums |
| Per-core piece tiles (L1) | `core_m·core_n ≤ P_cap` (P_cap from `fits_l1`) | Raise C (`C_L1`). If the shorter side alone exceeds the cap (2C = long side and still too big), also cut the piece along its short side (`C_short` > 1, a second chunk factor, Phase 0 = 1 on every listed shape) | L1 OOM, which is a correctness failure |
| Resident slab set | A_mode / W_mode | Predicate `fits_l1(plan)`. Fallback is STREAM. | OOM |
| Streamed K-window | kb | Largest divisor of Kt with `D_stream · kb · core_ext · tile_bytes` inside the budget. The floor is kb = 1, which is always bounded. | OOM |
| Matmul core cap (di/dt, perf-calculator SKILL "Matmul work uses at most 110 cores") | matmul cores | rectangle (gx−1)·gy ≤ 110 (100 on BH) | Current-step limit |
| Strip length | 2·L ≤ gy | ValueError if num_links > gy/2 (never on BH: L ≤ 2 discovered) | Ports do not fit |
| Arrival / ready / credit counters (uint32 global semaphores) | arrivals per call | Re-armed to 0 at the end of every call | Wrap is not reachable within one call |
| G (fixed-width schedule tables in RT args) | G·C·2 entries per core | G ≤ 32 (host assert) | RT-arg overflow |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1 Ring, adds folded into matmul DEST** | built | topology == Ring and G ≥ 3 | piece = (block / 2C) on a 50-core half. Per core: core_m × core_n output tiles × Kt. | Minimum per chip: A once, W once, the output block once, and (G−1)/G of the block-pair over the links (each half travels G−1 hops). Actual: A crosses DRAM once (−1 CALL: each half reads only its rows when the halves cut rows, or both halves read all rows when they cut cols, so ≤ 2×). W crosses once (−1, every piece's columns read once; −2 CALL). Output written once. Link bytes are minimal. | Larger C = more, smaller sends: the first send starts earlier, at the cost of more per-send fixed cost and worse whole-tile tiling. Larger kb = fewer spill/reload passes and fewer multicast handshakes per piece. |
| **R2 Line schedule** | built | topology == Linear, or (Ring and G == 2) | same piece | Link bytes `Σ_b (b + (G−1−b))` piece-hops = G(G−1) half-blocks per direction-pair, the same as the ring. DRAM is as in R1. | as R1 |
| **R-res (operand residency)** | built | `fits_l1(plan with A_mode/W_mode = CALL/STEP)` | resident slabs: Σ_ch core_ext_ch × Kt | Owner-invariant operand crosses DRAM once per half (≤ 2× per chip) | — |
| **R-stream (bounded fallback)** | built | `not fits_l1(resident)`. Required: arbitrary M, N, K with bounded L1. | K-windows of kb, depth D_stream | The owner-invariant operand is re-read once per piece that uses it: A up to G·C× (−1), W up to G× (−2). This is the cost of bounded L1. | Larger kb means fewer handshakes. The re-read count does not change. |
| R3 spare strip cells as extra matmul cores | **deferred**: the first perf refinement. Positive reason: the calculator gives ≤ 8% over the best idle-spare C (deepseek 183.2 → 170.3 µs, packed2 245.2 → 225.1 µs, perf-focus 98.4 → 97.3 µs) and does not model the lost multicast. The prompt orders a device measurement before keeping it. Reachable: every matmul core already runs from per-piece `core_extent` tables, and a spare cell is a matmul core whose A/W line groups have size 1 (it reads its own operands). The host only re-partitions the piece (a column strip of the piece for the 10−2L spare cells). | `spare_mm_cores = 10 − 2L` | piece split: rectangle part + spare-cell strips | +unicast reads of A rows / W cols for the spare cells (not multicast) | Up to 10% on matmul-bound shapes (proposal) |
| R4 adds on dedicated adder cores (4 strip cells) | **deferred**: a knob-turn. Positive reason: at equal C the calculator gives ≤ 0.5% (perf-focus C4 97.28 vs 96.86 µs, dflash 86.81 vs 86.39, kimi_k3_o_proj 135.55 vs 135.13, q_a rows 42.15 vs 41.70), inside the ±10% tie band, while it needs a second pipeline (fp32 partial hand-off to the adder, landing on the adder). Reachable: the arrival landing, the add and the send hand-off are separate block operations (`finish_piece`), so moving `finish_piece` to adder cores changes where `cb_landing_*` lives and adds one fp32 hand-off CB. | `adder_cores = 4` | same pieces | +1 fp32 partial NoC transfer per relay/final piece | Adds no longer stall the matmul when an arrival is late |
| R5 deferred finish (lag) | **deferred** (stall-shadow, see Perf lamps). Phase 0 finish_lag = 0: when the arrival has not landed, the core waits with the subblock in DEST. Lag = 1 packs the fp32 partial to `cb_partial_hold`, starts the next piece, and finishes afterwards (ttnn `entry_finish_plan`, `planner.cpp:525-552`). | `finish_lag ∈ {0,1}` | same | +2·P fp32 tile moves per lagged piece | hides late arrivals behind the next matmul |
| R6 direct send (each partial straight to its owner, the owner adds G) | **rejected** (hedge only): it is +17% on DFlash/DSpark (proposal). It is built *instead of* the ring, not on top of it, so it is a dead end unless the device shows the per-hop relay cost dominates. The perf report must record that evidence first. | — | — | same link bytes, more hops per send | — |
| R7 one-direction ring | **rejected**: +79% worst / +21% median (ring-design table). It is `halves = 1` of this kernel. | — | — | — | — |
| R8 K split across cores (combine partial sums on-chip) | **rejected**: the independent axes (2C pieces × 50 cores) fill the grid, and a K split adds an on-chip combine on top of the cross-chip one | — | — | +NoC partial traffic | — |
| R9 row strip (ports on the top row, as the ttnn op) | **rejected**: calc +18.7% median / +26% worst with idle cells (proposal "Why each choice") | — | — | — | — |

**Regime selection** (host, exact):

```
schedule = RING if (topology == Ring and G >= 3) else LINE
inv, var = (A, W) if scatter_dim == -1 else (W, A)       # owner-invariant / owner-varying operand
# chunks cut along the block's long side; `var` is chunk-invariant iff that side belongs to `inv`
#   (-1: chunks cut rows; -2: chunks cut cols)
inv_mode = CALL if fits_l1(inv=CALL, var=STREAM, kb=min(Kt, 8)) else STREAM     # owner-invariant residency first
var_mode = STEP if var_chunk_invariant and C > 1 and fits_l1(inv=inv_mode, var=STEP, kb=min(Kt, 8)) else STREAM
kb       = largest divisor of Kt with fits_l1(inv_mode, var_mode, kb)            # coarsest K-block that fits
```

The owner-invariant operand gets residency first, because it is the one reused G times. STEP only pays when C > 1: with C = 1 a step has one piece, so STEP == STREAM.

`fits_l1` evaluates the total in `l1_ledger.md` against `budget = min(l1_bank_size − 64 KiB headroom, device L1 available to programs) − output-in-L1 bytes`. Which input lands in which regime: q_a cols, o_proj, the 640-row FFN downs and DFlash take A = CALL (resident activation). The MiMo cases take W = CALL (C = 1, so A streams). The q_a rows take W = CALL and A = STEP when C > 1. The packed4 shapes (Kt = 264 / 96, 2560 rows) take STREAM for the owner-invariant operand when its slabs exceed the budget. **Regime-pinned tests are required** (acceptance test `test_regime_*`): a shape forced to STREAM (long K) and a shape that is CALL-resident, both checked, because residency depends on the device's L1 budget.

### Traffic ranking

Candidate splits per chip, ranked by bytes crossing each tier. The ranking is structural, on paper.

| Split | DRAM crossings | Cross-core / fabric | Verdict |
|-------|----------------|---------------------|---------|
| **Pieces (2C per block) × 2D grid per half; ring chain over the group (chosen)** | A ≤ 2× (CALL), W 1× (−1 streamed per piece, every column once) / 1× (−2 CALL), out 1× | Multicast: A along N-lines, W along M-lines. Fabric: (G−1) half-blocks per direction per chip (the minimum for RS). Ports pull P tiles per piece per core over the NoC (1 pass). | **chosen**. It is the cheapest-traffic split and keeps L1 bounded via C and kb. |
| Same, residency off (R-stream) | A up to G·C× (−1) / W G× (−2) | same | Fallback only (needed for bounded L1) |
| Direct send (R6) | same DRAM | same link bytes. 2-hop routes for the antipodal chip. The owner adds G−1 arrivals. | Ties on matmul-bound shapes, −17% on DFlash |
| Split the group's dependent axis differently (all-reduce then slice) | same DRAM | 2× link bytes | rejected (dead end) |
| K split on-chip (R8) | same DRAM | +on-chip partial traffic P·(splits−1) per piece | rejected |

**Operand-reuse check** (every operand against the chosen split):

| Operand | Varies along the core split? | Result |
|---------|------------------------------|--------|
| A | No along N-lines, and no along owners for −1 | Broadcast: multicast along the N-line. For −1, call-resident across owners. |
| W | No along M-lines, and no along owners for −2 | Broadcast: multicast along the M-line. For −2, call-resident. |
| arrivals | 1:1 per core (same core on the neighbour chip computes the same tiles) | Lands directly in the consumer core's L1. No local re-distribution. |

**Stall-shadow check.** Two waits block a core on something it does not produce.

- *The arrival wait (relay/final pieces).* The next piece's matmul does not depend on it. Reordering is legal because the add is a commuting sum: finishing piece i after piece i+1's matmul does not change any value (the same fp32 adds in the same order). That reorder is the `finish_lag` knob. Phase 0 = 0: the chain step order (start pieces first, own block last) already puts ≥ 1 full piece of matmul between an upstream send and the local need. The calculator shows no exposed wait on matmul-bound shapes.
- *The first multicast of the resident operand.* Phase 0 overlaps it by issuing the streamed operand's first window concurrently on the other NoC.

The fp32 order is fixed regardless of lag, so neither reorder changes precision.

### Block schedule

Logical schedule per chip, per half h (reader, compute, writer and port kernels run asynchronously). `items(h)` is the ordered piece list: Ring by step t then chunk, Line by slot. Each item carries `(owner, ch, role ∈ {START, RELAY, FINAL}, n_arrivals ∈ {0,1,2}, dir_out)`.

```cpp
load_resident_operand(h);                                 // A slabs (-1 CALL) / W slabs (-2 CALL): DRAM -> line multicast, once per call
for (uint32_t item_idx = 0; item_idx < num_items_this_half; ++item_idx) {   // num_items = G*C (Ring) / G*C (Line)
    stream_operand_block(item_idx);                       // per K-block: streamed operand DRAM -> line multicast; resident: credit-only re-push
    matmul_piece(item_idx);                               // core_m x core_n x Kt, fp32 DEST, K-blocks of kb
    finish_piece(item_idx);                               // last K-block: wait arrival(s), DEST += arrival(s) (fp32), pack bf16 -> cb_finished
    if (role == FINAL) store_piece(item_idx);             // cb_finished -> output DRAM
    else              send_piece(item_idx);               // port: pull from cb_finished, fabric packets -> neighbour's landing slot (+atomic inc)
    land_piece(item_idx);                                 // receiver side: arrival counter -> CB credit for the next finish_piece; free slot -> credit upstream
}
```

| Block operation | Block shape | Resident across it | Intended frequency of inits / multicast / barriers |
|-----------------|-------------|--------------------|---------------------------------------------------|
| `load_resident_operand` | per core: Σ_ch core_ext_ch × Kt tiles (A: core_m rows; W: core_n cols) | Becomes resident for the call (STEP for −2 A: per step, reused across the C chunks of that step) | One multicast round per K-window per slab, once per call (or per step). One DRAM read barrier per `batch` tiles (16 with 20 line senders, 32 with 10; DM sweep). |
| `stream_operand_block` | kb × core_n (W, −1) / core_m × kb (A, −2) per K-block; the sender reads the line's tiles | D_stream windows in flight | One multicast round per K-block. Read barrier every `batch` tiles. Resident operand: `cb_reserve_back`/`cb_push_back` credits only, with zero NoC traffic. |
| `matmul_piece` | core_m × core_n output, Kt/kb K-blocks | the resident operand; the spill CB when Kt/kb > 1 | `matmul_block` once per piece (it issues `matmul_block_init` once per call). Subblock from the tuner. |
| `finish_piece` | core_m × core_n tiles in DEST (subblock by subblock), + n_arrivals × P_land landing pages | landing slot until popped | One `add_init` + one matmul re-init per subblock only when n_arrivals > 0. One `cb_wait_front` per arrival per piece. |
| `store_piece` | core tiles → output TensorAccessor | — | One write barrier per final piece (2·C final pieces per chip per call: the chip's own block, last step) |
| `send_piece` | core tiles split into ⌈n/pkt_tiles⌉ packets per served core | cb_port_stage | One fabric packet per pkt_tiles. Fused write+atomic-inc on the last packet of each (core, piece). One NoC read barrier per packet. One ready handshake per call per port. |
| `land_piece` | P_land pages per arrival | landing slot | Poll the arrival global semaphore once per item. One credit (fabric atomic inc) per piece per (direction, link) when credits are enabled. |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Chunk count C (idle spares) | The rule is calibrated on the calculator, which runs fast and does not model the per-hop relay | C ∈ {1, 2, 4} on perf-focus, deepseek_v3_o_proj (matmul-bound) and kimi_k27_dflash_fc (transfer-exposed) via `_PLAN_OVERRIDES["C"]` |
| **Overlap**: kb = Kt (one K-block) | The first piece cannot start until its whole W window has landed. Later pieces are double-buffered. | kb = Kt/2, Kt/4 on deepseek_v3_o_proj |
| **Grid synchronization**: the half-wide multicast | 50 receivers per half, each with a per-round handshake (~1350 cycles per round at 64 receivers, perf-calculator SKILL) at few K-blocks per piece | handshake-free linked multicast (`a_resident` style), or a larger kb |
| fp32 DEST always on | The perf-focus and GLM cases request bf16 DEST. fp32 halves DEST, so the subblocks are smaller. | Not legal to drop while the adds stay in DEST. Measure the matmul-only ablation with fp32 off to size the cost. If it is large, R4 (adder cores, fp32 DEST only there) becomes worth it. |
| `dst_full_sync_en` | Full sync doubles the usable DEST (8 fp32 tiles) for bigger subblocks, but loses the math/pack overlap | half-sync vs full-sync on deepseek_v3_o_proj |
| Port placement | Phase 0 places ports at fixed strip cells (E rows 0..L−1 of half 0, W rows of half 1). The Ethernet cores are not queryable from Python (`get_forwarding_eth_core` is unbound). | Place by `ttnn` `get_worker_noc_hop_distance` to the link's eth core once bound (ttnn `mrs_place_ports`, `program_factory.cpp:107-190`) |
| Port reader NoC | The port pulls over NoC0 across ≤ 10 hops along x | NoC1 for the port reader (ttnn's column-major choice) |
| A read twice per chip (−1, halves cut along cols) | Each half's A-line senders read all A rows | the half-0 sender multicasts A to both halves (one read) |
| R-stream re-reads (packed4) | 2560-row shapes: A (−1) is re-read G× when its slabs do not fit (~173 MB per chip on kimi packed4) | `C_short` > 1 so the slabs fit CALL, or STEP residency of W |
| `finish_lag` = 0 | A late arrival stalls the matmul core with DEST held | `finish_lag = 1` (R5) on the Line cases (the chain ends wait on the far end) |
| Spare cells idle | up to 8% (calc) | R3 |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A from DRAM → A-line sender | A dtype tiles (bf16 Phase 0) | TensorAccessor reads, `batch` tiles per barrier (16 / 32) | −1 on the matmul **writer** (NoC1, resident operand). −2 on the matmul **reader** (NoC0, streamed operand). |
| A sender → A-line cores | same | `ttnn.Mcast` row/column groups (`mcast_args.hpp:309-327`, host `mcast.hpp:133-153`), fixed sender = first core of the line | Group = 10 cores (M_ON_Y: a row of the half) or 5 cores (M_ON_X: a column of the half) |
| W from DRAM → W-line sender → W-line cores | W dtype | same, the other family. Attached at `next_semaphore_id()` of the first (`master.md` `mcast_topology`). | The streamed operand always rides **NoC0** (DM sweep: NoC0 rank 1, split 22% worse) |
| Resident operand reuse | — | `cb_reserve_back` + `cb_push_back` with no write. The CB capacity equals the slab set exactly, so the FIFO wraps onto the same data. | It is the same mechanism as ttnn's credit-only landing push (`reader.cpp` `try_land`) |
| Matmul | fp32 DEST | `matmul_block` (spill to `cb_partial_spill` fp32 when Kt/kb > 1, `packer_l1_acc=false`) | |
| Cross-chip add | bf16 arrival + fp32 DEST | `PostComputeFn` on the last K-block: `add_tiles(cb_landing_*, cb_zero, i, 0, dst)` with `acc_to_dest` (DEST += arrival), then restore the matmul init | fp32 accumulation for every cross-device add |
| Pack | bf16 | → `cb_finished` (one fixed slot of P_fin pages per piece; the compute pads the push to P_fin) | |
| Hand-off to port | bf16 | The matmul writer `noc_semaphore_inc`s the port's `ready_h` program semaphore. The port reads `cb_finished` slot tiles (address = scratch base + slot·P_fin·2048) into `cb_port_stage` and incs the core's `consumed` semaphore. The writer then pops. | `cb_finished` is backed by a sharded L1 scratch tensor, so the port knows its address |
| Fabric send | bf16 packets of pkt_tiles | `WorkerToFabricEdmSender` (`ttnn.setup_fabric_connection`). Route by `fabric_set_unicast_route` (2D) or hops (1D). `to_noc_unicast_write`, and `to_noc_fused_unicast_write_atomic_inc` on the last packet per (core, piece). | Transport is taken from `fabric_ring_exchange/kernels/port.cpp:40-50,131-197` and the ttnn port sender `:96-213` |
| Landing | bf16 | Fabric writes the neighbour chip's **same logical core** landing slot `(ordinal % D_land)·P_land`. The receiving matmul writer polls the global arrival semaphore ≥ ordinal+1, then pushes P_land credits into `cb_landing_*`. | `cb_landing_*` is backed by sharded L1 scratch (the address is identical on every chip of the mesh tensor) |
| Credits upstream | uint32 | When `D_land < arrivals`: after popping slot j, each landing core incs its local reverse-port `freed` semaphore. That port sends one fabric atomic inc per piece to the upstream port's `credit` global semaphore. The sender waits `credit ≥ j − D_land + 1`. | Compiled out (`CREDITS=0`) when D_land ≥ arrivals per call |
| Output | bf16 | The matmul writer writes `cb_finished` final slots via a TensorAccessor (NoC1) | out tile id: −1 `r·(Nt/G) + c`; −2 `r·Nt + c` (r, c inside the block) |
| Per-call sync | — | Port: `open()`, then a fabric atomic inc of the peer port's `ready` global semaphore, then wait own `ready ≥ 1`, decrement it by 1. Close at the end. Landing cores reset their arrival semaphores, ports reset `credit`. | One handshake per call (ring-design "Synchronise once per call") |

**Cross-device items by kind** (fused-ccl.md):

| Item | Kind |
|------|------|
| Packet size, links per direction, ready fence, fused write+inc, credits, relay through the chain | TRANSPORT. Bench in isolation against `fabric_ring_exchange` (5.0 µs minimal exchange, fence 5.16 µs) and `fabric_reduce_scatter` (16.4 µs + bytes / 74 GB/s). |
| Piece order (start first, own block last), C, send-as-soon-as-complete, finish_lag, port core placement, spare/adder cores | OVERLAP. Measured in the op only (op time minus the stubbed-exchange time on the fastest chip). |

**TARGET placement axes**: this op has no `memory_layout` support axis. The only physical placement is DRAM interleaved in and out. `weight_dtype` bfloat4_b and `dtype` bfloat8_b are knob-turns: the same CBs with a different page format (A bf8b: `cb_act_window` page 1088 B, which halves the A residency footprint). Neither needs a scheme change.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one piece (o, h, ch) per half per item, split into whole-tile core rectangles `core_extent` |
| Grid | worker grid gx × gy from `mesh_device.compute_with_storage_grid_size()` (BH p150: 11 × 10). Strip = column gx−1. Matmul rect = (gx−1) × gy, cut into H_0 = rows [0, gy/2) and H_1 = rows [gy/2, gy) (10 × 5 = 50 cores each on BH). Each half touches the strip along its own rows, so its ports sit beside it. |
| Ports | 2·L cells on the strip. Port (h = 0 / East, link l) at (gx−1, l); port (h = 1 / West, link l) at (gx−1, gy/2 + l). Line end chips have one direction only (no port for the missing peer). Spare cells idle (R3 deferred). |
| Per-core work | Σ over items of core_extent(piece) tiles × Kt. Core k serves link `k % L` (k = row-major index in the rect). |
| Remainder | Uneven `ceil` splits: the piece cut by `_split`, core extents by ceil over lines, possibly 0. A core with an empty extent in a piece still takes part in the multicast rounds, signals ready with 0 tiles, and receives an atomic-only arrival packet, so every count stays uniform. |
| Tile geometry | `Mt = ceil(M/32)`, `Kt = ceil(K/32)`, `Nt = ceil(N/32)` with the leading dims folded (all 1). The scattered dim must be divisible by 32·G (ValueError otherwise). Phase 0 refuses non-aligned shapes via the `alignment` tagger. |
| Core sets | Kernels are attached to **rectangles** (`CoreRangeSet` merged: the matmul rect as 1-2 ranges, the strip ports as ≤ 2 ranges), never one CoreRange per core (DISPATCH-BOUND rule). Per-core runtime args carry only the per-core extent tables. Addresses are common runtime args. |
| Programs | One `ttnn.MeshProgramDescriptor` with one ProgramDescriptor per device coordinate (the peers, fabric connections and position p differ). Dispatched **once** with `ttnn.generic_op([A, W, out, landing_scratch_fwd, landing_scratch_bwd, finished_scratch], mesh_desc)`. |
| Cached per mesh | Global semaphores (arrival_fwd/bwd on the matmul rect; ready, credit on the strip), created once with `ttnn.create_global_semaphore(mesh, cores, 0)` (`global_semaphore.cpp:49`). Scratch tensors keyed by `(mesh id, plan.scratch_key)`. A second call only patches addresses. |

## Circular Buffers

Matmul cores (the rectangle, both halves):

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_act_window | 0 | A tile (2048 B bf16) | A_mode = CALL: `Σ_{distinct row sets} core_m·Kt` (one slab when the chunks cut cols, C slabs when they cut rows). STEP: `core_m·Kt`. STREAM: `D_stream·core_m_max·kb` | spans M (core_m), spans K (resident) or streams K (kb window); streams owner/chunk | A dtype | −1: writer. −2: reader. (One per program, chosen by CT) | compute | call (CALL) / step / K-block |
| cb_weight_window | 1 | W tile (2048 / 1088 B) | W_mode = CALL: `Σ_{distinct col sets} core_n·Kt`. STEP: `core_n·Kt`. STREAM: `D_stream·kb·core_n_max` | spans N (core_n), K resident or window | W dtype | −1: reader. −2: writer. | compute | call / K-block |
| cb_partial_spill | 2 | 4096 B | `P_fin` (= max core_m·core_n) when `Kt/kb > 1`, else not allocated (the helper takes cb_finished as the placeholder) | spans the core's piece tiles | Float32 | compute | compute | one piece |
| cb_finished | 3 | 2048 B | `D_fin · P_fin` | spans the piece tiles. D_fin slots. | Float16_b | compute | writer | piece until handed off / stored |
| cb_landing_fwd | 4 | 2048 B | `D_land · P_land` (backed by `landing_scratch_fwd`) | spans the piece tiles. D_land slots. | Float16_b | writer (credit push after the arrival semaphore) | compute | arrival until finish_piece pops it |
| cb_landing_bwd | 5 | 2048 B | Ring: half 1 only receives bwd and half 0 only fwd, so each core allocates **only its direction** (the other is 1 page). Line: `D_land · P_land` both. | as above | Float16_b | writer | compute | as above |
| cb_zero | 6 | 2048 B | 1 | constant zero tile for `add_tiles(arrival, zero)` with acc_to_dest | Float16_b | writer (fills once) | compute | call |

Port cores (strip):

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_port_stage | 8 | `pkt_tiles · 2048` B (one packet) | `D_stage` (8) | one packet per page. Streams pieces and served cores. | Float16_b | port_reader | port_sender | packet |

Packet headers come from `PacketHeaderPool::allocate_header()` (the fabric API), not from a CB. The scratch-backed CBs (`cb_finished`, `cb_landing_*`) use `ttnn.cb_descriptor_from_sharded_tensor` (`types.py:132`) on HEIGHT_SHARDED L1 uint8/bf16 mesh tensors over the matmul rect. Their base address is a host-known runtime arg for the remote producer (port / fabric).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | load_resident_operand | Σ slabs × Kt | dataflow: `ttnn.Mcast` sender/receiver | DRAM (TensorAccessor) | cb_act_window (−1) / cb_weight_window (−2), all slab pages pushed in K-window order | resident: compute pops per K-block, and the producer re-pushes credits for each reuse (per step for STEP, per chunk for CALL) |
| 2 | stream_operand_block | one K-window | dataflow: `ttnn.Mcast` | DRAM | streamed CB, one window per push | popped by matmul_block per K-block |
| 3 | matmul_piece | core_m × core_n × Kt in Kt/kb blocks | `matmul_block` helper | cb_act_window (core_m·kb per block), cb_weight_window (kb·core_n per block) | cb_finished (core_m·core_n, SubblockMajor), spill via cb_partial_spill | inputs popped per K-block |
| 4 | finish_piece | in DEST, per subblock on the last K-block | helper hook `PostComputeFn` + raw `add_tiles` | cb_landing_fwd/bwd (P_land, waited once per piece, popped P_land after the last subblock), cb_zero (1, never popped) | (DEST) | landing slot freed. Compute pads cb_finished to P_fin after the helper's pushes (reserve+push of `P_fin − n` pages without writing). |
| 5 | store_piece | core tiles | dataflow raw (TensorAccessor `noc_async_write_tile`) | cb_finished (P_fin) | output DRAM | popped |
| 6 | send_piece | ⌈n/pkt_tiles⌉ packets | dataflow raw (fabric) | matmul core's cb_finished slot (remote read) → cb_port_stage | fabric → the neighbour's cb_landing slot | the matmul writer pops cb_finished after `consumed` |
| 7 | land_piece | P_land | dataflow raw (semaphore poll + credit push) | global arrival semaphore | cb_landing_* (P_land credits) | waiting for finish_piece |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | raw_api | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_finished)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60`; contract `matmul_block_helpers.hpp:100-106` | — | — | — | — |
| matmul_piece | helper | `matmul_block<false, false, LastBlockTarget::Out, OutputCBLayout::SubblockMajor, InitMode::Short, WaitAndPopPerKBlock, WaitAndPopPerKBlock, FinishInDest>` | `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp:339-371`, shape `:139-170` (`MatmulBlockShape::of` `:160-169`) | `MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, kb, Kt/kb)`, rebuilt per piece from (core_m, core_n). `packer_l1_acc = false` so DEST holds the full sum at the last-block hook (reload `matmul_block_helpers.inl:316-352`). | cb_act_window, cb_weight_window | cb_finished; interm cb_partial_spill (or cb_finished when Kt/kb == 1, per the `:300-306` placeholder note) | **core_m × core_n (block size)** and **kb**. Subblock is the tuner's: largest h·w ≤ `DEST_AUTO_LIMIT` (`dest_helpers.hpp:103`) dividing the block. |
| finish_piece (hook) | helper hook | `PostComputeFn` = `FinishInDest` functor, called on the last K-block per subblock before pack | `matmul_block_helpers.inl:380` (`post_compute(out_num_tiles)`); hook doc `matmul_block_helpers.hpp:172-176`, restore contract `:183-188` | Holds a running tile offset across subblocks, n_arrivals, landing CB ids | cb_landing_* , cb_zero | (DEST) | — |
| finish_piece (add) | raw_api | `add_init(cb_landing, cb_zero, /*acc_to_dest=*/true)`, `add_tiles(cb_landing, cb_zero, tile_off + i, 0, i)`, then `reconfig_data_format(cb_weight_window, cb_act_window)` + `matmul_block_init(...)` | `tt_metal/hw/inc/api/compute/eltwise_binary.h:87` (add_init), `:266` (add_tiles), acc_to_dest semantics `:33`, `:84`; `tt_metal/hw/inc/api/compute/matmul.h:220` | — | cb_landing_*, cb_zero | DEST | — |
| | | **Helpers considered and rejected**: (1) `add<>` / `eltwise_chain` (`kernel_lib/eltwise/api/convenience.hpp:46-53`, `chain.hpp:619-620`) own their own dst-sync window (acquire/commit/release) and cannot run on the matmul's already-acquired DEST inside the hook. (2) `add_bias_bcast_rows<BiasBroadcast::Elementwise>` (`bias_add_helpers.hpp:156-168`) consumes an `Interm` partial, i.e. an fp32 pack + unpack per piece. Its Elementwise index advances only by column (`bias_add_helpers.inl:77-97`), so a 2D core block needs out_subblock_h = 1. (3) `matmul_block` cannot seed DEST from a CB: `enable_reload` is reset per batch (`matmul_block_helpers.inl:212`) and L1-acc block 0 overwrites (`:414`, `:467`). The existing op documents the same gap (`matmul_reduce_scatter_prefill_compute.cpp:47-56`). The fallback path (R5 lag) uses option (2)'s shape via `eltwise_chain` `CopyTile` + `BinaryFpu` with DEST accumulation (`chain.hpp:308-312`). | | | | |
| load_resident_operand / stream_operand_block | helper (dataflow) | `McastArgs<CT_BASE, RT_BASE>` sender `.send(src, dst, bytes)` / receiver `.receive(round)` | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:309-327`, `:217-220`; pipes `kernel/pipes/mcast_pipe.hpp:92,163`; host `ttnn.Mcast` `mcast/host/mcast.hpp:133-153`, `McastFixedSenderConfig` `:108`, `attach` `:149-153` | groups = lines of the half (10 or 5 cores), fixed sender = first core of the line, the second family at `next_semaphore_id()` | DRAM | cb_act_window / cb_weight_window | K-window kb (bytes per round) |
| DRAM reads | raw_api | `TensorAccessor` + `noc_async_read_tile`, barrier every `batch` (16 / 32) | `tech_reports/tensor_accessor/tensor_accessor.md` | batch from the DM sweep | DRAM | sender's window CB | batch |
| | | **Helpers considered and rejected**: none covers "read the line's tile set then multicast it". `ttnn.Mcast` is used for the multicast half, the read is a plain TensorAccessor loop. | | | | |
| store_piece | raw_api | `noc_async_write_tile` (TensorAccessor on out) | `tech_reports/tensor_accessor/tensor_accessor.md` | — | cb_finished | DRAM | — |
| | | **Helpers considered and rejected**: no kernel_lib writer helper takes a piece-tile → output-tile map. `local_copy_helpers_dataflow.hpp` copies L1 → L1 only. | | | | |
| send_piece | raw_api / helper | `WorkerToFabricEdmSender::build_from_args<TENSIX>`, `open()`, `PacketHeaderPool::allocate_header()`, `fabric_set_unicast_route` / hops, `to_noc_unicast_write`, `to_noc_fused_unicast_write_atomic_inc`, `wait_for_empty_write_slot()`, `send_current_slot_non_blocking`, `close()`. Prefer `kernel_lib/ccl` `FabricStreamSender` where it fits. | ttnn port sender `ttnn/cpp/ttnn/operations/experimental/ccl/matmul_reduce_scatter_prefill/device/kernels/matmul_reduce_scatter_prefill_port_sender.cpp:37-46,96-213`; `kernel_lib/ccl/ccl_helpers_dataflow.hpp:486-538` (`FabricStreamSender`, `open` `:508`, `arm_unicast_write` `:423`, `arm_fused_write_inc` `:451`); host `ttnn.setup_fabric_connection` `ttnn/cpp/ttnn-nanobind/fabric.cpp:183` | pkt_tiles | cb_port_stage | fabric | pkt_tiles |
| land_piece | raw_api | `noc_semaphore_wait_min(arrival_sem, ordinal+1)`, `cb_reserve_back/cb_push_back(cb_landing, P_land)`; reset with `noc_semaphore_set(…, 0)` at the end | ttnn `try_land` `matmul_reduce_scatter_prefill_reader.cpp:224-248` | — | global semaphore | cb_landing_* | D_land |
| host fabric | host API | `ttnn.get_forwarding_link_indices` (`fabric.cpp:549`), `ttnn.get_tt_fabric_max_payload_size_bytes` (`:471`), `ttnn.get_fabric_config`, `ttnn.get_fabric_kernel_defines`, `mesh_device.get_fabric_node_id(MeshCoordinate)` (`distributed_nanobind.cpp:318`), `ttnn.create_global_semaphore` (`global_semaphore.cpp:49`), `ttnn.MeshProgramDescriptor` (`program_descriptors.cpp:1211`) | as cited | — | — | — | — |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| finish_piece | add (acc_to_dest) | cb_landing_fwd / cb_landing_bwd: All (full 32×32 partial tiles) | cb_zero: All (zero tile) | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Landing address must match on every chip | The fabric writes the neighbour's L1 at an address the sender computes | Landing and finished buffers are **mesh-tensor-backed** CBs (one allocation, the same address on every device), not program-allocated CBs |
| Matmul state after the in-DEST add | `PostComputeFn` runs inside the helper, and the helper does not re-init after it | The functor restores with `reconfig_data_format(in1, in0)` + `matmul_block_init` (restore contract `matmul_block_helpers.hpp:183-188`) before returning |
| bf16 DEST would truncate the cross-chip sum | The perf-focus and GLM cases request fp32_dest_acc_en = False | The matmul kernel always compiles with fp32 DEST. This is legal because the config is a floor. |
| Deadlock between chips | Blocking arrival waits in the matmul compute (finish_lag = 0) | Items are ordered by step (Ring) / slot (Line), and an item waits only on a neighbour's strictly earlier item. By induction on the index there is no cycle. Each half has its own cores and multicast groups, so East and West never block each other. |
| Uniform counts with empty core extents | A piece narrower than the lines leaves cores with 0 tiles | Empty cores still receive multicast rounds, signal ready, and get an atomic-only arrival. Every counter advances once per item. |
| Fixed slots in variable-size pieces | CB FIFO pointers drift when push sizes vary | Every piece occupies exactly P_fin (cb_finished) / P_land (landing) pages. The compute and writer pad with credit-only pushes. |
| Credit-only re-push of the resident operand | Correct only if the CB capacity equals the slab set exactly, so the FIFO wraps onto the same data | Capacity = Σ slabs, exactly, from `plan`. Each slab's page count is a multiple of its K-window. The host asserts it. |
| Early `ready` from the next call | A fast peer can start call n+1 and inc `ready` before this chip launches | `ready` is a global semaphore: wait ≥ 1, then decrement by 1 (never set to 0). Data is never sent before the peer's ready. |
| Global semaphores across calls / traces | No host sync inside the op | Arrival and credit counters are reset by their owner at the end of each call. Semaphores and scratch are cached per mesh, so a re-run only patches addresses. |
| Ring with G = 2 | A 2-ring is the line | Use the Line schedule (also pruned as infeasible in the golden suite) |
| Linear end chips | Chip 0 / G−1 have only one neighbour | No port or fabric connection for the missing peer. The schedule never sends there. |
| num_links validation | It must not be clamped | ValueError if `num_links > min usable over every hop in both directions` (the wrap included for Ring). One port per (direction, link). |
| Precision of the bf16 wire | A relayed sum is rounded at each hop (G−1 roundings) | Required: "MAY travel in bf16". Each add is fp32. The final cast is bf16. |
| DISPATCH-BOUND | 100+ cores with per-core args | Kernels on merged rectangles. Addresses as common runtime args. Only extent tables per core. |
| Residency depends on L1 budget | A regime that only triggers on some devices | Regime-pinned acceptance tests (long-K STREAM and CALL-resident shapes) |

### Structural impossibilities

None beyond `feature_spec.py`'s `INVALID = []`. The infeasible cells (2-device ring, no wrap link, the scattered dim not splitting into G tile blocks) are already pruned by device capability.

### Host contract (validate, errors)

| Check | Kind |
|-------|------|
| `validate()` first line of `matmul_reduce_scatter`: SUPPORTED per axis (dtype, weight_dtype, layout, alignment, cluster_axis, scatter_dim, topology, num_links resolved from None = usable links), then EXCLUSIONS (`[]` in Phase 0) | `UnsupportedAxisValue` / `ExcludedCell` (`ttnn.operations._op_contract`) |
| `INPUT_TAGGERS = {"alignment": lambda inputs: "tile_aligned" if M%32 == K%32 == N%32 == 0 else "non_aligned"}` from inputs[0] (A shape) and inputs[1] (W shape) | tagger |
| G < 2; num_links ≤ 0 or > usable; Ring without a wrap link or on a non-wrapping fabric config (`ttnn.get_fabric_config()` vs cluster_axis: TORUS_X wraps axis 1, TORUS_Y axis 0, TORUS_XY / 1D_RING both); scattered dim % (32·G) ≠ 0; K mismatch; leading dims ≠ 1; non-DRAM-interleaved input; sharded memory_config | `ValueError` |
| Phase 0 SUPPORTED | dtype [bfloat16]; weight_dtype [bfloat16, bfloat8_b]; layout [TILE]; alignment [tile_aligned]; cluster_axis [0, 1]; scatter_dim [−2, −1]; topology [Linear, Ring]; num_links [1, 2] |

### Bounds (calculator, rank only)

| Case | SOL (QB2) | Calc, Phase 0 design (spares idle, rule C) | Calc, with R3 spares | Command |
|------|-----------|--------------------------------------------|----------------------|---------|
| perf-focus 640×2048×7168 (bf16 A, bf8b W, HiFi2) | 61.8 µs (matmul; eth 34.4, dram 40.1) | 98.4 µs (C = 2) | 97.3 (C = 4, adders) | `opgraph.py perf/perf_focus_ring.json opgraph_examples/mrs_ring.py --opt strip=col --opt spare=idle --opt chunks=2 --opt add_on=workers` |
| deepseek_v3_o_proj | 123.6 µs (matmul) | 178.3 (C = 2) | 170.3 (C = 1) | same, `mrs_cases/01_…` |
| kimi_k27_dflash_fc | 54.1 µs (matmul; eth 34.4) | 87.8 (C = 2) | 86.4 (C = 4) | same, `mrs_cases/15_…` |

**Split search** (op model, the per-chip matmul alone, every split, not ring-aware): `python3 .claude/tools/perf_calculator/op_model.py matmul 20 64 224 --fidelity HiFi2 --a-dtype bf16 --b-dtype bfp8_b --c-dtype bf16 --in0 mcast` → best 110.4 µs on 102 cores (2 bands × 50 with multicast of x; lower bounds dram 84.0 / compute 80.9 µs). Curve (cores: µs): 20: 486.6, 25: 397.4, 45: 222.8, 105: 208.5, 110: 328.7. The best splits sit at 2 × 50: **two 50-core groups**, which is the shape of the two 10 × 5 halves. The curve keeps falling up to ~100 cores, so the full rectangle is used (launch cost ~0.65 µs/core is ≤ 65 µs total only in one-at-a-time dispatch, and this op runs traced in the models). Raw: `perf/op_model_perf_focus_chip.json`, `perf/op_model_perf_focus_half.json`. The op model's DRAM bound (84 µs) exceeds the SOL's 40 µs. The op-model figure is single-chip, all W through a few readers; the ring estimate (opgraph) is the design's rank number.

**Data-movement search** (`estimate.py sweep perf/dm_sweep_w_read.json --phase Planner`, recorded in `dm_estimates.json` id `aa6d82d8`). W streamed per chip, 15.6 MB bf8b, 1088 B tiles:

| Rank | cores | batch | NoC | pass_ns | tie_with_best | L1 B/core |
|------|-------|-------|-----|---------|---------------|-----------|
| 1 | 20 | 16 | 0 | 39 513 | yes | 17 408 |
| 2 | 20 | 32 | 0 | 39 964 | yes | 34 816 |
| 3 | 20 | 16 | split | 48 400 | no | 17 408 |
| 5 | 20 | 8 | 0 | 50 800 | no | 8 704 |
| 6 | 10 | 32 | 0 | 53 000 | no | 34 816 |

Phase 0 builds on rank 1: the streamed operand rides **NoC0** (split NoC is 22% worse). The barrier spacing knob `batch` is 16 tiles with 20 line senders and 32 with 10 (ranks 1 and 6). 20 senders = 10 W-lines per half = `M_ON_Y` (10 core columns split the piece cols). The orientation is decided by whole tiles per core first: the perf-focus piece 20×14 is 6 tiles per core under `M_ON_X` against 8 under `M_ON_Y`, a 25% compute difference, which outweighs the W read (53.0 vs 39.5 µs, both under the ~98 µs op). So the perf-focus case runs `M_ON_X` with 10 W senders and batch 32. `M_ON_Y` is the tie-break. The remaining shortlist rows are the lamps for the orientation and batch knobs. The multicast and fabric legs are refused by `estimate.py` (L1-to-L1, fabric). They are ranked by the opgraph above and by the transport benches cited in Dataflow Strategy.

## Refinement 2 — operand-path knobs (host: matmul_reduce_scatter_program_descriptor.py)

| Knob | Default | Meaning |
|---|---|---|
| `SENDER_PLACEMENT` | `Staggered` | operand-line sender = core g % line_len of line g (diagonal); `Uniform` = first core of every line |
| `w_first` (derived) | A resident ∧ W streamed | the reader serves the streamed family before the resident family's credit-only re-push |
| bank-column W path (derived) | Nt % NUM_DRAM_BANKS == 0 | per-window column NoC bases, per-row byte step; otherwise TensorAccessor page reads |
| `ASYNC_MCAST` | `True` | caller-managed multicast source guard (flush before the next send / before a single-slot re-read) |
| `MCAST_ROUND_TILES` | `0` (one round per window) | window sent in rounds with a read trid ring; measured slower on the flagged shape, parked |

All are pinnable per case via `_PLAN_OVERRIDES` (`sender_placement`, `async_mcast`, `round_tiles`). Data-movement
budget (DRAM crossings per tensor) is unchanged; no CB was added or resized (l1_ledger.md unchanged).
