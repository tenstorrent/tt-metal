# Operation Design: relu2_expert_ffn

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (two matmuls + SFPU activation + cross-core gather / reduce), one device program |
| Goal | Routed-expert FFN of one MoE chip: all 16 local experts in one dispatch; weights read once per expert; `a` never leaves L1 |
| Math | for e in 0..15, r in [off[e], off[e]+cnt[e]): `y[r] = relu(16·tanh((x[r] @ W1[e]) / 16))² @ W2[e]` |
| References | `eval/golden_tests/relu2_expert_ffn/`, replaced op `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/`, helpers `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers,tilize_helpers,reduce_helpers_*}.hpp`, `mcast/kernel/mcast_args.hpp`, SFPU `api/compute/eltwise_unary/softcap.h` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| compute_kernel_config | ttnn.ComputeConfigDescriptor | no | LoFi, fp32_dest_acc_en=False | LoFi / 16-bit DEST | CT (kernel config) |

## Tensors

### Input

| Property | x | expert_offsets / expert_counts | w1s[e] | w2s[e] |
|---|---|---|---|---|
| Shape | [R, L] | [16] | [L, I] | [I, L] |
| Dtype | bfloat16 | uint32 | bfloat8_b | bfloat8_b |
| Layout | ROW_MAJOR | ROW_MAJOR | TILE | TILE |
| Memory | DRAM interleaved | DRAM interleaved | DRAM interleaved | DRAM interleaved |

Offsets/counts are read **on device** only (every reader / writer reads the two 64 B pages from DRAM at kernel start).

### Output

| Property | Value |
|----------|-------|
| Shape | [R, L] |
| Dtype | bfloat8_b |
| Layout | TILE |
| Memory | DRAM interleaved; tile-rows outside every region are never written |

## Blocking Model

Tile index space per expert e: `m` (row tiles of the region, `m_e = ceil(cnt[e]/32)`, data-dependent, device-only),
`k` (L, `Lt = L/32` tiles), `i` (I, `It = I/32`), `l` (output L, `Lt`). Experts are an outer sequential axis.

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| expert `e` | independent (own rows, own weights) — sequential walk | 1 expert per pass (weights for one expert resident, next prefetched) | 1 | host `W_DEPTH`=2 buffers | all cores walk experts in order | scheme-change (expert-parallel split for many tiny experts) |
| rows `m` | independent; reuse-shared by every weight tile | `block_m_tiles` (`M_BLK`) | 4 | host const → CT | not split: every compute core sees all rows of the chunk (x multicast) | knob-turn (L1) |
| `i` (mm1 N, mm2 K) | independent for mm1, dependent (reduced) for mm2 | `N1` per core (mm1), `I_I = S·N1` per group (mm2 K) | N1=2, I_I=16 | host derived | core (g,s) owns mm1 cols `[g·I_I + s·N1, +N1)`; group g owns mm2 K-range `[g·I_I, +I_I)` | knob-turn |
| `k` (mm1 K = L) | dependent (reduced in DEST/L1-acc) | `block_k_tiles` (`KB`) | 16 since R1 (Lt=48 → 3 K-blocks) | host const → CT | not split (x streamed over it) | knob-turn |
| `l` (mm2 N = L) | independent | `L_J = Lt/S` per core | 6 | host derived | member s of every group owns `[s·L_J, +L_J)` | knob-turn |

`S` = group size = 8 (`GROUP_SIZE`), `G = It/(S·N1)` groups (14 for I=7168), `P` = 8 x-prep cores. 120 = 14·8 + 8 on the 12×10 grid.
`N1` = smallest value with `It % (S·N1) == 0` and `G ≤ (cores − P)/S`.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_w1 / cb_w2 | `W_DEPTH` (experts) | 3 (R1) | next expert's weights stream from DRAM while this expert computes |
| cb_x | `X_DEPTH` (K-blocks) | 2 | prep cores tilize/multicast block b+1 while compute multiplies block b |
| cb_a_gathered | `A_DEPTH` (chunks) | 2 | group gather of chunk c+1 overlaps mm2 of chunk c |
| cb_red_in | `RED_DEPTH` (chunks) | 2 | owners publish "ready" for chunk c+1 before summing chunk c |
| cb_x_rm / cb_x_tilized (prep) | 2 | 2 | prep read ‖ tilize ‖ multicast |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST (16-bit, half sync) = 8 tiles | mm1 subblock `sb_h·N1`, mm2 subblock `1·L_J` | `sb_h` = largest divisor of `M_BLK` with `sb_h·N1 ≤ 8`; validate `L_J ≤ 8` | helper ASSERT / DEST overrun |
| L1-acc interm ring | cb_h_acc capacity | exactly `M_BLK·N1` (one block) so every K-block packs at the same address | accumulation lands at a moving address → wrong h |
| mcast rectangles ≤ 3 | receiver sets | compute cores = first `G·S` cores row-major (≤ 2 rects per set); each 8-run ≤ 2 rects | helper refuses |
| CB ring wrap | every push is one nominal block | ragged chunks keep nominal `M_BLK` pushes; only DRAM I/O narrows to `m_t` | ring pointer desync |
| one weight slice per expert in L1 | `N1`, `I_I·L_J` | validate footprint ≤ L1 budget | OOM |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **I-split weight-stationary + group gather + cross-group reduce-scatter** | built | `Lt % S == 0`, `L_J ≤ 8`, exists `N1` as above, footprint fits | `[M_BLK × KB]` x-block, `[M_BLK × N1]` h/a, `[M_BLK × L_J]` partial | DRAM: each weight byte once per expert (minimum); x once (prep cores); y once. NoC: x multicast to G·S cores, a gathered within 8-core groups, `G·M_BLK·Lt` partial tiles per chunk unicast to owners (the price of splitting the mm2 K) | per chunk fixed cost: Lt/KB x mcast rounds, S a rounds, 2G semaphore incs + G unicasts, 3 helper inits — `M_BLK` amortizes them over more rows |
| reference 2-D (N over columns, M over rows, weights multicast down columns) | rejected — superseded: re-reads weights per row chunk, idles grid rows at ~100 rows/expert, prompt asks to multicast activations not weights | — | — | weights once per chunk + weight mcast fan-out | — |
| mm2 N-split only (all of `a` gathered to every core) | rejected — L=48 tiles cannot fill 112 cores; `a` for all I does not fit L1 at M_BLK≥2 | — | — | — | — |
| expert-parallel (expert e on its own core subset) | deferred — for 16 experts × 7 cores each the per-core weight slice (1.6 MB) does not fit L1 and hot experts serialize; reachable from this structure by remapping groups→experts | — | — | — | — |
| ragged last chunk (`m_t` rows of compute) | deferred — needs runtime-variable CB quanta; Phase 0 computes nominal `M_BLK` rows (≤3 wasted tile-rows / expert) | — | — | compute waste only | — |

### Traffic ranking

| Split | DRAM weight crossings | x crossings | Cross-core | Verdict |
|-------|----------------------|-------------|-----------|---------|
| I-split, weight-stationary (built) | 1× per expert | 1× (+ multicast to 112) | a gather in 8-groups, 14-way partial reduce | chosen: minimum DRAM, which dominates (374 MB weights vs ~10 MB activations) |
| 2-D M×N with weight multicast | 1× per row chunk | 1× | weight mcast down columns + a all-gather along rows | rejected (above) |
| every core reads its own x | 1× | 112× | none for x | rejected: 112× x traffic |
| mm2 K-split over all 112 cores (no groups) | 1× | 1× | 112-way partial reduce of `[M_BLK × 48]` per core | rejected: 8× the partial traffic of 14-way |

### Block schedule

```cpp
// every core walks the same sequence; prep cores do only load_x_block
for (e : experts with cnt[e] > 0) {
    load_weights_block(e);                    // reader: W1 slice [Lt×N1] + W2 slice [I_I×L_J]; prefetched one expert ahead
    for (chunk c : ceil(m_e / M_BLK)) {
        for (b : Lt/KB) load_x_block(e,c,b);  // prep: RM read → tilize → mcast [M_BLK×KB] to all compute cores
        mm1_activation_block(c);              // compute: h = x·W1 (K-blocked, L1-acc) ; a = relu(softcap16(h))² ; pack bf8
        gather_a_block(c);                    // writer: 8 rotating mcast rounds inside the group → cb_a_gathered [S][M_BLK][N1]
        mm2_partial_block(c);                 // compute: partial[M_BLK×L_J] = a_gathered · W2 slice (K = I_I in DEST)
        reduce_scatter_block(c);              // writer: partial tiles → owners; compute: owner sums G partials (TileSum)
        store_y_block(c);                     // writer: owner writes its T_OWN tiles (valid rows only) to DRAM
    }
}
```

| Operation | Block shape | Resident across it | Intended frequency of inits / sync |
|-----------|-------------|--------------------|------------------------------------|
| load_weights_block | `[Lt×N1]`, `[I_I×L_J]` | previous expert's slices (W_DEPTH=2) | one batch of async reads + one barrier per expert |
| load_x_block | `[M_BLK×KB]` | — | one tilize init/uninit + one mcast handshake per block |
| mm1_activation_block | x `[M_BLK×KB]` × Lt/KB, W1 resident | W1 slice | one matmul init per chunk; SFPU inits once per chunk (last K-block) |
| gather_a_block | `S × [M_BLK×N1]` | — | S mcast rounds per chunk |
| mm2_partial_block | `[M_BLK×I_I]·[I_I×L_J]` | W2 slice | one matmul init per chunk |
| reduce_scatter_block | `T_OWN × G` tiles at owner | — | G ready incs + G unicast writes + G arrival incs per chunk; one reduce init per chunk |
| store_y_block | `T_OWN` tiles | — | one write barrier per chunk |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| grid-synchronization | ~3 tile-rows/expert typical: per-chunk gather + reduce handshakes may dominate the tiny matmuls | larger `M_BLK` (needs single-buffered cb_a_gathered) / fewer groups (`N1`=4, G=7) |
| overlap | weight prefetch is one expert deep; first expert's weights are exposed | prefetch 2 experts (W_DEPTH=3) if L1 allows |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| offsets/counts DRAM → L1 | uint32 | every reader/writer reads 2 × 64 B pages; compute gets counts via cb_meta + `read_tile_value` | host never reads them |
| x DRAM (RM) → prep L1 | bf16 RM | prep reader: `m_t·32` row segments of `KB·64` B per block (valid tile-rows only) | |
| tilize | bf16 tiles | prep compute `compute_kernel_lib::tilize<KB>` | |
| x prep → compute cores | bf16 tiles | `ttnn.Mcast` rotating sender over the 8 prep cores, receiver group = the whole compute+prep rectangle (prep cores receive the rounds they do not send, into their unused cb_x), handshake | dst = cb_x slot `t % X_DEPTH` |
| W DRAM → L1 | bf8 tiles | reader TensorAccessor, one read per tile, one barrier per expert | |
| h | DEST (bf16), spill via L1-acc in cb_h_acc (Float16_b) | matmul helper | |
| a | bf8 | packed by mm1 helper (PostCompute SFPU softcap→relu→square) | stays in L1 |
| a gather | bf8 | `ttnn.Mcast` rotating sender inside each 8-core group (writer sends + receives) | slot `[member][M_BLK][N1]` |
| partial | Float16_b | raw-LLK matmul (DEST holds the whole K) | |
| partial → owner | Float16_b | writer unicast `noc_async_write` + semaphore inc; owner publishes "ready" with incs | layout `[T_OWN][G]` |
| sum | DEST → bf8 | `compute_kernel_lib::reduce<SUM, REDUCE_ROW, TileSum, Skip>` | |
| y → DRAM | bf8 tiles | writer TensorAccessor, valid tiles only | |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one chunk `[M_BLK tile-rows]` of one expert, split over all compute cores by `i` (mm1) / (`i`-group, `l`) (mm2) |
| Grid | full compute grid (12×10 on Blackhole Galaxy). Gather groups must be rectangles (rotating-sender `ttnn.Mcast`, mcast.cpp:85-89), and compute+prep must form one rectangle (the x multicast's single receiver group): groups 0-9 = rows 0-9 × cols 0-7, groups 10-13 = 4×2 blocks in cols 8-11 rows 0-7, prep = cols 8-11 rows 8-9. For `G+1 ≤ rows`: groups = rows 0..G-1 of cols 0-7, prep = row G (`core_layout()` in the descriptor) |
| Per-core work | mm1 `M_BLK·Lt·N1`, mm2 `M_BLK·I_I·L_J` tile-mults per chunk; owner sums `T_OWN = ceil(M_BLK·L_J/G)` tiles |
| Remainder | chunk count `ceil(m_e/M_BLK)` (device); last chunk computes nominal rows, writes `m_t` rows; owners past `M_BLK·L_J` tiles compute garbage, write nothing |

Single regime → no selection predicate; `validate()` refuses unmappable geometry.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---|---|---|---|---|---|---|---|---|
| cb_meta | 0 | 128 B | 1 | constant (offsets ‖ counts) | UInt32 | reader | compute | whole kernel |
| cb_x | 1 | bf16 tile | `X_DEPTH·M_BLK·KB` | spans m, streams k | Float16_b | reader (mcast landing) | compute | per K-block |
| cb_w1 | 2 | bf8 tile | `W_DEPTH·Lt·N1` | spans k, i(core) | Bfp8_b | reader | compute | per expert |
| cb_w2 | 3 | bf8 tile | `W_DEPTH·I_I·L_J` | spans i(group), l(core) | Bfp8_b | reader | compute | per expert |
| cb_h_acc | 4 | bf16 tile | `M_BLK·N1` | spans m, i(core); exactly one block (L1-acc) | Float16_b | compute | compute | per chunk (mm1 interm) |
| cb_a_local | 5 | bf8 tile | `2·M_BLK·N1` | spans m, i(core) | Bfp8_b | compute | writer | per chunk |
| cb_a_gathered | 6 | bf8 tile | `A_DEPTH·S·M_BLK·N1` | spans m, i(group) | Bfp8_b | writer | compute | per chunk |
| cb_partial | 7 | bf16 tile | `M_BLK·L_J` | spans m, l(core) | Float16_b | compute | writer | per chunk |
| cb_red_in | 8 | bf16 tile | `RED_DEPTH·T_OWN·G` | owner tiles × contributors | Float16_b | writer | compute | per chunk |
| cb_red_zero | 9 | bf16 tile | 1 | constant (TileSum zero tile) | Float16_b | reader | compute | whole kernel |
| cb_y | 10 | bf8 tile | `2·T_OWN` | owner tiles | Bfp8_b | compute | writer | per chunk |
| cb_x_rm (prep) | 11 | bf16 tile-sized | `2·M_BLK·KB` | spans m, streams k | Float16_b | reader | compute | per K-block |
| cb_x_tilized (prep) | 12 | bf16 tile | `2·M_BLK·KB` | spans m, streams k | Float16_b | compute | writer | per K-block |

cb_meta, cb_x on all cores (cb_x address must match on prep senders); 11–12 on prep cores only; the rest on compute cores only.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|---|---|---|---|---|---|
| 1 | load_weights_block | `[Lt×N1]`,`[I_I×L_J]` | raw NoC (TensorAccessor) | DRAM | cb_w1, cb_w2 | compute fronts both for the whole expert (wait at expert start, pop at end) |
| 2 | load_x_block | `[M_BLK×KB]` | tilize helper + Mcast helper | DRAM → cb_x_rm → cb_x_tilized | cb_x (remote) | — |
| 3 | mm1_activation_block | x `[M_BLK×KB]`×Lt/KB | matmul_block helper (L1-acc, NoWaitNoPop in1 + base offset, PostCompute SFPU) | cb_x, cb_w1 | cb_a_local (interm cb_h_acc) | cb_w1 still fronted |
| 4 | gather_a_block | `S×[M_BLK×N1]` | Mcast helper (rotating) | cb_a_local | cb_a_gathered | — |
| 5 | mm2_partial_block | `[M_BLK×I_I]·[I_I×L_J]` | raw LLK matmul_block | cb_a_gathered, cb_w2 | cb_partial | cb_w2 still fronted |
| 6 | reduce_scatter_block | `T_OWN×G` | raw NoC unicast + reduce helper (TileSum) | cb_partial → cb_red_in | cb_y | — |
| 7 | store_y_block | `T_OWN` | raw NoC (TensorAccessor) | cb_y | DRAM | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Block knobs |
|---|---|---|---|---|---|---|---|
| mm1_activation | helper | `compute_kernel_lib::matmul_block` | kernel_lib/matmul_block_helpers.hpp:343 | `<false, true(l1_acc), Out, SubblockMajor, Short, WaitAndPop, NoWaitNoPop, SoftcapRelu2, …, In1BaseOffset>`; shape `of(M_BLK/sb_h, 1, sb_h, N1, KB, Lt/KB)` | cb_x, cb_w1 | cb_a_local / cb_h_acc | M_BLK, KB, N1 |
| activation | raw_api (SFPU in PostComputeFn) | `softcap_tile`, `relu_tile`, `square_tile` | api/compute/eltwise_unary/softcap.h:~40, relu.h:31, compute_kernel_api.h:289 | beta=16, 1/16 | DEST | DEST | — |
| tilize | helper | `compute_kernel_lib::tilize<KB, cb_x_rm, cb_x_tilized>` | kernel_lib/tilize_helpers.hpp:~200 | num_blocks = M_BLK | cb_x_rm | cb_x_tilized | M_BLK, KB |
| x / a multicast | helper | `McastArgs::sender().send` / `receiver().receive(round)` | kernel_lib/mcast/kernel/mcast_args.hpp:42-47 | rotating senders | — | — | — |
| mm2_partial | raw_api | `ckernel::matmul_block` | api/compute/matmul.h | ct=L_J, rt=1, in0 index `b·M_BLK·N1 + m·N1 + kk` | cb_a_gathered, cb_w2 | cb_partial | M_BLK, N1, S, L_J |
| owner sum | helper | `compute_kernel_lib::reduce<SUM, REDUCE_ROW, …, TileSum, Skip>` | kernel_lib/reduce_helpers_compute.hpp:228 | shape `of(T_OWN, G)` BulkWaitBulkPop | cb_red_in, cb_red_zero | cb_y | T_OWN, G |
| zero tile | helper | `dataflow_kernel_lib::prepare_reduce_auxiliary_tiles<cb_red_zero, TileSum, SUM, REDUCE_ROW>` | kernel_lib/reduce_helpers_dataflow.hpp:153 | — | — | cb_red_zero | — |
| partial unicast / semaphores | raw_api | `noc_async_write`, `noc_semaphore_inc`, `noc_semaphore_wait_min` | api/dataflow/dataflow_api.h | — | cb_partial | remote cb_red_in | T_OWN, G |

Helpers considered and rejected:
- mm2 via `matmul_block` helper: its in0 index walks `+1` per inner step inside one K-block (matmul_block_helpers.inl:357-378) and packs once per K-block (inl:452-490). The gathered `a` is member-major `[S][M_BLK][N1]` (each member's slice must land contiguously for a single multicast), so K = I_I would need S K-blocks → S packs of the whole partial per chunk. A raw K loop with a per-k in0 index keeps the whole K in DEST and packs once.
- partial gather to owners via `ttnn.Mcast`: the helper is a broadcast (one payload → many receivers); this is a many-to-one gather with distinct payloads per owner. No kernel_lib gather helper exists.
- activation via the matmul `Activation` template: `ActivationInitHelper` (sfpu_activation_helpers.hpp:~70) accepts only a fixed list (no softcap / relu² chain) → PostComputeFn on the MATH thread.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| L1-acc packer format | spill/reload without L1-acc never reconfigures the packer to the bf8 out CB under 16-bit DEST (inl:400) | mm1 uses `packer_l1_acc=true` (reconfigures to out at the last K-block); cb_h_acc = exactly one block |
| Compute MATH thread reading counts | `cb_wait_front` only blocks UNPACK | counts read with `read_tile_value` (mailbox to MATH/PACK) |
| Mcast landing address | receivers' CB write pointers must match the sender's computed slot | every push is one nominal block; slot = round % depth; cb_x declared on prep + compute cores with one descriptor |
| Deadlock across rounds | x rounds, a rounds, reduce rounds involve different core sets | every core walks the identical (expert, chunk, round) order; owners publish "ready" before waiting on their own partial |
| Garbage rows in ragged chunks | stale x tiles in rows ≥ m_t | row-independent math; SFPU softcap does not propagate NaN; never written |
| Device-resident counts | one compile for all counts | counts never in CT/RT args; all loop bounds derived on device |

## Perf baseline (Phase 0, measured)

Speed of light (`references/speed-of-light.md`, Blackhole p150b: 512 GB/s DRAM, LoFi 16 cycles/tile matmul over
110 cores at 1350 MHz): DRAM = weights of the non-empty experts (23.4 MB each); matmul = row tiles × 2·48·224.

| Case | Measured device ns | DRAM SOL | Matmul SOL | Gap | Target (replaced ÷ 1.5) |
|------|-------------------|----------|------------|-----|-------------------------|
| typical 1600 rows (16 experts, 58 tile-rows, 19 chunks) | 1 790 000 | 731 000 | 134 000 | 2.45× | 1 333 000 |
| hot 4000 rows (15 experts, 133 tile-rows, 39 chunks) | 2 620 000 | 685 000 | 308 000 | 3.8× | 2 933 000 |
| 16 × 32 rows (weights-bound diagnostic) | 1 630 000 | 731 000 | 37 000 | 2.2× | — |
| 1 expert × 2048 rows (compute/sync diagnostic, 16 chunks) | 778 000 | 46 000 | 74 000 | 10× | — |

Zone breakdown (typical): compute's weight wait is small (65 µs); `c-mm1-act` ≈ 1.35 ms is dominated by waiting for
x blocks; the reader blocks ≈ 450 µs reserving the next expert's weight slot (W_DEPTH=2) and cannot ack x rounds
meanwhile, so the x pipeline drains at every expert boundary. Per chunk (single-expert diagnostic): mm1 ≈ 25 µs,
mm2 ≈ 11-19 µs, owner sum ≈ 12 µs (rendezvous wait) → ≈ 48 µs/chunk, ≈ 70 cycles per tile matmul (skinny
`[4×8]·[8×2]` / `[1×16]·[16×6]` shapes are unpack-bound).
