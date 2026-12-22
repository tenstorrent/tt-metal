# Relay SDPA Backward on Blackhole (`relay_sdpa_bw`)

`ttml::metal::relay_sdpa_bw` computes `dQ`, `dK` and `dV` in one fused backward pass for multi-head and grouped-query attention (GQA). Each Tensix core keeps a K/V block in L1 while query packets move between cores carrying the running `dQ`. The attention pattern determines which blocks meet and in what order.

- **Causal (default):** a parity snake balances the lower triangle by assigning two complementary columns to each core.
- **Full (non-causal):** a folded ring visits the entire square. Each core owns one column and never swaps it out during the head.

### Selecting full attention

With no explicit mask, set `is_causal=False` to use full attention in both the forward and backward passes. No all-ones mask tensor is needed.

```python
import ttml

out = ttml.ops.attention.scaled_dot_product_attention(
    q, k, v, backward=ttml.ops.attention.SDPABackward.Relay, is_causal=False
)
```

The equivalent C++ autograd call is:

```cpp
auto out = ttml::ops::scaled_dot_product_attention(
    q, k, v, /*mask=*/std::nullopt, /*dropout_probability=*/0.0F,
    /*gate=*/std::nullopt, ttml::ops::SDPABackward::Relay, /*is_causal=*/false);
```

`is_causal` selects the attention pattern; `backward` selects the implementation. If the relay layout does not fit, autograd falls back to `SDPABackward::Default` **without changing the attention pattern**. Relay rejects explicit masks and nonzero dropout. With `Default`, an explicit mask takes precedence over `is_causal`.

Direct Metal callers must pass the same `AttentionMaskType` to `sdpa_fw` and `relay_sdpa_bw`. For full attention, pass `AttentionMaskType::None` to both, using the forward output and log-sum-exp from that same call. Omitting the backward mask type selects `Causal`.

---

## 1. Motivation: Backward Attention Without Atomics

For one query head, split `Q, K, V, dO, O` of shape `(S, d)` into `T` blocks of `Br = Bt * 32` tokens. The forward log-sum-exp `L` and `D = rowsum(dO ⊙ O)` supply one scalar each per query token. A block pair `(i, j)` combines query row `i` with K/V column `j`. Causal attention visits `1 ≤ j ≤ i ≤ T`; full attention visits all `1 ≤ i, j ≤ T`. Both use the same five matrix multiplications per visited block pair:

```text
1. Recompute probabilities:   S_ij  = (1 / √d) · Q_i · K_j^T
                              P_ij  = exp(S_ij - L_i)           (mask only causal diagonal blocks)
2. Score gradients:           dP_ij = dO_i · V_j^T
                              dS_ij = P_ij ⊙ (dP_ij - D_i)
3. Row gradient update:       dQ_i += (1 / √d) · dS_ij · K_j
4. Column gradient updates:   dV_j += P_ij^T · dO_i
                              dK_j += (1 / √d) · dS_ij^T · Q_i
```

The core parallelization tension is that `dQ_i` accumulates across columns `j` of row `i`, whereas `dK_j` and `dV_j` accumulate across rows `i` of column `j`:

- **GPU FlashAttention-2** parallelizes over columns `j` (keeping `K_j, V_j, dK_j, dV_j` in per-SM SRAM) and uses `atomicAdd` in global memory whenever multiple thread blocks update the same `dQ_i`. Every SM still reads the full `Q, dO, dQ` streams from HBM independently, giving `Θ(S² d² / M_core)` HBM traffic.
- **Blackhole** has no floating-point DRAM atomics. The conventional workaround runs **two separate kernels** — one parallelized over rows for `dQ` and one over columns for `dK, dV` — recomputing `P_ij` and `dS_ij` twice and re-reading `Q, K, V, dO` from DRAM.
- **On-chip NoC leverage:** Blackhole's GDDR6 delivers ~512 GB/s total across 8 channels, while each neighbor-to-neighbor NoC link delivers ~86 GB/s in one direction. Across 120 cores, aggregate nearest-neighbor NoC bandwidth is over an order of magnitude higher than DRAM bandwidth.

`relay_sdpa_bw` keeps the current column state `(K_j, V_j, dK_j, dV_j)` in L1. A **row packet** `R_i` carries `Q_i`, `dO_i`, packed statistics derived from `L_i` and `D_i`, and the running `dQ_i` over the NoC. Only one core updates a given row at a time, so neither schedule needs DRAM atomics or a global barrier.

---

## 2. Scheduling the row packets

`RelaySchedule` uses one-based core and block IDs and zero-based timesteps. Each core processes one block pair per step. The counts below are for **one query head**, not measured runtimes.

| Per query head | Causal: parity snake | Full: folded ring |
|---|---|---|
| Cores per group `C` | `T / 2` (even `T`, `C ≥ 2`) | `T` (`C ≥ 3`) |
| Columns owned by core `c` | `c` and `T + 1 − c`, one resident at a time | `c` throughout |
| Timesteps `t` | `0..T` | `0..T−1` |
| Block pairs | `T(T + 1) / 2` | `T²` |
| Diagonal blocks | Lower triangle only | Entire block |
| Partial `dQ` in DRAM | Spill and reload if a row becomes inactive and resumes | Never; only the final write |

### 2.1 Causal attention: parity snake

Under a **causal mask**, only the lower triangle of `(row i, col j)` block pairs (`j ≤ i`) is live — column 1 has `T` blocks to compute while column `T` has only 1. To avoid DRAM atomics *and* avoid reading `Q, dO, dQ` from DRAM every step, we need a schedule across `C` cores that solves four constraints simultaneously:

1. **Every core stays busy at every timestep:** balance the causal triangle so no core sits idle waiting on heavier columns.
2. **Zero `dQ_i` conflicts:** at any timestep, no two cores ever work on the same row `i` — eliminating `atomicAdd` completely.
3. **1-hop neighbor packet sharing:** when a row remains active at `t + 1`, its packet stays on the same core or moves directly to an adjacent core instead of going through DRAM.
4. **Stationary K/V columns in L1:** each core holds its K/V column in local L1 and swaps it with DRAM as rarely as possible.

The parity-snake schedule satisfies all four at once over `T = 2C` sequence blocks and `T + 1` timesteps:

![Causal Relay SDPA Backward — Parity-Snake Schedule](images/relay_sdpa_bw_snake.gif)

For the causal schedule equations and proofs of balance, 1-hop locality, link collision freedom, and the `≤ 2` DRAM loads/step bound, see *"FlashAttention Backward Pass on a NoC-Connected Core Grid"* (B. Klockiewicz, 2026).

### 2.2 Full attention: folded ring

Disabling the diagonal mask alone would still skip the blocks above the diagonal. Instead, `RelayScheduleMode::Full` gives every core one equally tall column. At `t = 0`, core `c` loads row `c` and starts its `dQ` without reading a gradient seed. Each subsequent step moves every packet to the next core, wrapping from `C` to `1`.

For `S = 256` and `Bt = 2`, each block contains 64 tokens. The four packets move in parallel. Read **down** a column to see which rows update its local `dK, dV`, or follow **R1** to see `dQ₁` accumulate across all four columns:

```text
                  Core 1   Core 2   Core 3   Core 4
Resident column     KV1      KV2      KV3      KV4
                ────────────────────────────────────
t = 0                R1       R2       R3       R4
t = 1                R4       R1       R2       R3
t = 2                R3       R4       R1       R2
t = 3                R2       R3       R4       R1
Final dQ write      dQ2      dQ3      dQ4      dQ1

R1: DRAM → C1 → C2 → C3 → C4 → DRAM[dQ1]
R4: DRAM → C4 → C1 → C2 → C3 → DRAM[dQ4]
```

The last core writes the completed `dQ` directly to the row's output address. Each row visits `C` cores but makes only `C − 1` core-to-core transfers. It never returns to its starting core.

```text
pair(c, t):        j = c,  i = 1 + ((c − 1 − t + C) mod C)
column_at(i, t):   j = 1 + ((i − 1 + t) mod C)    for 0 ≤ t < C
```

At fixed `t`, the row IDs are a permutation: no two cores update the same `dQ`. At fixed `i`, the column IDs visit every `j` exactly once. Each row stays active for the entire head, so the causal spill/reload and endpoint multicast paths never fire. The ring needs at least three cores so the previous and next credit neighbors are distinct; odd core counts work too.

## 3. Placing Core Groups on the Blackhole Grid

### 3.1 Block Size Selection and Rectangular Group Factoring

`find_relay_plan` (`relay_layout.cpp`) maps a shape `(B, H, S, d)` onto the device compute grid `(gx, gy)` (e.g., 12×10 = 120 cores on Blackhole Galaxy / 1-col harvested P150; 11×10 = 110 cores on 2-col harvested P150 / LoudBox):

1. **Try `Bt` in `{4, 2, 1}`** (block height `Br = 128, 64, 32` tokens, largest first, unless overridden by `block_tiles`):
   - Require exact divisibility: `S = 2 · C · Bt · 32` with `C ≥ 2` for causal, or `S = C · Bt · 32` with `C ≥ 3` for full.
   - Require all 22 circular buffers (`relay_cb_bytes(Bt, Wt)`) to fit within available core L1.
2. **Factor `C` into a rectangle `w × h = C`** (`best_group_shape`):
   - Enumerate all `h ∈ [1, gy]` dividing `C` with `w = C / h ≤ gx`.
   - Maximize group capacity on the grid:

```text
capacity = ⌊gx / w⌋ × ⌊gy / h⌋
```

   - Tie-break toward wider rectangles (larger `w`).

### 3.2 Serpentine Core Placement and Scoped Multicasts

Up to `active_groups = min(capacity, B * Hk)` identical `w × h` rectangles are tiled **row-major** across the grid starting from `(0, 0)` (`relay_group_range`). Unused cores outside the union of active rectangles (`relay_plan_region`) receive no kernels, CBs, or semaphores.

**TODO:** Benchmark column-major versus row-major group placement with the same group shape and active group count, especially when only part of the grid is used.

Inside each `w × h` rectangle, `RelaySchedule::snake_index_of` maps each core ID to a path position `k = 0..C-1`. Both modes use the same serpentine mapping from path position to grid coordinates (`relay_core_of`):

- Row `r = k / w`
- Even rows (`r % 2 == 0`): left to right (`col = k % w`)
- Odd rows (`r % 2 == 1`): right to left (`col = w - 1 - (k % w)`)

**Causal example:** `S = 2048, Bt = 4` (`C = 8`, `4 × 2` rectangles on a `12 × 10` grid → `capacity = 15` groups):

```text
Grid (12 x 10): 3 groups across x 5 groups down = 15 core groups (120/120 cores)

+-------------------+-------------------+-------------------+
|  Group 0 (4 x 2)  |  Group 1 (4 x 2)  |  Group 2 (4 x 2)  |
|  C2 → C4 → C6 → C8|  C2 → C4 → C6 → C8|  C2 → C4 → C6 → C8|
|                  ↓|                  ↓|                  ↓|
|  C1 ← C3 ← C5 ← C7|  C1 ← C3 ← C5 ← C7|  C1 ← C3 ← C5 ← C7|
+-------------------+-------------------+-------------------+
|  Group 3 (4 x 2)  |  Group 4 (4 x 2)  |  Group 5 (4 x 2)  |
|       ...         |       ...         |       ...         |
+-------------------+-------------------+-------------------+
```

The causal layout preserves two properties:

1. **Adjacent cores on the path:** consecutive snake indices `(k, k + 1)` are horizontally adjacent within a row or vertically adjacent at row turns (`C8 → C7` above).
2. **Scoped `E1`/`E2` multicasts:** Each group is a single axis-aligned `CoreRange`, so `C1` and `C2` publish `E1`/`E2` with one `noc_semaphore_set_multicast_loopback_src` targeting only their own `w × h` bounding box — groups are completely independent.

**Full example:** `S = 1024, Bt = 4` uses the same eight-core rectangle. Placing cores in numerical order would put `C8` and `C1` at opposite ends of the path. Instead, `snake_core_at(k)` alternates IDs from the two ends of the ring:

```text
Packet direction:  C1 → C2 → C3 → C4 → C5 → C6 → C7 → C8 → C1

Path position k:     0    1    2    3       Core IDs on the grid:   C1   C8   C2   C7
                     7    6    5    4                               C5   C4   C6   C3
```

The wraparound `C8 → C1` spans one path position; `C1 → C2` spans two. Every ring edge spans **at most two path positions**. The reader sends directly to its destination, so `C8` does not process a packet going from `C1` to `C2`.

### 3.3 Blackhole 12×10 Grid Utilization (`d = 128`, auto `Bt = 4`)

Each row shows two sequence lengths that produce the **same group shape**. Capacity counts concurrent groups, not query heads per second.

| Causal `S` | Full `S` | Cores/group `C` | Group shape `w × h` | `capacity` | Active cores (when `B·Hk ≥ capacity`) | Utilization |
|---:|---:|---:|---|---:|---:|---:|
| 1024 | 512 | 4 | `4 × 1` | 30 | 120 / 120 | 100% |
| 2048 | 1024 | 8 | `4 × 2` | 15 | 120 / 120 | 100% |
| 4096 | 2048 | 16 | `4 × 4` | 6 | 96 / 120 | 80% |
| 8192 | 4096 | 32 | `4 × 8` | 3 | 96 / 120 | 80% |
| 16384 | 8192 | 64 | `8 × 8` | 1 | 64 / 120 | 53% |
| 30720 | 15360 | 120 | `12 × 10` | 1 | 120 / 120 | 100% |

At **fixed `S = 4096` and `Bt = 4`**, both modes have `T = 32` blocks. Causal runs `16 × 33 = 528` block pairs on 16 cores; full runs `32 × 32 = 1024` on 32 cores. The extra work goes to twice as many cores per head, not twice as many steps per core. The grid fits three full groups instead of six causal groups, with the same per-core CB footprint (§5.3).

Because groups are axis-aligned rectangles and `find_relay_plan` picks the largest fitting `Bt`, sequences whose `C` does not tile `12 × 10` evenly leave remainder cores idle, and small `B · Hk < capacity` uses only `B · Hk` groups.

---

## 4. Multiple Heads and Grouped-Query Attention (GQA)

### 4.1 Distributing Multiple Heads Across Groups (and Time)

One core group of `C` cores processes one `(batch, query_head)` slice in `steps_per_head = last_step() + 1` steps: `T + 1` for causal or `T` for full. A real input has `B * H` query heads sharing `B * Hk` KV heads (`group_size = H / Hk`; standard MHA has `Hk = H`), while the chip fits `capacity` independent core groups side by side (§3).

`relay_assign_groups` (`relay_layout.cpp`) handles this in two layers — **parallel across groups, sequential within a group**:

1. **Across groups (space):** Distribute the `B * Hk` KV heads round-robin across `groups = min(capacity, B * Hk)` core groups, so all active groups run in parallel with zero cross-group communication.
2. **Within each group (time):** Each group `g` receives four O(1) strided parameters (`first_kv = g`, `num_kv = ceil((B * Hk - g) / groups)`, `kv_stride = groups`, `group_size = H / Hk`) in its runtime args and loops over `kv = first_kv + r * kv_stride` and `gi ∈ [0, group_size)`, computing `bh = kv * group_size + gi` directly inside the kernels. Because runtime arg count is constant (9 uint32s on reader/writer, 3 on compute), there is no per-group head limit.

For example, with `B = 2, H = 8, Hk = 4` (8 KV heads, 2 query heads each = 16 query heads total) on a grid with `capacity = 3` groups:

```text
Group 0:  [KV 0: Q0, Q1]  →  [KV 3: Q6, Q7]  →  [KV 6: Q12, Q13]   (6 heads)
Group 1:  [KV 1: Q2, Q3]  →  [KV 4: Q8, Q9]  →  [KV 7: Q14, Q15]   (6 heads)
Group 2:  [KV 2: Q4, Q5]  →  [KV 5: Q10, Q11]                      (4 heads)
```

**No barrier between heads:** Each group counts one continuous step index `s = n · steps_per_head + t`, where `n` is the zero-based head index within the group. Ready and credit tags use `s`, and the two packet slots alternate on `s % 2`. A core can prefetch the next head while peers finish the current one. For a three-core full ring, the first head uses slots `0, 1, 0`, so the next head starts in slot `1`, not `0`.

### 4.2 GQA Without Atomics or Workspace Buffers

In GQA, multiple query heads (`group_size = H / Hk`) share one KV head and must sum their contributions into the same `(dK, dV)` slice. Because `relay_assign_groups` assigns all query heads of a KV head **consecutively to the same core group**, no two core groups ever write the same `(dK, dV)` memory — avoiding both DRAM atomics and post-kernel partial-gradient reductions.

Within each KV head's inner loop `gi ∈ [0, group_size)`, writer and compute derive the three boundary conditions directly from `gi`:

| Condition | Expression | Meaning |
|---|---|---|
| `seeded` | `gi > 0` | Earlier query heads contributed to `dK, dV`. Only a causal column swap needs to reload those partials from DRAM. |
| `carry_in` | `gi > 0` | Previous iteration on this group shared the same KV head. |
| `carry_out` | `gi + 1 < group_size` | Next iteration on this group shares the same KV head. |

#### In-L1 Boundary Carry-Over

In full attention each core loads its column once per KV head, accumulates `dK, dV` across all `group_size` query heads in L1, and writes them once after the last query head. Each query head still produces its own `dQ`.

1. **Across a GQA boundary (`carry_out` → `carry_in`):**
   - At `t = last_step()`, writer skips writing `dK, dV` to DRAM and compute skips `handover_column_gradients`.
   - At `t = 0` of the next query head, `column_starts` is `false`: writer skips loading `K, V` and DRAM `dK, dV` seeds, compute skips re-transposing `K` to `K^T`, and `update_column_gradients` keeps accumulating straight onto `cb_grad_key_accum` and `cb_grad_value_accum` via packer L1 accumulation (`pack_reconfig_l1_acc(1)`).
2. **At mid-head column swaps (causal only, `j0 → j1` and `j1 → j0`):**
   - On `gi == 0` (`!seeded`): the first visit to `j0` and `j1` overwrites DRAM directly (so output tensors `dK, dV` do **not** require zero-initialization); the revisit to `j0` reloads its earlier partial.
   - On `gi > 0` (`seeded`): every swap issues a deferred read of the running `dK, dV` from DRAM into `cb_grad_{key,value}_seed` (after `K, V` and the first row's statistics, so it overlaps compute). When compute finishes the column run, `handover_column_gradients` adds the new L1 accumulator onto the seed buffer via `pack_reconfig_l1_acc(1)` before writer flushes it back to DRAM.
3. **Deferred `dV` scaling stays exact:** Because compute accumulates unscaled `P'^T · dO = (1 / √d) · P^T · dO` and only multiplies by `√d` (`inv_scaler_bits`) inside `handover_column_gradients`, carrying `cb_grad_value_accum` across query heads adds unscaled contributions cleanly and rescales once at handover.

---

## 5. Inside One Tensix Core: 3-RISC Pipeline, L1 Layout, and Numerics

### 5.1 RISC and NoC Partitioning

Both schedules run the same three kernels. The diagram includes the causal-only paths: inter-streak `dQ` reloads, column swaps, deferred `dK/dV` seed loads, and `E1/E2` multicasts. Full attention skips those paths.

```text
                  DRAM (Q, dO, seed, D, dQ)          Neighbor cores (snake or ring)
                             ▲                                        ▲
                             │ NOC_1                                  │ NOC_1 (packets + credits)
                    ┌────────┴────────────────────────────────────────┴────────┐
                    │                RISCV_1 : Reader Kernel                   │
                    │  • Receive / DRAM-load row packets into 2-slot ping-pong │
                    │  • Wait on E1/E2 before reloading inter-streak dQ        │
                    │  • Forward immutable fields early, then dQ after compute │
                    │  • Release slot credit back to producer for step s + 2   │
                    └───────┬──────────────────────────┬───────────────────────┘
                            │ CBs (Q, dO, dQ,          │ c_31 (stats ready)
                            │  slot_release)           ▼
         ┌──────────────────▼───────────────┐   ┌──────────────────────────────┐
         │       TRISC0–2 : Compute         │   │  RISCV_0 : Writer Kernel     │
         │  • Transpose K → K^T on col load │◀──│  • Load K (TRID 1), V (TRID2)│
         │  • S^T = K Q^T, dP^T = V dO^T    │   │  • Gather & expand L, D stats│
         │  • Pack-thread SFPU exp & mul    │   │  • Deferred dK/dV seed loads │
         │  • dQ^T += K^T dS'^T (in-place)  │   │  • Flush dK, dV at handover │
         │  • dV += P'^T dO, dK += dS'^T Q  │──▶│  • Multicast E1/E2 (C1/C2)   │
         └──────────────────────────────────┘   └──────────────┬───────────────┘
                                                               │ NOC_0
                                                               ▼
                                             DRAM (K, V, dK, dV) + Group Mcast (E1, E2)
```

Writer uses `RISCV_0 / NOC_0` so its loopback multicast (`noc_semaphore_set_multicast_loopback_src`) matches `NOC_0`'s default `(x0, y0) → (x1, y1)` coordinate ordering, while reader uses `RISCV_1 / NOC_1`.

### 5.2 Double-Buffered Credit Flow Control and Overlap

All cores in a group allocate identical CBs on the same core range, so every L1 buffer sits at the **exact same local address** on every core. A sender writes directly into its neighbor's `slot = (s + 1) % 2` buffer without address exchange.

Both schedules allocate eight semaphores per core. Full attention uses only the ready and credit protocol; the four spill-related semaphores remain unused.

| Semaphore | Direction / Role |
|---|---|
| `Ready0`, `Ready1` | Sender notifies receiver that slot `0` or `1` holds step `u`'s complete packet (value `u + 1`). |
| `CreditFromPrev`, `CreditFromNext` | Receiver notifies the next remote producer that slot `s % 2` is free for destination step `u = s + 2` (value `u + 1`). Initial destinations `u = 0, 1` need no credit. |
| `Endpoint1`, `Endpoint2` | Monotonic spill progress counters (`E1`, `E2`) loopback-multicast across the group by `C1` and `C2`. |
| `SpillDone` | Local reader → writer notification on `C1`/`C2` that an inter-streak `dQ` DRAM write has completed its barrier, authorizing `E1`/`E2` publication. |
| `PublishSrc` | Scratch L1 word holding the scalar value sourced by `noc_semaphore_set_multicast_loopback_src`. |

Key overlap techniques inside the step loop:

- **Split-TRID K/V loads:** Writer issues `K` on `TRID 1` and `V` on `TRID 2`, pushing `K` as soon as `TRID 1` finishes so compute transposes `K → K^T` while `V` is still streaming from DRAM.
- **Early immutable forwarding:** Once the neighbor's slot is available, reader can send `Q` and `dO` while compute runs. It sends `stat_block` early for a received packet, or with `dQ` for a freshly loaded packet. A NoC write barrier completes the payload before reader publishes `Ready`.
- **Next-step DRAM prefetch:** Right after receiving step `s`'s packet, if step `s + 1` starts a DRAM streak on this core, reader prefetches step `s + 1`'s immutable fields into the alternate ping-pong slot while step `s` computes.
- **Pack-thread SFPU overlap:** On Blackhole, `compute_scores` runs the `exp` and `P' * (dP - D)` SFPU operations directly on `TRISC_PACK` (`pack_sfpu::softmax_grad`) so `TRISC_MATH` can immediately start the next score group's matmuls on the other half of DST.

### 5.3 Circular Buffers and L1 Footprint

**Same per-core footprint at fixed `Bt` and `d`.** `for_each_relay_cb(Bt, Wt, ...)` allocates 22 circular buffers in either mode, including three aliased seed/output pairs. Causal assigns two columns to a core but keeps only one resident at a time. Full keeps its single column resident and reuses the same buffers, including the reserved mask tile. The figures below count CB storage, not all device L1 allocations.

For `Bt = 4, d = 128` (`Wt = 4`, `rowT = 16` tiles):

| Group | Circular buffers | Format | Size (`Bt=4, d=128`) |
|---|---|---|---:|
| Row packet (2-slot ping-pong) | `Q` (`c_0`), `dO` (`c_3`), `dQ` seed/out aliased (`c_15`/`c_17`), packed stats (`c_4`), DRAM stats staging (`c_5`), expanded `hi/lo` stats (`c_9, c_13, c_14, c_29`) | BF16 / FP32 | 386 KiB |
| Resident column (single-column) | `K` (`c_1`), `V` (`c_2`), `K^T` (`c_16`), `dK` seed/out aliased (`c_18`/`c_20`), `dK` accum (`c_19`), `dV` seed/out aliased (`c_21`/`c_23`), `dV` accum (`c_22`) | BF16 / FP32 | 352 KiB |
| Score scratch | `P'^T` (`c_10`), `dS'^T` (`c_12`) | FP32 | 128 KiB |
| Control & constants | Causal mask (`c_6`), fence/zero (`c_8`), `slot_release` (`c_7`), `stats_ready` (`c_31`) | BF16 / token | 4.25 KiB |
| **Total** | **22 CBs** | | **870.25 KiB** |

### 5.4 Transposed Execution and Precision

- **Transposed score layout:** Compute forms `S^T = K · Q^T` and `dP^T = V · dO^T` directly so key/query matmul operands require no extra transpose, and propagates `dQ^T` **tile-transposed** across the entire relay (including inter-streak DRAM spills). Only a row's final active visit transposes `dQ` back in-place (`transpose_packet_in_place`) before the final DRAM write.
- **Folded attention scale (`score_seed`):** Host precomputes `D = rowsum(dO ⊙ O)` in FP32 and `score_seed = -(L + 0.5 · ln(d)) · √d` (`relay_sdpa_bw.cpp`). Feeding `score_seed` into `S^T` and folding `a = 1 / √d` into the SFPU `exp` constant produces `P'^T = a · P^T` and `dS'^T = a · dS^T` directly — avoiding extra scaling passes on `dQ` and `dK`, and rescaling `dV` by `√d` once at column handover.
- **Split `hi + lo` BF16 statistics:** Each row's FP32 `score_seed` and `-D` are split into two BF16 halves (`hi + lo` to 14 mantissa / 15 significand bits, 256 B per tile row in `c_4`) so both halves stay in BF16 (matching `K, V, Q, dO`) and accumulate into FP32 DST via 8-ELWADD B2D ROW broadcasts without any `FP32 ↔ BF16` SrcB format reconfiguration inside `compute_scores`.
- **FP32 gradient accumulators:** Running `dQ, dK, dV` accumulators (`c_15`, `c_19`, `c_22`) stay in FP32 with `fp32_dest_acc_en = true` and `UnpackToDestFp32`, so they pass between L1 and `DEST` at full 32-bit precision without ever going through the 19-bit `Src` register files.

---

## 6. Implementation Map and Constraints

### Source Files

| File | Role |
|---|---|
| `tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp` | Autograd mask selection, relay eligibility, backward dispatch and fallback |
| `tt-train/sources/ttml/nanobind/nb_ops.cpp` | Python `backward` and `is_causal` arguments for both mask overloads |
| `tt-train/sources/ttml/metal/ops/relay_sdpa_bw/relay_sdpa_bw.{hpp,cpp}` | Public entry point `ttml::metal::relay_sdpa_bw`, host `D` & `score_seed` precomputation, support check |
| `.../device/relay_schedule.hpp` | `constexpr RelaySchedule` for the causal snake and full ring, shared by host and all three kernels |
| `.../device/relay_layout.{hpp,cpp}` | CB inventory & L1 sizing, `Bt` & rectangle planner, serpentine core coordinates, GQA head assignment |
| `.../device/relay_sdpa_bw_device_operation.{hpp,cpp}` | TTNN device operation validation, output tensor specs (`FLOAT32` `dQ, dK, dV`), launch |
| `.../device/relay_sdpa_bw_program_factory.{hpp,cpp}` | Program descriptor assembly, per-group strided runtime args, `override_runtime_arguments` |
| `.../device/kernels/dataflow/relay_dataflow_utils.hpp` | Transposed causal mask fill, FP32 → `(hi, lo)` BF16 statistic split/expand, page read/write helpers |
| `.../device/kernels/dataflow/relay_sdpa_bw_reader.cpp` | `RISCV_1 / NOC_1` row-packet relay, DRAM loads/spills, `E1`/`E2` waits, credit flow control, prefetch |
| `.../device/kernels/dataflow/relay_sdpa_bw_writer.cpp` | `RISCV_0 / NOC_0` `K/V` loads, stat gather/expand, deferred `dK/dV` seeds, flushes, `E1`/`E2` multicast |
| `.../device/kernels/compute/relay_sdpa_bw_compute.cpp` | `TRISC0–2` transposed FlashAttention-2 backward, pack-thread SFPU `exp`/`mul`, L1 accumulation |
| `tt-train/tests/ops/relay_schedule_test.cpp` | Host tests for causal and full pair coverage, neighbor routing, locality and layout |
| `tt-train/tests/ops/relay_sdpa_bw_op_test.cpp` | GQA assignment, FP64 gradient comparisons, program cache and input validation for both modes |
| `tt-train/tests/ops/sdpa_relay_autograd_test.cpp` | Autograd gradients, three-core full ring dispatch and fallback |
| `tt-train/tests/python/test_relay_sdpa_bw.py` | Python dispatch, explicit mask rejection and full attention from the first query to every value |

### Current Scope and Constraints

- **Architecture:** Blackhole only (`ARCH_BLACKHOLE`).
- **Mask:** `AttentionMaskType::Causal` (default) or `AttentionMaskType::None` (full). No arbitrary masks or dropout in relay.
- **Tensors:** `Q, K, V, dO, O` are BF16 interleaved `TILE` with tile-only padding; `intermediates` (`L`) is FP32 `(B, H, S, 32)`. The Metal op returns FP32 `dQ, dK, dV`; autograd casts them to the input dtype before accumulating gradients.
- **Sequence & head dim:** `d % 32 == 0`, `Bt ∈ {1, 2, 4}`. A plan must satisfy the exact length formula below, fit the per-core L1 budget and factor `C` into a rectangle that fits `(gx, gy)`. The ceilings assume `Bt = 4` fits L1; not every shorter sequence fits.

| Mode | Exact sequence length | Minimum cores | Single-pass ceiling | `12×10` | `11×10` |
|---|---|---:|---|---:|---:|
| Causal | `S = 2 · C · Bt · 32` | 2 | `256 · gx · gy` | 30,720 | 28,160 |
| Full | `S = C · Bt · 32` | 3 | `128 · gx · gy` | 15,360 | 14,080 |
