# Relay SDPA Backward on Blackhole (`relay_sdpa_bw`)

`ttml::metal::relay_sdpa_bw` implements fused Scaled Dot-Product Attention (SDPA) backward on Tenstorrent Blackhole. This guide focuses on the single-pass causal schedule (the default mask). [Full attention](#full-attention) uses the same row packets with a simpler schedule.

For current block sizing, grid placement, multi-pass schedules and GQA gradient
copies, see the [execution planner](RELAY_SDPA_BW_PLANNER.md). The rectangular
layout and single-pass limits below describe the original implementation.

It implements the lockless two-endpoint parity-snake row-packet relay algorithm from *"FlashAttention Backward Pass on a NoC-Connected Core Grid"* (B. Klockiewicz, 2026) and extends it to multi-head attention and Grouped-Query Attention (GQA) across multiple core groups on a 2D Tensix grid.

---

## 1. Motivation: Backward Attention Without Atomics

Given `Q, dO, O` of shape `(S, d)`, `K, V` of shape `(S, d)`, log-sum-exp `L` of shape `(S,)`, and `D = rowsum(dO ⊙ O)` of shape `(S,)`, split the sequence into `T` blocks of `Br = Bt * 32` tokens. For each causal block pair `(i, j)` with `1 ≤ j ≤ i ≤ T`, FlashAttention-2 backward performs five matrix multiplications and updates three gradient accumulators:

```text
1. Recompute probabilities:   S_ij  = (1 / √d) · Q_i · K_j^T
                              P_ij  = exp(S_ij - L_i)           (causal-masked if i == j)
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

`relay_sdpa_bw` exploits this by running **one fused backward pass** with **zero atomics**, **zero global barriers**, and **lower DRAM traffic**: column state `(K_j, V_j, dK_j, dV_j)` stays resident in core L1, while **row packets** `R_i = (Q_i, dO_i, L_i, D_i, dQ_i)` — including the running `dQ_i` accumulator — hop from core to neighboring core over the NoC along a conflict-free schedule.

---

## 2. How the Parity-Snake Relay Works: The Scheduling Problem

Under a **causal mask**, only the lower triangle of `(row i, col j)` block pairs (`j ≤ i`) is live — column 1 has `T` blocks to compute while column `T` has only 1. To avoid DRAM atomics *and* avoid reading `Q, dO, dQ` from DRAM every step, we need a schedule across `C` cores that solves four constraints simultaneously:

1. **Every core stays busy at every timestep:** balance the causal triangle so no core sits idle waiting on heavier columns.
2. **Zero `dQ_i` conflicts:** at any timestep, no two cores ever work on the same row `i` — eliminating `atomicAdd` completely.
3. **1-hop neighbor packet sharing:** when a row is active at consecutive timesteps, its packet stays on the same core or moves to an adjacent worker. Across gaps, the partial `dQ` spills to DRAM and is reloaded.
4. **Stationary K/V columns in L1:** each core holds its K/V column in local L1 and swaps it with DRAM as rarely as possible.

The parity-snake schedule satisfies all four at once over `T = 2C` sequence blocks and `T + 1` timesteps.

For the closed-form schedule equations and formal proofs of balance, 1-hop locality, link collision freedom, and the `≤ 2` DRAM loads/step bound, see *"FlashAttention Backward Pass on a NoC-Connected Core Grid"* (B. Klockiewicz, 2026).

### Full attention

With `mask=None, is_causal=False` (`AttentionMaskType::None` in Metal), every query attends to every key. All columns have the same amount of work, so each core keeps **one K/V column** in L1. The row packets move around a folded ring, carrying `dQ` as before. No column pairing, K/V swaps or intermediate `dQ` spills are needed.

An explicit mask overrides `is_causal` with `SDPABackward.Default`. `SDPABackward.Relay` rejects explicit masks.

**Schedule.** At step `0`, each packet starts on its matching core. All packets advance one core around the ring per step. After `C` steps, every packet has visited all `C` K/V columns exactly once. Its last core writes the completed `dQ` to DRAM instead of forwarding it again.

**Why fold the ring?** Placing cores in ring order along the serpentine path would put the wraparound pair at opposite ends. Instead, interleave the outward and return legs. For eight cores:

```text
Path position:   0   1   2   3   4   5   6   7
Core on path:   C1  C8  C2  C7  C3  C6  C4  C5

Ring order:     C1 → C2 → C3 → C4 → C5 → C6 → C7 → C8 → C1
Path positions:  0 →  2 →  4 →  6 →  7 →  5 →  3 →  1 →  0
```

Each leg advances by two path positions. The turns (`C4 → C5` and `C8 → C1`) span just one. Each transfer goes directly to the next ring core; the skipped worker does not forward the packet. This bounds distance **along the path**, not the number of physical NoC links.

For example, packet **R8** starts on C8, wraps to C1 and finishes on C7 after seven transfers.

## 3. Placing Core Groups on the Blackhole Grid

### 3.1 Block Size Selection and Rectangular Group Factoring

`find_relay_plan` (`relay_layout.cpp`) maps a shape `(B, H, S, d)` onto the device compute grid `(gx, gy)` (e.g., 12×10 = 120 cores on Blackhole Galaxy / 1-col harvested P150; 11×10 = 110 cores on 2-col harvested P150 / LoudBox):

1. **Try `Bt` in `{4, 2, 1}`** (block height `Br = 128, 64, 32` tokens, largest first, unless overridden by `block_tiles`):
   - Require exact divisibility: `S = 2 · C · Bt · 32` with `C ≥ 2` for causal, or `S = C · Bt · 32` with `C ≥ 3` for full attention.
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

Both modes use the same serpentine path (`relay_core_of`). Full attention folds the ring onto the path in order `1, C, 2, C − 1, …`, so consecutive ring neighbors are at most two path positions apart. Causal attention uses parity-snake order. Path positions `k = 0..C-1` map to the grid as follows:

- Row `r = k / w`
- Even rows (`r % 2 == 0`): left to right (`col = k % w`)
- Odd rows (`r % 2 == 1`): right to left (`col = w - 1 - (k % w)`)

For example, with causal attention and `S = 2048, Bt = 4` (`C = 8`, `4 × 2` rectangles on a `12 × 10` grid → `capacity = 15` groups):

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

This layout preserves two hardware properties simultaneously:

1. **Adjacent workers:** consecutive snake indices are horizontal neighbors within a row or vertical neighbors at row turns (`C8 → C7` above). A grid hop need not be a single physical link.
2. **Scoped `E1`/`E2` multicasts:** Each group is a single axis-aligned `CoreRange`, so `C1` and `C2` publish `E1`/`E2` with one `noc_semaphore_set_multicast_loopback_src` targeting only their own `w × h` bounding box — groups are completely independent.

### 3.3 Causal Blackhole 12×10 Grid Utilization (`d = 128`, auto `Bt = 4`)

| Sequence `S` | Cores/group `C` | Group shape `w × h` | `capacity` | Active cores (when `B·Hk ≥ capacity`) | Utilization |
|---:|---:|---|---:|---:|---:|
| 1024 | 4 | `4 × 1` | 30 | 120 / 120 | 100% |
| 2048 | 8 | `4 × 2` | 15 | 120 / 120 | 100% |
| 4096 | 16 | `4 × 4` | 6 | 96 / 120 | 80% |
| 8192 | 32 | `4 × 8` | 3 | 96 / 120 | 80% |
| 16384 | 64 | `8 × 8` | 1 | 64 / 120 | 53% |
| 30720 | 120 | `12 × 10` | 1 | 120 / 120 | 100% |

Because groups are axis-aligned rectangles and `find_relay_plan` picks the largest fitting `Bt`, sequences whose `C` does not tile `12 × 10` evenly leave remainder cores idle, and small `B · Hk < capacity` uses only `B · Hk` groups.

---

## 4. Multiple Heads and Grouped-Query Attention (GQA)

### 4.1 Distributing Multiple Heads Across Groups (and Time)

One group of `C` cores processes one `(batch, query_head)` slice in `steps_per_head = last_step() + 1` steps: `T + 1` for causal attention and `T = C` for full attention. A real input has `B * H` query heads sharing `B * Hk` KV heads (`group_size = H / Hk`; standard MHA has `Hk = H`), while the chip fits `capacity` independent core groups side by side (§3).

`relay_assign_groups` (`relay_layout.cpp`) handles this in two layers — **parallel across groups, sequential within a group**:

1. **Across groups (space):** Distribute the `B * Hk` KV heads round-robin across `groups = min(capacity, B * Hk)` core groups, so all active groups run in parallel with zero cross-group communication.
2. **Within each group (time):** Each group `g` receives four O(1) strided parameters (`first_kv = g`, `num_kv = ceil((B * Hk - g) / groups)`, `kv_stride = groups`, `group_size = H / Hk`) in its runtime args and loops over `kv = first_kv + r * kv_stride` and `gi ∈ [0, group_size)`, computing `bh = kv * group_size + gi` directly inside the kernels. Because runtime arg count is constant (9 uint32s on reader/writer, 3 on compute), there is no per-group head limit.

For example, with `B = 2, H = 8, Hk = 4` (8 KV heads, 2 query heads each = 16 query heads total) on a grid with `capacity = 3` groups:

```text
Group 0:  [KV 0: Q0, Q1]  →  [KV 3: Q6, Q7]  →  [KV 6: Q12, Q13]   (6 heads)
Group 1:  [KV 1: Q2, Q3]  →  [KV 4: Q8, Q9]  →  [KV 7: Q14, Q15]   (6 heads)
Group 2:  [KV 2: Q4, Q5]  →  [KV 5: Q10, Q11]                      (4 heads)
```

**No barrier between heads:** Each group counts steps continuously as `s = n · steps_per_head + t`. Semaphore counters keep increasing and the ping-pong buffer alternates on `s % 2`. A core can start head `n + 1` while peers finish head `n`, without draining the pipeline or resetting semaphores.

### 4.2 GQA Without Atomics or Workspace Buffers

In GQA, multiple query heads (`group_size = H / Hk`) share one KV head and must sum their contributions into the same `(dK, dV)` slice. Because `relay_assign_groups` assigns all query heads of a KV head **consecutively to the same core group**, no two core groups ever write the same `(dK, dV)` memory — avoiding both DRAM atomics and post-kernel partial-gradient reductions.

Within each KV head's inner loop `gi ∈ [0, group_size)`, writer and compute derive the three boundary conditions directly from `gi`:

| Condition | Expression | Meaning |
|---|---|---|
| `seeded` | `gi > 0` | Earlier query heads contributed to `dK, dV`. Only causal column swaps need DRAM seeds. |
| `carry_in` | `gi > 0` | Previous iteration on this group shared the same KV head. |
| `carry_out` | `gi + 1 < group_size` | Next iteration on this group shares the same KV head. |

#### In-L1 Boundary Carry-Over

1. **Across a GQA boundary (`carry_out` → `carry_in`):**
   - At `t = last_step()`, writer skips writing `dK, dV` to DRAM and compute skips `handover_column_gradients`.
   - At `t = 0` of the next query head, `column_starts` is `false`: writer skips loading `K, V` and DRAM `dK, dV` seeds, compute skips re-transposing `K` to `K^T`, and `update_column_gradients` keeps accumulating straight onto `cb_grad_key_accum` and `cb_grad_value_accum` via packer L1 accumulation (`pack_reconfig_l1_acc(1)`).
   - Full attention keeps `K, V` and the running `dK, dV` in L1 through all sharing query heads and flushes once at the end. It needs no DRAM seeds or endpoint publications.
2. **At mid-head column swaps (causal only, `j0 → j1` and `j1 → j0`):**
   - On `gi == 0` (`!seeded`): the first visit to `j0` and `j1` overwrites DRAM directly (so output tensors `dK, dV` do **not** require zero-initialization); the revisit to `j0` reloads its earlier partial.
   - On `gi > 0` (`seeded`): every swap issues a deferred read of the running `dK, dV` from DRAM into `cb_grad_{key,value}_seed` (after `K, V` and the first row's statistics, so it overlaps compute). When compute finishes the column run, `handover_column_gradients` adds the new L1 accumulator onto the seed buffer via `pack_reconfig_l1_acc(1)` before writer flushes it back to DRAM.
3. **Deferred `dV` scaling:** Compute accumulates `P'^T · dO = (1 / √d) · P^T · dO` across carried heads and multiplies by `√d` (`inv_scaler_bits`) once in `handover_column_gradients`.

---

## 5. Inside One Tensix Core: 3-RISC Pipeline, L1 Layout, and Numerics

### 5.1 RISC and NoC Partitioning

For both causal and full attention, the reader chooses a NoC once per neighbor at startup. It compares the two wraparound distances in translated worker coordinates (`NOC_0` increases x and y, `NOC_1` decreases them). This estimates the shorter path; harvested cores can change physical distances. Packet data and `Ready` use the same route. The receiver chooses its return route for credits independently.

```text
                    DRAM (Q, dO, L, D, dQ)           Neighbor cores (snake or ring)
                             ▲                                        ▲
                             │ NOC_1                                  │ NOC_0 or NOC_1 (packets + credits)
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
         │  • dQ^T += K^T dS'^T (in-place)  │   │  • Flush dK, dV on col swap  │
         │  • dV += P'^T dO, dK += dS'^T Q  │──▶│  • Multicast E1/E2 (C1/C2)   │
         └──────────────────────────────────┘   └──────────────┬───────────────┘
                                                               │ NOC_0
                                                               ▼
                                             DRAM (K, V, dK, dV) + Group Mcast (E1, E2)
```

Both dataflow kernels use `DM_DYNAMIC_NOC`. Reader DRAM traffic stays on `NOC_1`; writer DRAM traffic and causal endpoint multicasts stay on `NOC_0`.

### 5.2 Double-Buffered Credit Flow Control and Overlap

All cores in a group allocate identical CBs on the same core range, so every L1 buffer sits at the **exact same local address** on every core. A sender writes directly into its neighbor's `slot = (s + 1) % 2` buffer without address exchange.

Eight semaphores per core coordinate the pipeline:

| Semaphore | Direction / Role |
|---|---|
| `Ready0`, `Ready1` | Sender notifies receiver that slot `0` or `1` holds step `u`'s complete packet (value `u + 1`). |
| `CreditFromPrev`, `CreditFromNext` | Receiver notifies its snake neighbors that slot `s % 2` is free for destination step `u = s + 2` (value `u + 1`). Initial destinations `u = 0, 1` need no credit. |
| `Endpoint1`, `Endpoint2` | Monotonic spill progress counters (`E1`, `E2`) loopback-multicast across the group by `C1` and `C2`. |
| `SpillDone` | Local reader → writer notification on `C1`/`C2` that an inter-streak `dQ` DRAM write has completed its barrier, authorizing `E1`/`E2` publication. |
| `PublishSrc` | Scratch L1 word holding the scalar value sourced by `noc_semaphore_set_multicast_loopback_src`. |

Key overlap techniques inside the step loop:

- **Split-TRID K/V loads:** Writer issues `K` on `TRID 1` and `V` on `TRID 2`, pushing `K` as soon as `TRID 1` finishes so compute transposes `K → K^T` while `V` is still streaming from DRAM.
- **Early immutable forwarding:** Once the neighbor's slot is available, the reader sends `Q` and `dO` while compute runs. It forwards packed statistics early if already available, otherwise with `dQ`. The reader drains the selected NoC before publishing `Ready` and both NoCs before releasing the slot.
- **Next-step DRAM prefetch:** Right after receiving step `s`'s packet, if step `s + 1` starts a DRAM streak on this core, reader prefetches step `s + 1`'s immutable fields into the alternate ping-pong slot while step `s` computes.
- **Pack-thread SFPU overlap:** On Blackhole, `compute_scores` runs the `exp` and `P' * (dP - D)` SFPU operations directly on `TRISC_PACK` (`pack_sfpu::softmax_grad`) so `TRISC_MATH` can immediately start the next score group's matmuls on the other half of DST.

### 5.3 Circular Buffers and L1 Footprint

Every core allocates 22 circular buffers (with 3 aliased seed/output pairs so compute accumulates directly onto the seed buffer in place, zero extra L1 copies). For `Bt = 4, d = 128` (`Wt = 4`, `rowT = 16` tiles):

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
| `tt-train/sources/ttml/metal/ops/relay_sdpa_bw/relay_sdpa_bw.{hpp,cpp}` | Public entry point `ttml::metal::relay_sdpa_bw`, host `D` & `score_seed` precomputation, support check |
| `.../device/relay_schedule.hpp` | Integer-only `constexpr RelaySchedule` shared identically by host and all 3 kernels |
| `.../device/relay_layout.{hpp,cpp}` | CB inventory & L1 sizing, `Bt` & rectangle planner, serpentine core coordinates, GQA head assignment |
| `.../device/relay_sdpa_bw_device_operation.{hpp,cpp}` | TTNN device operation validation, output tensor specs (`FLOAT32` `dQ, dK, dV`), launch |
| `.../device/relay_sdpa_bw_program_factory.{hpp,cpp}` | Program descriptor assembly, per-group strided runtime args, `override_runtime_arguments` |
| `.../device/kernels/dataflow/relay_dataflow_utils.hpp` | Transposed causal mask fill, FP32 → `(hi, lo)` BF16 statistic split/expand, page read/write helpers |
| `.../device/kernels/dataflow/relay_sdpa_bw_reader.cpp` | `RISCV_1` per-neighbor NoC routing, DRAM loads/spills, `E1`/`E2` waits, credit flow control, prefetch |
| `.../device/kernels/dataflow/relay_sdpa_bw_writer.cpp` | `RISCV_0 / NOC_0` `K/V` loads, stat gather/expand, deferred `dK/dV` seeds, flushes, `E1`/`E2` multicast |
| `.../device/kernels/compute/relay_sdpa_bw_compute.cpp` | `TRISC0–2` transposed FlashAttention-2 backward, pack-thread SFPU `exp`/`mul`, L1 accumulation |
| `tt-train/tests/ops/relay_schedule_test.cpp` | Host schedule & layout invariant tests (schedule, snake locality, endpoint spills, serpentine coordinates, region packing) |
| `tt-train/tests/ops/relay_sdpa_bw_op_test.cpp` | Host GQA assignment tests, on-device cache and validation tests, and FP64 gradient checks for causal and full MHA/GQA |

### Current Scope and Constraints

- **Architecture:** Blackhole only (`ARCH_BLACKHOLE`).
- **Mask:** Causal (default) or full attention. Arbitrary masks are not supported.
- **Tensors:** `Q, K, V, dO, O` are BF16 interleaved `TILE` with tile-only padding; `intermediates` (`L`) is FP32 `(B, H, S, 32)`; outputs `dQ, dK, dV` are FP32.
- **Sequence & head dim:** `d % 32 == 0`, `Bt ∈ {1, 2, 4}`, and `C` must fit a rectangle on the compute grid `(gx, gy)` as in §3.1. The single-pass ceiling is `256 · gx · gy` tokens for causal and `128 · gx · gy` for full attention (30,720 and 15,360 on a `12×10` grid).
