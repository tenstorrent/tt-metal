# Choosing a Relay SDPA backward plan on Blackhole

Giving one head more cores shortens its schedule, but leaves fewer groups to
run other heads concurrently. The host planner compares both effects, including
the cost of moving partial gradients through DRAM. It can choose multiple
passes even when a single pass fits.

Start in [relay_planner.cpp](../sources/ttml/metal/ops/relay_sdpa_bw/device/relay_planner.cpp).
`find_relay_plan` searches block sizes, `best_plan_for_block_tiles` searches
group sizes, and `relay_modeled_time` ranks the feasible combinations. The
search uses device limits and shape metadata, not input values or timed launches.

## A worked example: why three cores can beat nine

Take `B=1, H=8, Hk=2, S=1056, d=128` on a 6×4 subgrid. Fix `block_tiles=4`
to isolate the choice of group size. Assume the circular buffers fit. The
sequence has 33 tile rows: eight complete 128-token blocks and one 32-token
tail. There are nine blocks to schedule, not eight or ten.

For **full attention**, compare two candidates:

- **Nine cores per group.** A ring finishes one head in nine steps. Only two
  groups fit in 24 cores, so eight query heads take four waves. Each group
  handles one KV head and its four query heads. The compute estimate is
  `4 × 9 × 28.25 ≈ 1017 µs`.
- **Three cores per group.** Eight groups fit. Each processes one query head
  in three passes of nine steps each. Four copies per KV head let all eight
  query heads run in one wave. The compute estimate is
  `(27 × 1.01 + 3 × 0.8) × 28.25 ≈ 838 µs`.

The three-core plan moves more data (60,948,480 vs 14,057,472 modeled bytes).
After accounting for DRAM, it still wins: **844 vs 1017 µs**. With **causal
attention**, the same three cores run a six-block diagonal, two three-row
sweeps, and a three-block tail diagonal. That is `7 + 3 + 3 + 5 = 18` steps
and four barriers. Its score is **621 µs**, just below the five-core
single-pass score of **624 µs** when both columns fit in L1 (**629 µs** with
swaps). These are model estimates, not benchmarks.
Automatic block sizing also compares other block sizes.

## Which candidates are legal?

The [op](../sources/ttml/metal/ops/relay_sdpa_bw/relay_sdpa_bw.cpp) expects
query shape `(B,H,S,d)` and K/V shape `(B,Hk,S,d)`, with `H` divisible by
`Hk`. Both `S` and `d` must be multiples of 32. Padding removes the requirement
that a sequence fill the last **block**, not the last **tile**. The kernels
exclude invalid positions from attention and only write valid gradient tiles.

1. Use the device compute grid or an in-bounds `sub_core_grid`. Let `P` be
   its core count, `T = S/32` and `Wt = d/32`.
2. Try `Bt = 1 … min(5,T)` tile rows per block. An explicit `block_tiles`
   fixes only `Bt`, in `1 … T`; it does not fix placement or pass count.
   Reject sizes where `relay_cb_bytes(Bt,Wt)` exceeds available per-core L1.
   The [buffer inventory](../sources/ttml/metal/ops/relay_sdpa_bw/device/relay_layout.hpp)
   counts aliased seed/output storage once. Attention weights and score
   gradients each require `Bt²` FP32 tiles.
3. Set `N = ceil(T/Bt)`. Search group sizes `C` starting at two, stopping
   at the smaller of `P` and the minimum single-pass size:
   `max(2,ceil(N/2))` for causal or `max(3,N)` for full. A two-core full
   ring would share a credit word between its two neighbors, so `C=2` is
   legal for full attention only in a linear multi-pass schedule.
4. Capacity is `floor(P/C)` groups. Reject a candidate if
   `ceil(B × H / capacity)` exceeds the writer's runtime argument budget.
   Each head needs three arguments. Multi-pass uses two more fixed arguments
   than single-pass. The eligibility check also verifies the actual maximum
   assigned load after selection.

The [layout](../sources/ttml/metal/ops/relay_sdpa_bw/device/relay_layout.cpp)
walks rows in alternating directions from the subgrid origin. Group `g` owns
path positions `[g × C, (g+1) × C)`. A group can cross a row boundary without
requiring a rectangle of area `C`. A partial first row, complete middle rows
and a partial last row need at most three multicast rectangles. Unused groups
and the final `P mod C` cells do not contribute work.

## From a group size to a schedule

[RelayHeadPlan](../sources/ttml/metal/ops/relay_sdpa_bw/device/relay_schedule.hpp)
describes work for one query head. Rows are query blocks; columns are KV blocks.
The schedule must visit each valid pair once. A later pass that revisits a
query row starts with its accumulated dQ, not zero.

**Causal.** For `N ≤ 2C`, use the [parity snake](RELAY_SDPA_BW.md).
Otherwise, process a diagonal triangle of `2C` blocks. If later rows remain,
stream them past each half of those columns in two linear sweeps. Each sweep
takes `max(C, remaining rows)` steps. The first reuses resident KV data from
the diagonal. Continue with the next diagonal, skipping the upper triangle
entirely. A final remainder of `r` blocks uses `max(2,ceil(r/2))` cores, with a
special one-step case for `r=1`.

**Full.** For `N ≤ C`, fold a ring onto the path. Otherwise, each of
`floor(N/C)` passes holds `C` KV columns stationary and streams all `N` rows.
For a remainder `r = N mod C > 0`, replicate those columns across `floor(C/r)`
sub-strips of width `r`. Divide the query rows as evenly as possible across
them. For example, `N=9, C=4` takes two nine-step passes and one final pass
with row counts `3,2,2,2`. The last pass costs three steps but four barriers:
the sub-strips must serialize updates to the same dK and dV.

## Assigning GQA heads

`relay_summarize_head_load` tries every copy count `R` from one through
`G = H/Hk`. There are `U = B × Hk` distinct batch/KV pairs. For pair `u`,
copy `r` owns local query indices `r, r+R, r+2R, … < G`. For example, with
`G=4, R=2`, one group can process indices 0 and 2 while another processes
1 and 3. Copies refer to gradient destinations, not replicated input tensors.

The planner visits units in order `r × U + u` (largest loads first), assigning
each to the least loaded group. It minimizes the busiest group's query count,
keeping the smallest `R` on ties. This is a load-balancing decision inside
each candidate, not a separate timing search over `R`.

`relay_assign_heads` materializes that order. The first query in a unit
initializes dK/dV; subsequent ones accumulate into the same destination.
Different copies never write the same destination. With `R > 1`,
`sum_grad_copies` views each partial gradient as `(R,B × Hk,S,d)` and sums
over `R`. Each query owns its dQ, so dQ needs no reduction.

## When both causal columns fit in L1

In one causal pass, core `c` owns columns `c` and `2C + 1 - c`. Odd cores
start at `c`, even cores at its partner. Each switches once to the other
column and then returns. With one slot, that return costs another K/V read and
a reload of the partial dK/dV. With two slots, the writer prefetches the
second column one step before the switch. Compute selects the slot by column
and keeps both gradient sums across consecutive queries of the same KV copy.
Only the last query writes dK/dV. The next copy starts fresh.

The second slot adds three BF16 blocks (K, V, transposed K) and two FP32
accumulators. The writer can send dK directly from its accumulator, freeing
one FP32 staging block. The net cost is `10 KiB × Bt × Wt` per core, or
160 KiB in the example. The planner checks the aligned buffer inventory and
records the result in `RelayPlan::dual_column`. A plan that fits only one
slot remains eligible. Full attention already keeps its single column in
L1; multi-pass schedules keep their existing handoffs.

For the five-core candidate, four independent KV copies each read K/V and
write dK/dV for 33 live tile rows. That costs `4 × 33 × 4 × (2 × 2048 +
2 × 4096) = 6,488,064` bytes. Including unchanged row traffic, the model
counts 36,569,088 bytes instead of 52,789,248.

The reader alternates consecutive DRAM pages across the two NoCs. Only
the dual-column causal writer does the same, starting on the opposite NoC.
Both paths wait for both NoCs before reusing a buffer. Striping changes
the route, not the byte count.

## Ranking candidates

The Blackhole calibration in `relay_modeled_time` uses microseconds:

```text
waves       = ceil(B × H / capacity)
step_us     = (Bt × (Bt + 4) + 10) × (37 / 55) × ((Wt + 1) / 5)
work        = total_steps                              (single pass)
            = 1.01 × total_steps + 0.8 × barrier_count (multiple passes)
compute_us  = waves × work × step_us
dram_us     = relay_dram_bytes(...) / 260000
score_ns    = round(1000 × cbrt(compute_us³ + dram_us³))
```

`relay_dram_bytes` counts valid tile transfers, including row statistics,
wraparound spills, partial dQ reloads and KV gradient updates. It distinguishes
`R × U` independent gradient destinations from subsequent queries that seed
from a previous result. The cubic combination approximates overlapping compute
and memory traffic: the larger cost dominates, but both matter near crossover.

The score is a ranking heuristic. It uses idealized waves, not the exact
greedy load, and does not separately time the final copy reductions, host
dispatch or preprocessing. Within a block size, a tie favors single-pass,
then the first group size encountered. Across block sizes, a tie keeps the
smaller `Bt`. If no candidate survives, `find_relay_plan` returns `nullopt`;
the direct `plan_relay_layout` call reports an error.

For regression checks, see `MultiPassHeadPlanVisitsEveryValidPairOnce` and
`DramBytesExactAndRooflineSensitive` in the
[host schedule tests](../tests/ops/relay_schedule_test.cpp).
