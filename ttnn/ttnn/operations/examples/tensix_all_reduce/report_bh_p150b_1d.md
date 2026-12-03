# Tensix rectangular all-reduce — Blackhole 1-D groups

box=`bh-50-special-adamjanovic-for-reservation-188663` · arch=BLACKHOLE · BH p150b 11×10 = 110 Tensix cores ·
AICLK 1350 MHz · N=5 interleaved (median) · kernel-iters=10

A one-off probe, not checked in (the test's `_make_input` /
`_runners` with `interleaved_ns`; every cell correctness-gated first). `1x8` × 8 groups = 64 of the 110 Tensix
cores, the same placement as the README's `1x8` regimes.

Motivation: a block-sharded op that combines per grid row has 1-D reduction groups (lines of 8 on an
8-wide shard grid) — exactly this topology.

## Full variant comparison at 8 tiles/core

| Placement | Group | Groups | Cores | Method | Median ns | Std / median | vs root |
|---|---:|---:|---:|---|---:|---:|---:|
| custom | 1x8 | 8 | 64 | reduce_root_mcast | 3190.1 | 0.4% | 1.00x |
| custom | 1x8 | 8 | 64 | **reduce_scatter_mcast** | **1963.3** | 0.7% | **1.62x** |
| custom | 1x8 | 8 | 64 | tree_reduce_mcast | 3189.6 | 0.1% | 1.00x |

`tree_reduce_mcast` lands within **0.02%** of `reduce_root_mcast`, empirically confirming the
README's claim that tree reduce collapses to the gather-to-root path on a 1-D group.

## Payload sweep — where reduce-scatter starts paying

| tiles/core | reduce_root_mcast | reduce_scatter_mcast | reduce-scatter vs root |
|---:|---:|---:|---:|
| 1 | 984.7 | 1315.1 | **0.75x** (loses) |
| 2 | 1305.8 | 1393.7 | **0.94x** (loses) |
| 4 | 1920.9 | 1541.9 | **1.25x** |
| 8 | 3190.1 | 1963.3 | **1.62x** |
| 12 | 4433.6 | 2822.7 | **1.57x** |
| 16 | 5689.0 | 3609.8 | **1.58x** |
| 20 | 6952.3 | 5150.5 | **1.35x** |
| 24 | 8217.3 | 7003.1 | **1.17x** |
| 32 | 10733.0 | 10840.4 | **0.99x** |

Crossover is between **2 and 4** tiles/core. Root scales linearly with payload (~315 ns per tile per
Tensix core: 985 → 1306 → 1921 → 3190 → 5689 → 10733); reduce-scatter scales much flatter up to 16
(1315 → 1394 → 1542 → 1963 → 3610), which is the parallelize-across-tile-indices effect earning its extra
handoff. Past 16 tiles/core reduce-scatter's time climbs faster than root's and its trial spread grows (std
2–4 % from 16 tiles, vs ≤ 0.7 % below), and by **32** tiles/core the advantage is gone (0.99x) — the pull form
on a line has nothing left to win.

## The split does not have to divide the group

`reduce_scatter_mcast` gives worker `i` the tile indices `i, i+W, i+2W, …` for `W` workers, so
whenever `num_tiles` is not a multiple of `W` some workers own one tile more than the rest. That
**ragged** case is the normal one — it is what an arbitrary `num_tiles` produces against a fixed
group — so the variant is built to take it rather than being restricted to even divisions.

Two properties carry it, and both are worth copying into any op that distributes a ragged split
over a CB:

- **The CB quantum is uniform, not per-worker.** The gather and partial CBs are sized at
  `max_assigned = ceil(num_tiles / W)`, and every worker pushes and pops that uniform amount with
  gather stride `contributor * max_assigned`, whatever its own share happens to be. A CB's capacity
  must be an exact multiple of its push/pop quantum, so a per-worker quantum would wrap at a
  different offset on every core and contributors would land on each other's slots. Holding the
  quantum uniform keeps each contributor's slot at a fixed address. The pad slots a short worker
  leaves are never read and never written back — they cost a little L1 and nothing else.
- **Every core is a worker, the root included.** `W = min(num_tiles, group_size)`: the root takes a
  share like everyone else and only then multicasts, writing its own partials to itself over NoC
  loopback so the sender's `wait_min` still counts one increment per worker per iteration.
  Reserving the root instead would idle `1/G` of the group through the whole gather/reduce phase,
  *and* leave `W` coprime with power-of-two tile counts — which is the more ragged split, not the
  less.

### Measured — ragged splits sit on the same curve as even ones

`1x8` × 8 groups, `kernel-iters=10`, this box. `W = 8`, so the split is ragged whenever
`num_tiles % 8 != 0`:

| tiles/core | split over the 8 workers | shape | median ns | std / median |
|---:|---|---|---:|---:|
| 8 | `1` each | even | 1963.3 | 0.7% |
| 12 | `2,2,2,2,1,1,1,1` | ragged | 2822.7 | 0.7% |
| 16 | `2` each | even | 3609.8 | 3.2% |
| 20 | `3,3,3,3,2,2,2,2` | ragged | 5150.5 | 3.9% |
| 24 | `3` each | even | 7003.1 | 2.5% |

The ragged points carry no measurable penalty: the straight line through the two *even* neighbours predicts
2786.6 ns at 12 tiles (measured 2822.7, +1.3 %) and 5306.5 ns at 20 tiles (measured 5150.5, −2.9 %). Both
deviations are inside the 2.5–3.9 % trial spread of those cells and of opposite sign — a ragged split does
not introduce a step in the curve.

Ragged group *widths* behave the same way. The boundary sweep (`report.md`) correctness-gates 16 tiles/core
over `1x11` (16 over 11 workers → `2,2,2,2,2,1,1,1,1,1,1`) and `10x1` (16 over 10), and the `--variant all`
sweep 6 tiles/core over `1x5` half rows (6 over 5 → `2,1,1,1,1`); `2x11` and `5x5` cap `W` at
`num_tiles = 16` and the split is even with the surplus cores idle. Every one passes.

## Reading

`reduce_scatter_mcast` is the only reducer that beats flat root on a 1-D group, and its **measured
winning region on this box is 4–24 tiles/core** — it loses below 4, where there are too few tiles to
spread, and by 32 the pull form converges with root. 8 tiles/core is where the pattern is fastest relative to
root (**1.62x**; 12–16 tiles 1.57–1.58x), and the tile count does not need to divide the group size to get
there. Past 24 tiles/core the **pull** form has nothing left to win on a line; the push form and 2-D groups
keep winning at large payloads (README, "Large payloads").
