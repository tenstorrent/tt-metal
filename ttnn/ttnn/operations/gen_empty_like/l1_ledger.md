# L1 ledger: gen_empty_like

The op launches no device program, so it allocates no circular buffer.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| (none) | 0 | 0 | {d0: n/a, d1: n/a, d2: n/a, d3: n/a} — no block is formed | — | — | — | — | No CB exists, so there is nothing to share: no kernel runs (op_design.md, Regimes: R-alloc) |

## Symbol table

| Symbol | Bound | Predicate |
|--------|-------|-----------|
| `shard_bytes(x)` | ≤ 1347776 B per core (BB-05); c4: 1310720 B total over x's shard cores | x's shard spec, copied to y; y's shard per core = x's |

## Footprint

Per-core L1 footprint of the op = `0` (CBs) + `shard_bytes(y)` on y's shard cores in the L1
width-sharded case (y is the result itself; c4: 1310720 B total over its shard cores), `0`
for the DRAM interleaved cases. No term scales with any knob (there is none).

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input_tensor (x) | 0 | values never read (metadata from its spec on the host) | 0 |
| output (y) | 0 | values unspecified, never written | 0 |

Total bytes per tier: DRAM 0, NoC 0, L1 0 (reads/writes); device programs 0.

> Cheapest-traffic split considered: none (host allocation only) — 0 bytes on every tier.
> Implemented: the same. The implemented scheme is the cheapest; nothing is deferred.
