# L1 Ledger: gen_empty

gen_empty launches no device program, so it has **no circular buffers** and uses no L1 scratch on
any core.

| CB | Capacity (pages × page size) | Live set | Block axes spanned / streamed | Shares with / why not |
|----|------------------------------|----------|-------------------------------|-----------------------|
| (none) | 0 | 0 | none: no kernel exists | n/a: there is no buffer to share. Any CB would need a kernel, and spec rules 1 and 6 forbid a program. |

**Total per-core op footprint (scratch):** `0` bytes, independent of every shape term.

**Output tensor (the model's own tensor, not op scratch):**

| out_scheme | Where | Per-core bytes | Bound (BB-05: 1347776 B) |
|------------|-------|----------------|--------------------------|
| interleaved | DRAM | 0 B L1 | holds |
| width_sharded (c3) | L1, 40 cores | `shard_h * shard_w * 2` = 32 × 512 × 2 = 32768 B | holds |

### Symbol table

| Symbol | Bound | Predicate that bounds it |
|--------|-------|--------------------------|
| `d_0..d_3` | ≥ 1 | host validation (shape is 4 positive ints) |
| `shard_h` | `= d_0*d_1*ceil(d_2/32)*32` | host validation (width-sharded coverage) |
| `shard_w` | `= d_3 / num_cores(grid)` | host validation (width-sharded coverage) |

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| output | 0 | The content is unspecified, so no byte is written or read. Allocation is allocator bookkeeping on the host. | 0 |

Total bytes per tier: DRAM 0, NoC 0, L1 0, PCIe 0. Programs: 0.

> Cheapest-traffic split considered: none needed. Allocation only moves 0 B on every tier.
> Implemented: allocation only (the cheapest possible). Nothing is deferred on traffic grounds.
> `width_sharded` was added to SUPPORTED at verification (same zero-byte allocation, the caller's
> shard spec passed through); both regimes are built.
