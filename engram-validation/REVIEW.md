# Route Flash 4.1 Engram prefill requests directly on Blackhole Galaxy

[Code comparison](https://github.com/tenstorrent/tt-metal/compare/f38ddc38ddbd842c8bb085a542790089f48c2c5d...f39b2f705ce49c1e5ffd044545c0e43c55debf57) · [Measurements and reproduction](README.md)

## Motivation

The optional device path assigns every chip contiguous ranges from each layer table. The original implementation hashes the whole prompt on every chip to discover the rows in its ranges. The coordinator reconstructs row positions from incoming metadata before packing can begin.

## Change

Keep the model call and host default. For the supported 5,120-token Galaxy layout, hash the local 160 tokens and send grouped addresses to each owner. Owners preserve order, so the requester can record output locations before dispatch. Overlap reading with sending and start packing the first 96 tokens while the last 64 arrive. Distribute opposite-row ties and alternate vertical links to reduce contention. Right-size the staging allocation for small tables. Reject invalid spans before launch.

The optimized program uses 89 workers per chip. This leaves fewer unassigned workers than the original 66-worker program. It avoids the original pointer table and uses a two-wave inbox and additional completion counters. The largest possible peer group and empty lists are both valid.

## Review focus

1. Check that each slot intersects at most three consecutive owners and each owner intersects at most two adjacent slots per layer. These constraints make the request grouping unambiguous.
2. Check the ordering between data writes and completion signals. A peer with no rows must still signal both waves.
3. Check state rebinding on eager calls and address stability on trace replay. The public output storage is persistent. Consumers must finish reading before the next lookup.
4. Verify the surrounding model uses page-aligned starts and the intended downstream layout. The benchmark omits the decoder between layers 1 and 14.

## Integration and rollback

The prerequisite branch includes DJ’s device API and native build fixes. Reconcile those dependencies with the integration target before opening a PR. The branch preserves the host default and retains range lookup for other supported device geometries. Set ENGRAM_DEVICE=off for host lookup or revert the review diff to restore the original device schedule. Full serving latency, concurrent slot count, whole-model trace compatibility and hosted CI are outside these operator checks.
