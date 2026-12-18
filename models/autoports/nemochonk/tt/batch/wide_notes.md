# Multirow wide residual boundary

Started 2026-12-18 02:01 UTC. Estimate 0.75 agent hours implementation, 0.5
for device checks and iteration. Use 16 row cores across all batch buckets,
with a single row-local BF16 mix, RMS normalization, TP reduction and residual
write per participating core. Preserve B1 compute order. Projection and mixer
work overlaps the fabric connection setup. Two BRISCs take alternate rows
as soon as the projection producers have completed their writes.

One chip reads 6,144 bytes of shared normalization weights per active row.
At peak 512 GB/s the B16 DRAM floor is 0.192 µs. Each rank contributes 98,304
bytes at B16, or 131,072 bytes with MoE. A four-rank gather delivers 294,912
or 393,216 bytes per rank. Each direction injects one copy. For a two-link
rate R in decimal GB/s per link per direction, the per-direction injection
floors in µs are 49.152/R and 65.536/R. At R=25 these are 1.966 and 2.621 µs.
This is a sensitivity example. The test did not measure QB2 Ethernet bandwidth.
Alternate row pairs balance the forwarded traffic for B4 and larger. Including
forwarding, each direction carries 1.5 times the injected volume on average.
Use a measured synthetic projection to isolate the whole boundary and test
any overlap improvements. Per-core persistent storage is 146 KiB across
three residuals, two receive slots and the row-local workspaces. One optional
leader edge buffer costs 288 KiB for 16 rows and can be reused for both ends.

## Validation

CPU checks split the target over four ranks in interleaved 32-channel
stripes, verified exact reconstruction and checked every link/row route
for one and two links. BF16 input rounding alone gave update relative L2
of 0.001687 on layer 0 and 0.001598 on layer 5.

The parent-run test on 76460131a3 (.work/1797559786-76460131a3/output.log)
passed the 12 combinations of three variants and four batch sizes on QB2.
All 64 comparisons were equal across ranks. Against FP32 at 0, 17, 235,
511, then 1 through 12, minimum PCC was 0.9999956, maximum relative L2
was 0.002942 and maximum gain deviation was 0.001199. The final residual
was within 0.002381 relative L2 for all 12 cases, both eager and replay.
Elapsed time through device check was 0.15 agent h including queue waits
and the concurrent server investigation.

| Batch | Dense µs | Mixer µs | MoE µs |
|---:|---:|---:|---:|
| 2 | 17.972 | 19.897 | 22.930 |
| 4 | 19.751 | 20.527 | 24.634 |
| 8 | 21.598 | 22.846 | 28.012 |
| 16 | 25.698 | 28.128 | 34.824 |

These are synthetic peers with real wide compute, both fabric links and
rank-partitioned partials preloaded before timing. Twenty-four projection
peers read and copy their input stripes over NoC. The mixer case reads
a single-core input, then exercises the extra projection handshake. The
MoE case reduces a synthetic latent vector, normalizes with the checkpoint
gamma and combines the FP32 trajectory's rounded routed contribution
after the MoE handshake. It writes the result back to the leader.
The cost of real projection, attention and routing is excluded.
Multiplying by 40 mixer, 28 MoE and 4 dense boundaries gives 2.203 ms
at B16 in isolation. Dispatch and fabric setup overlap real projections
inside each fused program, so measure the integrated result independently.

## Integration

Build one Boundary per mesh and reuse it across sequential decode buckets.
Reserve all 16 workers in b.exclude, even for smaller buckets. The leader
is (0,1), then (9,1)..(9,6) and (10,1)..(10,9) in row-major shard order.
Stream placement succeeded at both 3 and 4 readers per bank. Addresses
in b.rows are packed physical coordinates in row order. The leader sends
sem 1 to all peers after the last row has produced x. Projection peers
write partials to each row and signal sem 0 to the leader. Register sem
1 and 2 over peers and b.cores. For MoE, register sem 1 to 7, supply
the single-core latent gamma and store 768 latent values at byte offset
6144 in b.partial. Its final 512 bytes per row must remain zero.
Alternate sites across every consecutive boundary including MoE. A
completed intervening four-way gather protects the earlier receive
buffers from immediate reuse.
