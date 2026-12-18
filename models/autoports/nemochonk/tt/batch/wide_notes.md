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
or 393,216 bytes per rank. Each direction injects one copy. At two links
and a nominal 25 GB/s per link per direction the injection floors are
1.966 and 2.621 µs. The busiest direction also forwards the opposite rank's
traffic, so these bounds alone omit forwarding and synchronization costs.
Use a measured synthetic projection to isolate the whole boundary and test
any overlap improvements. Per-core persistent storage is 146 KiB across
three residuals, two receive slots and the row-local workspaces. One optional
leader edge buffer costs 288 KiB for 16 rows and can be reused for both ends.
