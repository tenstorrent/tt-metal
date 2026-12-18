# Embedding and output projection

Work began 2026-12-18 01:31:45 UTC. Estimate 1.25 agent hours for the B1 paths and checks,
0.75 for batched, 0.5 for a sharded embedding option. Hardware tests go through the parent.

At the QB2 512 GB/s per-chip peak, a BF16 TP4 vocabulary shard of 65,536 × 3,072 weights
(384 MiB per chip) costs 786.432 µs per step. FP32 output adds 0.512 µs per user.
The FPU floor for 32 workers at 1.35 GHz and 8-row HiFi4 is
2,048 × 96 × 16 / (32 × 1,350) = 72.82 µs per 8-row block. Plan one program.
Start 4 readers per bank streaming triple-buffered columns as the flat core mixes and
RMS-normalizes all rows. Preserve FP32 accumulators and write all 262,144 logits per user
directly to the sampler's 4 KiB pages. Use two 8-row tiles for 16 users so each weight
is read once. The flat format of residuals is contiguous [batch,3,3072].

A replicated embedding is 1.5 GiB per chip. Its ideal DRAM cost is 0.012 µs per user,
negligible beside program launch, random-read latency and local copies.
Column splitting to 384 MiB per chip costs 0.003 µs per user at peak DRAM and requires
delivery of the remaining 4,608 bytes per user. Use the 1D ring, one 1,536-byte packet
in each direction per row, with the send and the reads in one program. Enforce
all-rank arrival before reusing receive slots in consecutive invocations.

## Related sampler check

Parent ran f71700b4f1 on all four ranks using synthetic logits. Greedy B1 and B16
measured 27.943 and 271.756 µs. Card sampling B1 and B16 measured 43.625 and
500.984 µs. Logit read floors are 0.512 and 8.192 µs. Results include token feedback
and position update. These are isolated program timings.

## Host checks 01:38 UTC

Initial code and host checks took 0.11 agent hours. Inverting all four real output
weight shards recovered the BF16 checkpoint bitwise. The readout and scatter address
maps recovered row indices at B1, B2, B4, B8 and B16. A host precision probe at
positions 0, 17, 235, 511 and 0..15 with BF16 boundary residual and BF16 post-norm
activation rounding had maximum KL 1.53e-5 and relative L2 0.0042, matching all top
tokens against saved FP32. This probe used FP32 arithmetic inside the norm and
projection. It isolates boundary rounding and does not measure TT arithmetic.
The standalone test also checks that replay and the first row across buckets are exact.

## Split uploads 01:41 UTC

The f97f64e97a stand-alone probe printed only "upload embedding" for over 120 s. It
had separate host conversion and device upload and a single 1.5 GiB allocation per rank.
The log did not distinguish a transfer stall from a first-op stall. Split the embedding
into 16 row ranges, each 96 MiB replicated or 24 MiB in the TP4 option. Lookup selects
a base address with the high four bits of the token. Added an explicit "embedding uploaded"
message, first and last token from every range, and --tp-embedding. The output weight
is also split by reader ordinal, with the default 4 readers requesting 96 MiB per transfer
per rank. CPU checks recovered every output weight and all 32 boundary IDs exactly.
Actual time 0.16 agent hours so far. The sharded option uses a pre-write arrival barrier,
one multicast in each direction per row into the first wide stream, and a completion
increment on each sender's last packet before duplication to the other two streams.
