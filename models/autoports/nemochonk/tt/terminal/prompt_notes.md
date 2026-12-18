# Prompt endpoints and dense FFN

Started 02:17 UTC on 2026-12-18. Estimated 0.5 agent hours for endpoints,
0.5 for dense and 0.5 on the queue. Use the same TP4 tables and projects
as decode. At 128 rows, embedding reads 192 KiB of weights and writes
2304 KiB of residuals on each chip, or 4.992 µs at 512 GB/s. Each sender
also injects 192 KiB into each direction of one ring. Each rank receives
576 KiB from the other ranks. One program binds 32 workers writing the
three replicated streams once all ranks have filled their slots. A
helper startup barrier precedes the global barrier because receivers
use per-program semaphore storage. The head reads only 18 KiB of residuals
for the selected row. The weight floor is still 786.432 µs.

## Dense panel bounds 02:23 UTC

The prefill FFN reuses the decode projections and clamps before rounding
the up projection to BF16. HiFi4 on 24 workers at 1.35 GHz costs at least
2 × 96² × 64 / (24 × 1350) = 36.41 µs per 32 prompt rows, or 145.64 µs
at 128 rows. Each 64-row panel streams the 36 MiB weights in full, so
two panels require at least 147.46 µs. This excludes wide updates, fabric
and activation traffic. Each of the 24 projection workers reads two
interleaved BF16 activation matrices per 128 rows, together adding 36 MiB
of DRAM reads across the workers. The output and intermediate writes add
1.5 MiB. Thirty-two tile tilization windows and 16-tile weight chunks
keep static CBs at 520 KiB per projection worker. Separate row helpers
perform both wide steps. Sync 0 connects entry to up, 1 connects up to
down and 2 signals the fabric senders. The two projections and both wide
steps run within one program.
