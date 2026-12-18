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

## 02:31 UTC

At c4d004799a the embedding check passed 1, 7, 31, 32, 33, 127 and 128
rows for every segment, all ranks and both eager and replay inputs. The
128-row trace took 111.544 µs. The job then stalled before the projection
check printed its first offset. The test previously uploaded a 9 MiB
prompt directly using from_torch. Switching to a separate host conversion
and to_device upload, plus instrumentation, resolved the stall. The
8dba8a036a head recheck gave 881.336, 879.150, 878.897 and 879.919 µs
at offsets 0, 17, 127 and 511. Maximum KL against FP32 was 0.0000103.
All logits matched corresponding decode logits bitwise. The metadata
version selected those same rows exactly on a single trace, including
valid count zero mapped to row zero. Elapsed agent time 0.24 h from the
start of endpoint and dense work, overlapping generator integration.

## 02:36 UTC

The dense prefill check at 315204842d passed all 20 cases. Each rank's
eager and replay values agreed. At 128 rows the four layers took 551.092,
553.356, 550.874 and 555.462 µs, median 552.224 µs. Minimum PCC across
the cases was 0.9999747 and maximum relative L2 was 0.003775.

Started decode endpoint sharding at 02:30 UTC, estimated 0.2 h plus 0.1 h
of verification. At 91b9472012, check_sharded matched the original
contiguous endpoints exactly and released 224 KiB of persistent L1 on
the leader. Sharded embedding writes to one core per row, and the head
reads from those same cores. The head scratch aliases projection storage.
Elapsed through verification 0.10 h, including queue time.

| Batch | Embedding µs | Head µs |
| ---: | ---: | ---: |
| 2 | 6.108 | 892.963 |
| 4 | 7.131 | 911.130 |
| 8 | 9.016 | 949.896 |
| 16 | 12.941 | 1100.475 |
