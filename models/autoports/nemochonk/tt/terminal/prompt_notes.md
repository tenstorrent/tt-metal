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
