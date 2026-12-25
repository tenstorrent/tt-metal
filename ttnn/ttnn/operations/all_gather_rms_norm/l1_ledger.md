# all_gather_rms_norm — L1 ledger

Perf case: x bf16 (2,048 B tiles), fp32 intermediates (4,096 B), gamma bf16, NORM_BLOCK = STATS_BLOCK = 4.

## Workers (every worker declares every CB, so cb_rinv has one address on all of them)

| CB | Pages × bytes | Bytes (perf case) | Shares with / why not |
|---|---|---|---|
| cb_in | 8 × x tile | 16,384 | not cb_xn: stats and normalize phases overlap on a core (normalize reads may start while another row's stats run on the same reader) — kept separate for single-producer clarity |
| cb_scaler | 1 × 2,048 | 2,048 | constant for the call |
| cb_eps | 1 × 2,048 | 2,048 | constant for the call |
| cb_xmm2 | 8 × 4,096 | 32,768 | stock's squared buffer; could fold into DEST but exactness copies stock |
| cb_accumulate | 1 × 4,096 | 4,096 | stock's fp32 accumulator (UnpackToDestFp32) |
| cb_ex2 | 2 × 4,096 | 8,192 | stock |
| cb_ex2pe | 8 × 4,096 | 32,768 | stock's 8 (unary_bcast in place, ReservePolicy::None packing) |
| cb_ex2pe_b | 2 × 4,096 | 8,192 | the broadcast 1/RMS tile for the writer (stock broadcasts in place; a separate CB keeps the writer off the column tile) |
| cb_rinv | R × 4,096, R = max rows per normalize range (2 here) | 8,192 | remote landing; lifetime = normalize phase |
| cb_xn | 8 × x tile | 16,384 | see cb_in |
| cb_gamma | 8 × gamma tile | 16,384 | streamed per block |
| cb_fusion | 8 × 4,096 | 32,768 | only with gamma |
| cb_out | 8 × out tile | 16,384 | writer drain |

Total ≈ 8·x + 2·2048 + 8·4096 (xmm2) + 4096 + 2·4096 + 8·4096 (ex2pe) + R·4096 + 8·x + 8·g + 8·4096 + 8·out
+ 2·4096 = 196,608 B on the perf case (fp32 input: ~238 KB). Far below the 1.46 MB budget; nothing resident grows with the shape
except R.

## Port cores

| CB | Bytes | Why |
|---|---|---|
| cb_chunks | 2 · group · run_pages · page ≤ 112 KiB | reader/sender batch double-buffer (fabric_all_gather best) |

## Persistent L1 scratch (not a CB)

One uint32 tensor sharded over the whole grid, 256 words per core, same address everywhere: landing counters
`counter[slot][q]` on stats cores. Global semaphores (2, on the grid): the hub's ready counters.

## Data-movement budget (per chip, perf case)

| Traffic | Bytes |
|---|---|
| fabric in (G-1 slices) | 5.41 MB, landing in output DRAM |
| port reads of own slice (once per direction × link share) | 2 × 1.80 MB (one read per direction) |
| stats reads (every gathered tile once) | 7.21 MB |
| normalize reads + writes | 7.21 + 7.21 MB |
| gamma reads | 1 tile per (worker, column) of its range: ≤ 0.25 MB |

Cheapest-traffic split considered: the stats core keeping its row resident and normalizing it alone would drop one
7.2 MB read but leave ~90 cores idle in the normalize; rejected for Phase 0 (lever R3). Combining partial sums across
cores/chips (less traffic) is forbidden by bit-exactness.
