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

## Stream both prompt projections, 06:29 UTC

Estimate 0.45 agent hours plus board queue. At 2,048 rows, 64 × 96² tile
products per projection at HiFi4 on 32 workers and a 1.35 GHz clock
cost at least 874 µs. Separate groups let up and down run concurrently.
Across four layers and sixteen 2,048-token chunks that is 55.9 ms of
compute, before startup, fabric and activation overhead. A theoretical
108-core shared schedule would cost 33.1 ms. The ordered baseline
1797565786 took 7,742.666 µs/layer. The 3,986.165 µs blocked trial in
1797569351 split the K sum, while the ordered resident trial 1797571232
ran 48 workers sequentially in 4,492.460 µs. Aim for 2,650 µs or better
while matching the original input, update and residual bitwise.

A fused program starts both weight reads at entry. Each core owns three
columns, 576 KiB, in decode order. The 36 MiB total costs at least
73.728 µs at 512 GB/s. A stream of 64-row panels links 32 normalization
helpers, 32 up cores, 32 down cores, two senders and the same 32 helpers
for TP4 sum and residual update. Each projection core reads 12 MiB from
peers per 2,048 rows, at least 291 µs at 32 B/cycle on one NoC. The
two TP routes send 12 MiB per direction from each rank. The helper
credits guard reuse of eight panels of normalized and hidden tiles.
At depth 16 CB52 uses 96 KiB, activation double buffering 48 KiB and
output packing 12 KiB. Peak static usage is 732 KiB (749,568 bytes)
under the 751,488 byte allowance. The two schedules keep either three
or six FP32 destinations live over all 96 K tiles. Both preserve the
clamp before rounding the intermediate to BF16.

In 1797576147 at 8e7b63de6e, layer 1 with four decode readers matched
the existing ordered path on the normalized input, update and residual
in all six cases. Every rank agreed and trace replay was identical.
At T2048, the faster pipeline projects to 135.47 ms across four layers
and sixteen launches, or 41.3% of the two groups' concurrent FPU floor
as a share of total execution time. Elapsed 0.23 h including queue.

| Tile rows per iteration | T128 µs | T512 µs | T2048 µs |
| ---: | ---: | ---: | ---: |
| 1 | 374.252 | 708.235 | 2116.670 |
| 2 | 380.837 | 701.827 | 2128.411 |

## Alternate NoC placement, 06:37 UTC

Estimate 0.1 agent h plus validation. Even with four simultaneous
requests staggered by worker, a synchronized wave of 32 consumers
can target one 6 KiB page on each of four workers. That costs the
source 196,608 B on one NoC, or 4.55 µs at 32 B/cycle. Math for the
same slice costs 1.71 µs. A second NoC halves the burst load at the
same compute and L1 budgets. Modes 3 and 4 split the four projection
workers per bank equally over both NoCs in the same two schedules.
The synthetic CPU layout check covered two reader layouts and six
panel sizes, including the 512-to-1024 switch in synchronization.

In 1797577000 at ecc1925d15, layers 1, 3, 69 and 71 with three
decode readers matched the ordered control in all 36 configurations.
All 108 comparisons of normalized inputs, updates and residual outputs
had zero differences and all 36 traces replayed identically. Means
over the four layers are below. The projection uses the sum over
the four measured layers for T2048 multiplied by sixteen chunks.

| Pipeline | T128 µs | T512 µs | T2048 µs | Dense time for 32K, ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 373.348 | 718.087 | 2109.234 | 134.991 |
| 3 | 343.137 | 706.989 | 2719.020 | 174.017 |
| 4 | 354.888 | 730.954 | 2870.298 | 183.699 |

Keep pipeline 1. The extra NoC cuts the T128 total by 121 µs across
all four layers, but increases T2048 time in every layer. Streaming
from T1024 adds concurrent forwarding and helper reads to the same
interconnect. The burst model above excludes those transfers. The
T2048 pipeline 1 times span 2086–2136 µs, or 41.4% utilization at
the mean. Implementation and analysis took about 0.09 agent h. The
second validation finished at 06:57 UTC, 0.34 h elapsed from design.

## 11:03 UTC

Allow a 4096-row physical trace as an opt-in. Estimate 0.10 active
agent h to validate endpoint sizes and prepare a full-length dense
test. At 4096, the original 32 writers need 768 KiB in CB4 plus 16 KiB
of token IDs and 32 KiB of prefetched BF16 embedding stripes at the
lookup worker. For rows above 2048, choose 48 writers. CB4 then
takes at most 86 rows x 6 KiB, for 564 KiB total. Fabric payload per
rank stays 6 MiB per direction and local DRAM writes are 72 MiB.
The dense pipeline holds the same eight 64-row streaming panels.
Its 4096-row HiFi4 floor doubles from 2048 with no extra weight
load. Production ordering, token striping, ragged tail handling,
trace sizes and helper count below 2049 rows remain unchanged.

11:10 UTC. Endpoint preparation used 0.04 active agent h. The three CPU suites on dispatch and sweep passed 18 tests, including independent activation of the 4096 physical trace and scheduler chunk. The existing check_prompt_dense uses wraparound FP32 fixtures phased by 17 positions on each repeat, an ordered 512-row control, exact normalized inputs, updates and residuals on all ranks and exact replay.

## Two-link embedding at 13:20 UTC

Estimate 0.12 agent h. The single connection pair costs 30.9 ms
across 32K rows in 1797598608. Eight launches process 4096 rows
each. Each rank sends 6 MiB of payload each direction and writes
72 MiB of DRAM per launch. The DRAM floor for the writes is
147.456 µs at 512 GB/s. Two lookup cores using independent links
and symmetric half-row ranges have a projected transfer time of
1.93 ms per launch if fully parallel. The target saving is 13–15 ms
over 32K. Reuse the same global semaphore address on two distinct
cores, the existing 48 writers and the existing embedding weights.
No persistent or DRAM allocation changes. Peak static CB per core
drops from 564 to 556 KiB at T4096.

At 13:22 UTC implementation used 0.04 agent h. A CPU descriptor mock
checked one and two senders on every rank for 18 sizes from 1 through
4096 including ragged and aligned tails. All 144 cases covered each
physical output row exactly once, with the expected token-page origin
and sender, no shared worker and at most 564 KiB per core. The second
connection remains opt-in through `tt.terminal.check_prompt --part
embedding --links 2 --rows 128 512 1024 2048 4096`. This compares
against the single connection using identical timed token IDs and
checks all output elements and padding for both executions.

## Alternating activation prefetch at 13:24 UTC

Estimate 0.14 agent h. At 4096 rows, recent 32K runs measured
128.5 ms over four layers and eight launches each. With 32 up workers
and 32 down workers active concurrently the HiFi4 floor is 55.9 ms.
A synchronized burst to one tile group requests 196,608 bytes from a
single helper. At 32 bytes per cycle and 1.35 GHz this costs 4.55 µs
compared with 1.71 µs for 12 K tiles x 3 output columns. A worker
resumes its second data-movement processor after the single weight
load to read alternating K groups through the second NoC. Split the
existing 24 tile activation CB into two 12 tile CBs. No change to
weight format, tile accumulation order, destinations or persistent
storage. Estimate a 16–28 ms saving if the bursts really are limiting
throughput and the warmup and tail costs stay small.

At 13:26 UTC the prototype took 0.05 agent h. Modes 1–4 retain a
single activation reader. Modes 5 and 6 split alternating 12-tile
activation groups across the data-movement processors for M1 and M2.
Modes 7 and 8 use 6-tile groups and double-buffer both streams.
The C++ CPU mock of the fetch helper verified exact page and K order
at all 32 worker indices, both projections, every physical panel
through 4096 rows, all four M/K settings and both stream counts.
The device check compares normalized inputs, updates and residuals
on all ranks against the ordered control before timing replay.

## Prompt embedding default at 14:03 UTC

1797602501 passed the layout, padding and replay checks at every size.
Use two links by default for physical rows divisible by 64 at T512
and above, both in the model and standalone comparison. Supply
`--links 1` for the one-link control. At T128 both runs use a single
link. The difference there is repeat noise. At T4096, 569344 bytes
was the largest static CB high-water mark in the two-link program.
The T4096 difference projects to 14.38 ms saved across eight launches
at 32K. No additional persistent or DRAM storage is needed.

| Rows | One link µs | Default µs |
|---:|---:|---:|
| 128 | 110.512 | 113.209 |
| 512 | 441.383 | 240.996 |
| 1024 | 908.905 | 481.284 |
| 2048 | 1844.949 | 953.851 |
| 4096 | 3724.963 | 1927.492 |

## Dense prefetch result at 14:04 UTC

1797602587 checked layer 1, T4096. All alternatives matched the
ordered control exactly at normalized input, update and residual on
four ranks. Replay matched eager. The second activation reader did
not pay for itself. Keep pipeline 1 as the default. Projecting 32
similar layer calls gives 127.48 ms at 32K versus the 55.9 ms FPU
floor, excluding other model operations.

| Pipeline | µs |
|---:|---:|
| 1 | 3983.740 |
| 5 | 4326.173 |
| 6 | 5159.208 |
| 7 | 4244.582 |
| 8 | 4543.240 |

## Dense output overlap at 17:44 UTC

Estimate 0.11 agent h, actual 0.06 for the prototype and CPU checks.
Mode 1 took 3983.74 µs per T4096 call in 1797602587 versus 1747.6 µs
of HiFi4 work on each set of 32 workers. The last K block before
each output accounts for 36 tiles at 64 cycles or 1.71 µs. Across 128
outputs this exposes about 219 µs plus activation, packing and scatter
waits if all input prefetching stops until publication. A 250–690 µs
improvement over 32 calls would save 8–22 ms on T32768.

Mode 9 requests both halves before draining a whole 64-row panel at
once. CB16 holds six tiles and begins each panel at slot zero. Modes
10 and 11 load weights once and then use one processor per direction.
In 10 the weight reader takes over activation reads. In 11 it handles
output and publication. Only the fetch side waits on input panels.
The opposite side waits on compute results before signaling the next
stage. All 32 workers must publish before a panel can be consumed and
the connection keeps at most eight unretired panels in the ring.
No change to allocation, arithmetic, accumulation order or defaults.

A CPU mock compared 154 descriptors across both decode layouts, seven
row counts and all modes. The original eight mode descriptors matched,
and 9–11 kept the same buffers, addresses and arithmetic. Twelve C++
mock builds verified the T4096 order of reads, output offsets including
ring wraps, and synchronization calls across 32 workers. Check the
actual NoC scheduling with `tt.terminal.check_prompt_dense` on the
short reference and `--rows 128 256 512 4096 --layers 1 --pipeline
1 9 10 11`. The checker compares all three tensors with the ordered
control, verifies all ranks match and checks trace replay against eager.

## T8192 embedding, 21:39 UTC

The optional 8192-row binding uses 96 helpers. Each sender serves a
contiguous span of 4096 rows with 48 dedicated helpers on two links.
One link uses the full set of helpers. Each helper collects at most
86 rows of four 1536-byte stripes. CB4 takes 528384 bytes, the same
as at T4096. Including CB0 and CB15, each sender needs 577536 bytes on
two links or 593920 on one. At 512 GB/s the 12 MiB embedding read and
144 MiB residual write cost at least 319.488 µs per chip. Job 1797602501
took 1927.492 µs at T4096 on two links, suggesting about 3.85 ms for
twice as many rows. This change leaves all default prompt sizes intact.

The CPU mock compared the binding against the earlier one at every
length from 1 through 4096 on both link counts. All 8192 descriptors
matched. At T8192 each version placed 32768 rank stripes into distinct
slots and wrote every one of the 24576 output pages exactly once.
Twelve invalid inputs were rejected. The device check is
`tt.terminal.check_prompt reference/_local/short --part embedding --links 2 --rows 4096 8192`.
It tests lookup boundaries, exact eager and replay outputs, unchanged
guard rows and the single-link control.
