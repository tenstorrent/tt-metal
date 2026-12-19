# DSA decode scan trials

2026-12-18 23:55 UTC. Estimate 0.23–0.38 agent-hours, plus 0.08 h on
device. The first implementation and CPU checks took 0.13 agent-hours
through 00:03 UTC. All switches default off. These timings come from the
instrumented fused layer, which includes the residual and TP exchange.

At 32768 historical tokens the L5 B1 VC11 control in 1797621848 took
124.47 µs. Median workers spent 40.94 µs before scoring, 27.14 on scores,
13.58 on selection and 16.66 on attention. The last raw W1 completion
was at 37.65 µs, with all three readers of bank 0 finishing last or near
last. The busiest bank reads nine 96-tile BF16 columns with a 27.65 µs
floor at 64 GB/s. Immediate index lookahead in 1797624953, early IQ
release in 1797602518 and tagged reads in 1797606674 all lost at 32K.

## Independent bits of `--scan-trial`

1. Share page tables. At 32768 the padded table prefix is 4160 bytes.
   B1 reads eight copies from DRAM instead of 64. This removes 232960
   bytes on bank 0, or 3.64 µs at peak. Seven peers pull each copy from
   its leader while W1 is still running. Aim for 4–8 µs including any
   reduction in queuing. At B16 each group uses three DRAM reads for
   its own user instead of 16. Keep worker zero independent as it can
   join the key norms. The other users' 64-byte page reads for cache
   updates are unchanged. Peak saving on each affected bank is about
   0.84 µs. All table readers use a single round. Only group worker
   zero receives projection release on semaphore 3, so the relay sends
   on 3 only to nonzero workers. No relay traffic for inactive rows.
2. Defer B1 W2 reads until index reads retire. The score scan needs
   8 MiB plus one key or 16.38 µs at 512 GB/s. The original W2 readers
   start after their per-bank W1 join, overlapping some of this scan.
   Instead, after the global W1 join each of 24 readers gets exactly one
   notification from a distinct scan worker. This follows the last read
   of that worker's stripe and precedes waiting for selected IDs. Dense
   and inactive cases send after projection release. The 6 MiB of W2
   weights have a 12.29 µs floor against about 30 µs of selection plus
   attention. Target 4–10 µs at 32K. Short contexts may expose W2.
3. Unpack projection stripes. Keep 32 contiguous K pairs per CB
   credit, HiFi4 math, independent FP32 accumulation per output column
   and the original pack order. The 128 W2 pairs per reader cost 4.70
   µs observed versus 1.52 µs at 16 cycles per 8-row matmul and 1350 MHz.
   Target 1–3 µs. W1 already overlaps weight reads.

These estimates can overlap. The bits have values 1, 2 and 4. Use B1
`all_digits`, BF16 KV, block 32, up to 131072 slots and projection 2.
Bits 1 and 4 apply to B16 `heads_bins`. The prefill path is unchanged.

2026-12-19 00:04 UTC. At B16 in 1797629462 the normalized W1 matmul
cost 20.62 µs and W2 cost 9.25 µs. Two eight-row groups per projection
worker have respective floors of 6.83 and 3.03 µs. Target 8–14 µs
combined with the same 32-pair unpack per group. The extension took
0.024 agent-hours against 0.04 h estimated, including host checks.

## Checks

CPU C++ mocks with address and undefined behavior sanitizers ran the
actual DSA reader over 1472 B1 and 5888 B16 worker cases, including
inactive users, shuffled page maps, the 2047/2048 transition, partial
pages, all four B16 owner ranks and position 131071. They checked table
bytes, cache slots, notification counts and ordering. Tests of the
weight reader and compute kernel checked 1212 packets, tags and CB slots
and compared the sequence of 9696 tile pairs and pack events to the
ordinary path. Host descriptor tests covered 120 valid and six rejected
configurations, peer mappings, flags and unchanged CB and semaphore
layouts. Extending B16 bit 4 added 24 valid configurations, 12 batch
projection descriptors and 19968 tile pairs. These mocks do not model
device timing or numerical results.

Use the ordinary device job wrapper with `tt.dsa.check_fused` and the
short goldens. Keep the leading controls and require exact cache, update
and residual comparisons before considering any change in defaults.

```text
--batch 1 --positions 2047 2048 4096 32768 --modes all_digits --profile --check-cache --dsa-projection 2 --probability 3 --weight-queues 6,4 --projection-vc 0 11 --scan-trial 0 1 2 3 4 5 7
--batch 16 --positions 32768 --modes heads_bins --schedules 2 --profile --check-cache --histogram 0 1 --batch-digits 0 1 --kv-pipeline 0 7 --prefetch-keys 0 8 --scan-trial 0 1 4 5
```
