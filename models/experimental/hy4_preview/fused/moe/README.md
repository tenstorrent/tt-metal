# fused/moe: notes for the other pieces

`program.py`'s header describes the chip program; `audit.py` has the static checks (one producer and one consumer per
circular buffer, every compute kernel fed what it waits for) the mock tests run. This file holds what was measured
here and applies elsewhere. Logs are `/mnt/data/zni/hy4/logs/<name>.log`; one chip unless said, union of 48 + the
shared expert, traced.

## Several cores multicasting at once: a multicast takes 5 to 65 us instead of 0.6

**What was seen.** Six finisher cores each multicast a slot's activation tiles (1 KB, NOC1, the whole worker grid)
and then a counter (a multicast atomic increment) about eight times in 50 us. The chip's expert phase ended with the
LAST finisher: 88 us after the release on the median replay and up to 127, while every gate|up core was done at 61
and each finisher's own work (waiting for partial sums, compute) was done by then too. On 32 chips the slowest chip
of a pass was a different chip every time: 35 us over the median chip, 0.1 us of it placement (`mlpt_hist`).

**What it is, by elimination** (per-multicast wall-clock stamps on every finisher; `tests/test_router_time.py`):

| build | multicasts over 5 us in 24 replays | where the time is | log |
|---|---|---|---|
| counter = multicast atomic increment (as it was) | 68 (5 to 65 us), every replay has one | the wait for the ATOMIC command buffer at the next slot: the increment before has not left | `mlpt_rt_ev6` |
| counter = multicast write of 4 bytes | 55 (5 to 54 us) | the wait for the WRITE command buffer at the next slot: the 4-byte write has not left | `mlpt_rt_fcw` |
| the same, issued only after `writes_flushed()` of the tiles | 104 (5 to 63 us) | the wait for the acknowledgement of the TILES' multicast | `mlpt_rt_fcwf` |
| one finisher instead of six | 0 of 360 (longest 0.12 us) | - | `mlpt_rt_ev1` |
| six finishers, the hub alone multicasts (below) | 0 of 1176 (longest 0.9 us) | - | `mlpt_rt_relay` |

So it is not the atomic and not the second packet: a multicast leaves its core's command buffer at once but is slow
to reach all cores of its rectangle when other cores' multicasts over the same rectangle are in flight, and whatever
its core issues next waits behind it. From the third build's stamps, a tiles multicast's time from issue to
acknowledged against the number of other finishers' multicasts in flight when it was issued: none: median 0.63 us,
6 of 480 over 5 us; one: 17 of 256; two: 23 of 161 (90th percentile 10 us); three: 32 of 147 (13 us); four: 20 of 96.
The cores it stalls keep nothing back by themselves: the others pass 3 to 22 multicasts while one waits. What in the
NoC does this (path reservation of overlapping multicast trees is the guess) was not established, and unicast
traffic of 48 cores into the same column does not cause it (the lone finisher has it too and never waits).

**Where to look for it.** Any phase in which more than one core issues multicasts (writes or atomics, same or
different addresses) over overlapping rectangles within the same few microseconds. One core's own multicasts back
to back are fine (the hubs' x / meta page / release, the lone finisher's tiles + counter: 0.11 us a pair).
`noc_semaphore_inc_multicast` also appears in `ihc_site/kernels/ihc_site.cpp`, `projections/kernels/proj_dm.hpp`
and `sparse_mla/kernels/sm_mcast.cpp` (not examined here: whether several cores issue them at the same time there
is for their owners to check; the symptom is a core whose stamps show it waiting for a command buffer, or a stage
whose last core is late by tens of microseconds on a different core every run).

**The pattern that removed it here** (`fin_count="relay"`, `kernels/fin_relay.hpp`, `finish_writer.cpp`):
* The producers stop multicasting. Each sends its data to ONE core by a unicast write, into that core's copy of
  the destination buffer at the data's final address, then its running total by a second unicast write into that
  core's copy of its counter (same command buffer, same destination: the count lands after the data).
* That one core (here the hub, idle after its release) polls the totals and multicasts what is new from its own
  copy: the data, then the counter's VALUE by a plain 4-byte multicast write. The consumers are unchanged: they
  wait for `counter >= n` and read the data in their own L1.
* Conditions that make it correct:
  1. each counter has one writer per copy (the relay's copy: the producer; every other copy: the relay), and its
     value is a running total, so a consumer only ever compares `>=` and a repeated or late write changes nothing;
  2. a NoC write takes its data from the source at the destination's offset in the 16-byte word: the staging word
     of a counter write sits at the counter's address modulo 16;
  3. a staging word (and popped circular-buffer pages that a write still reads from) is rewritten only after the
     command buffer is free again, i.e. after the write before it has taken its data;
  4. a producer does not send from its own copy of the counter: the relay's multicast lands there too;
  5. the relay's loop is bounded (it ends when all expected tiles are forwarded or after a number of polls without
     progress, with a status code), and nothing it waits for is produced by a core that waits for it.
* Checked on the board, not argued: after each of 85 launches every core of the grid held the expected totals (a
  program of its own, `kernels/counter_dump.cpp`, reads them back); every consumer compared each value it read
  with the one before and the totals at its end (32 cores x 85 launches x 6 counters: none lower than before, none
  at another value); the relay's own byte counts per producer equal the expected tiles per launch and summed over
  the launches (every tile forwarded once).
* Result: last finisher 88 (median) / 117 (max) -> 66 / 68 us after the release; the chip program 170 -> 152 us
  traced.

What did NOT help, for the record: replacing the atomic by a write (same stalls, one command buffer over), waiting
for the tiles' acknowledgement before the counter (costs 0.57 us per slot and stalls as before), fewer finishers
(one finisher has no stalls but needs 97 us for the 98 units).

## The router: three things of about the same size

The router phase was 68 us on a chip (hub start to the release). Per-core stamps (`mlpt_rt_rbase`, `_noread`,
`_rpre*`, `_rall`): a router core has its score tile 18.5 us after x (bound by its stream of 394 KB: 21 GB/s for one
core with 8 cores reading), then spends 19 us in software on its BRISC (cutting its 32 experts to each row's 8 best:
256 candidates at about 60 ns each), then the hub merges 8 rows in 26 us. With the weights buffered before x the
tile comes at 13 us whatever the matmul (standard, hifi_mm with one or two accumulators, 8 or 48 K tiles a call).
The cores' RISCs are slow: count instructions, not operations, when software is on the critical path.
