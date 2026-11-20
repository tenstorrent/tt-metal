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

## The router phase: 67.5 -> 38.5 us on one chip, with the same scores bit for bit

Per-core stamps, one chip, union of 48 (`tests/test_router_time.py`; logs `mlpt_rt_rbase`, `_noread`, `_rplain`,
`_rpre*`, `_rsplit*`, `_rrows`, `_rall2`, `_rcut2`, `_rstream`, `mlpt_b2a`). The phase is hub start to the release.
| build | score tile after the core saw x | router core's end | hub: scores in / release | chip program, traced |
|---|---|---|---|---|
| as it was | 18.5 us | 37.8 | 41.6 / 67.5 | 170 to 173 us |
| router_mm="hifi4_plain" alone | 18.6 | 37.8 | 41.5 / 67.4 | 172 |
| + router_prefetch=144 | 13.0 to 14.7 | 32 to 34 | 36.5 / 62.3 | 167 to 170 |
| + router_rows | 14.2 | 36.6 | 40.9 / 46.7 | 152 |
| + router_cut2 | 14.5 | 28.7 | 32.9 / 38.7 | 144 |
| + fin_count="relay" (no mask) | | | 32.8 / 38.5 | 123.4 |
What each line says:
* The 37 us of "scores" were never one thing. A router core has its tile 18.5 us after x, bound by its stream of
  394 KB (21 GB/s for one core while 8 read); with no stream the standard matmul needs about 12 us; then the core's
  BRISC spends 19 us cutting its 32 experts to each row's 8 best (256 candidates at about 37 instructions, 2 ns
  each: the RISCs are slow, count instructions when software is on the critical path), and the hub 26 us merging.
* hifi_mm in place of the standard matmul changes nothing by itself (the stream bounds), and neither do split
  accumulators or 48 K tiles a call once the weights are buffered: with the reader's and the BRISC's stamps as the
  only clocks, the last weight block is taken 7.8 us after x and the tile is packed at 14.8 (the last block's
  matmul, the non-approximate sigmoid, the pack). "hifi4_plain" is kept because the prefetch needs it to matter
  and because its scores are BIT-equal to the standard matmul's.
* The prefetch (the reader starts with the kernel, not with x) takes the stream out: 5 us.
* The rows on the router cores (each core merges one row; hand-over by plain writes with a tag) take the hub from
  25.9 to 5.7 us; the cut stays, 19 us on one RISC.
* cut2 gives half of the cut to the core's NCRISC, idle after its stream: 19.0 -> 10.7 us.
Scores and picks, every option set against the program as it was, on the HF golden's 640 rows (layers 1 to 5,
checkpoint router weights; `tests/test_router_scores.py`, logs `mlpt_scores_*`, `mlpt_scores_cmp2`): scores bit-equal
on 640 of 640 rows, the same 8 experts in the same order and the same BF16 weights on 640, for hifi4_plain alone,
for the router set with and without cut2, in the launch-argument form with the mask, and with the relay and the
mask. (hifi4 with split accumulators: scores within 2.0e-6, the same picks and order on 640, one weight differs.)
All of them: 640 of 640 rows with a host router's 8 experts on the device's x.
Not done: the cut is still 10.7 us (the three compute RISCs of a router core are idle too; or the rows on idle expert
cores); the 14 us from x to the tile; none of it has run inside the layer program on the board (below).

## The configuration to use while the stall below is open

    RoutedExperts(..., row_mask=True, fin_count="relay", router_mm="hifi4_plain", router_prefetch=144, router_rows=True)

i.e. everything but cut2 (through fused/layer_mlp: the same as `moe_kwargs`, option set "all" of
layer_mlp/tests/test_mlp_time.py). One chip: 80 launches on the golden's 640 rows with scores, picks, order and
weights bit-equal to the program as it was (`mlpt_scores_all`); without the mask the same set is 131.2 us traced for
the chip program at a union of 48 (`mlpt_b2c`: release 46.7 us after the hub's start, last finisher 66 us after the
release) against 170 to 173 as it was. With cut2 instead of the mask: 123.4 us (`mlpt_b2a`).
NOT yet run in the layer program on the board, root alone or 32 chips, in either form: the first rung of the ladder
was the set WITH cut2 and stalled; nothing was run after it. A layout-dependent cause would not be excluded for this
set by its one-chip passes; treat its first run in the layer program as a first run (root alone, 120 s operation
timeout so that a bounded ending shows its status words, health pair after it).

## KNOWN STALL: row_mask together with router_cut2 (cause not found)

Every program built with both stalled at its first launch: a device timeout, nothing readable afterwards (the two
"physical cores" the message names, 15-3 and 15-2, are the dispatch cores in teardown: they say nothing).
| when (UTC, 2026-11-20) | program | options | log |
|---|---|---|---|
| 04:03 | layer program, root alone | mask + relay + plain + prefetch + rows + cut2, p02 | `mlpt_all_solo` |
| 04:16 | MoE chip program, one chip | the same + router stamps, p02 | `mlpt_x1_allopt_p02` |
| 04:19 | the same | the same, custom_mm | `mlpt_b1_allopt_custom` |
What passes on one chip, each as its own job: the same without the mask (`mlpt_b2a`); the same without cut2
(`mlpt_b2c` without the mask, `mlpt_scores_all` with it, 80 launches); cut2 without relay and mask (`mlpt_rt_rcut2`);
the mask alone, and with rows / prefetch in both argument forms. Not run: mask + cut2 without the relay (the run
that would say pair or triple was refused by the session's permission system after four timeouts of this piece).
What it is not: the expert fidelity (both stall; the two builds differ only in the two matmul kernels,
`tests/test_audit.py::test_fidelity_handover`); the root or a late x (it reproduces on one chip with x on time); a
deadlock of the router core's counters (a host model of reader, BRISC and compute with x at any time has none:
836 states); bounded waits adding up (the longest chain is about 4 s against a 15 s operation timeout).
What I could not find: any word, buffer, NoC or moment the two share. The mask is one word the hub reads after the
router cores are done and one 64-byte L1 tensor allocated last; cut2 is two sync words and the NCRISC of the router
cores before that.
Every board run of the new options, as a table (one chip = the MoE chip program alone; T = the timing words and
the finisher profile; S = the router cores' stamps; fid = the experts' matmul):
| log | where | mask | relay | plain | prefetch | rows | cut2 | T | S | form | fid | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlpt_mask_chip, _none | one chip | x | | | | | | | | both | custom | pass |
| mlpt_mask_solo, _first | root alone, 32 chips | x | | | | | | | | both | p02 | pass |
| mlpt_rt_relay, _relay_noev | one chip | | x | | | | | x | | sync | custom | pass (85 launches) |
| mlpt_rt_relay_given | one chip, given routing | | x | | | | | | | - | custom | pass |
| mlpt_rt_rplain, mlpt_scores_plain4 | one chip | | | x | | | | x / - | x / - | sync | custom | pass |
| mlpt_rt_rpre144, _rpre192b | one chip | | | x | x | | | x | x | sync | custom | pass |
| mlpt_rt_rall2 | one chip | | | x | x | x | | x | x | sync | custom | pass |
| mlpt_rt_rall_launch | one chip | x | | x | x | x | | x | x | launch | custom | pass |
| mlpt_scores_router, _router_launch | one chip | - / x | | x | x | x | | | | sync / launch | custom | pass (80 launches each) |
| mlpt_rt_rcut2, mlpt_scores_cut2 | one chip | | | x | x | x | x | x / - | x / - | sync | custom | pass |
| mlpt_rt_drain2 | one chip | | | x | x | x | | | | sync | custom | pass (the error path on purpose) |
| mlpt_scores_all | one chip | x | x | x | x | x | | | | sync | custom | pass (80 launches) |
| mlpt_b2c | one chip | | x | x | x | x | | x | | sync | custom | pass |
| mlpt_b2a | one chip | | x | x | x | x | x | x | | sync | custom | pass |
| mlpt_x1_allopt_p02 | one chip | x | x | x | x | x | x | x | x | sync | p02 | STALL |
| mlpt_b1_allopt_custom | one chip | x | x | x | x | x | x | x | x | sync | custom | STALL |
| mlpt_all_solo | layer program, root alone | x | x | x | x | x | x | | | sync | p02 | STALL |
Read from the table: the mask and cut2 are together in all three stalls and in no pass; the router stamps are in
two of the three stalls only, so they are not needed; relay is in all three stalls, and relay with cut2 passes
without the mask (mlpt_b2a), relay with the mask passes without cut2 (mlpt_scores_all). The smallest sets the table
allows are {mask, cut2} and {mask, relay, cut2}; the run that separates them has not been made.
Layout (mock, `tests/test_audit.py::test_layout`): the tensors of the three builds around the stall sit at the same
addresses; the mask is one more 64-byte tensor at the lowest address, 0x14b000, directly below the hub's `cand`
buffer (0x14b040; not written in the rows form) and 595 KB above the largest circular-buffer set (a router core's
647,552 B); the circular buffers of every core role are the same in the three builds. Every access of cut2 and of
the relay, checked against its buffer at byte level: the tile (256 words of a 1024 B page), the bias (128 B at
16..144 of the 1024 B control buffer), the send slots (8 x 112 B from 896; a list is 96 B and its tag 4), the
receive slots (8 x 112 B from 0), the staging of a row's result (32 B at 1792 of 1856), the hub's picks (8 x 32 B of
256), the relay's staging word (bytes 32..50 of the 64 B meta scratch), the relay's tiles (at most tile 132 of the
132-tile activation buffer): none leaves its buffer. I did not find the layout dependence the symptom suggests.
`RoutedExperts` refuses the combination (HY4_MOE_ALLOW_MASK_CUT2=1 lifts it for the run that looks for the cause).
Next steps when such a run is allowed: mask + router set without the relay; a hub that checks ids, weights and the
union count before the release and counts violations into a status word; the watcher on the failing build, whose
log gives every RISC's last waypoint.
(A third timeout of the day, 03:44, `mlpt_rt_rcs_plain`, was my own probe: compute threads reading the wall-clock
register and storing marks. Removed. No compute thread reads RISCV_DEBUG_REG_WALL_CLOCK_L in this tree.)

## Status words, and what a broken hand-over does to the chip and to the 32-chip program

The hub's status tensor (`read_output`, `MlpLayer.status()`): word 0 launches; 1 ST_GATE_UP, 2 ST_FINISH, 3 ST_DOWN,
4 ST_ROUTER as `noc x << 24 | noc y << 16 | code` of the last core of that role that reported; 5 ST_HUB.
| word | code | meaning |
|---|---|---|
| ST_GATE_UP, ST_FINISH, ST_DOWN | 1 | the core's wait for the hub's release ran out: it ended with an empty work list |
| | 2 | a wait for another core's hand-over ran out after the release |
| | 3 | a NoC send could not be issued or was not acknowledged in time |
| ST_ROUTER | 1 (written by the hub) | the hub's wait for the router cores' rows / scores ran out |
| | 5 | router_rows: a row's list could not be sent |
| | 6 | router_rows: another column's list did not arrive; the row was merged from what was there |
| | 7 | router_prefetch / router_rows: the core's start word never came |
| | 8 | router_cut2: the core's NCRISC did not answer; the BRISC cut the rows itself |
| ST_HUB | 1 to 4 | the hub could not send x / the meta page / the release / was not acknowledged |
| | 6 | fin_count="relay": not every finisher's total arrived (or a forward could not be issued) |

**Every bound of the piece is the same number of polls (HY4_SPIN_LIMIT) and most of them start at launch.** So one
missing hand-over early in the chain ends the whole chip's program with a status on every later stage, at about the
same moment: run on purpose on one chip (`tests/test_router_time.py::test_router_drain`, a hub that does not send
the router cores' start word; log `mlpt_rt_drain`): ST_ROUTER code 7, and ST_GATE_UP / ST_FINISH / ST_DOWN code 1,
because the expert cores' wait for the release ran out while the hub was still waiting for the router cores. Every
core ended; the router cores' readers had streamed every block and their compute kernels had taken every block
without a matmul (end marks on all eight); nothing was left waiting on a circular buffer. After such a launch the
host clears the hand-over words (`reset_sync` / `MlpLayer.reset`): late counts may have been left in them.

**What the 32-chip MLP program does when ONE chip's router fails (read from the source, not provoked):**
1. that chip's expert cores report code 1 and end; its down cores, released or not, write their output tiles (zeros
   for an empty union, `down_writer.cpp`) and count themselves in SEM_OUT;
2. its hub returns from the MoE part by its own bounds (with the relay: ST_HUB 6 after the relay loop's bound),
   finds SEM_OUT complete and hands the chip's partial, which is ZERO, to the transport as usual
   (`layer_mlp/kernels/mlp_hub.cpp`);
3. so the root's reduce sees a partial from every chip and no wait of the transport runs out: F is the sum of the
   other 31 shares, about 3 % short, and NOTHING on the root says so. The only record is that chip's MoE status
   words, which `MlpLayer.status()` reads;
4. and the hub clears its status words at the start of every launch. In a traced step of many layers the next MLP
   program therefore erases them: after the step the host cannot tell that a layer ran with a chip missing.
What would close 3 and 4 (not built, the default path of the hubs would change): a word the hub does NOT clear,
counting the launches that ended with any of words 1 to 5 set (folded in before the words are zeroed at the next
launch), read by the host once per step; and, if a wrong F must never travel, the hub handing its status to the
transport with the partial so that the root's reduce can mark F.
