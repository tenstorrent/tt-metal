# Task 1540 notes (dense ring SDPA: same Q tile rows on each of the 110 cores)

State 2026-12-08 about 17:05 EST, run 5833. No code changed. Head 1c36a9150127 (task 1510's commit).

## Numbers at Flash's 15 s first + last rung (113664)
- packed sequence 113366 tokens (only 298 pad tokens), 14208 rows a device = 444 tile rows, 14 heads a device,
  110 SDPA cores, 6216 tile rows, even share 56.5.
- Q 256 (8 tile rows): 56 chunks a head, 784 chunks, busiest core 8 chunks = 64 rows.
- Q 192 (6 tile rows, 1510's setting): 74 chunks a head, 1036 chunks, busiest core 10 chunks = 60 rows.
- Any one chunk size leaves 60 rows or more on the busiest core (checked Sq 4..64 tile rows).
- 10 s first + last rung (77824): 304 tile rows a device, 4256 rows, even share 38.7; Q 256 busiest core 40 rows.
  The whole idle share there is 3.3% of attention: under the 60 ms stop line by arithmetic.

## Why no small change gives 56/57 rows a core
- `Sq_chunk_t` is a compile-time argument of reader, compute (`compute_streaming.hpp`, 145 KB) and writer;
  one kernel triple runs on one core rectangle; all CBs sized by Sq.
- Exact 56/57 needs cores with 7 chunks of 8 rows (56) beside cores with 3 chunks of 19 rows (57).
  19-row chunks do not fit L1 at K 512; they need K about 160-192 and their own K/V chains.
- That is a second kernel triple in the program: per-group CBs, work plans, chains, a row offset argument at
  about 20 kernel sites, shifted all-gather kernel indices, both cache-hit patchers. Over 1000 lines by my count;
  the landing size check is 400 lines and the spec has no `why this size:` line.
- Variants that fit in less (8-row cores beside 9-row cores at K 512): about 26 ms a forward by model: under 60 ms.
- 1510 measured uniform Q 320 / K 384 (busiest 6 chunks x 10 rows) at 28.812 s a call, the same as Q 192
  (28.805-28.826 s): a smaller K chunk eats what fewer Q chunks save. So the gain of the 19-row group is uncertain.

## Factory map (file:line) for whoever builds the two-variant program
F = ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp
- core set F:1782; kernels F:3245 (reader), F:3337 (writer), F:3370 (compute); indices 0/1/2 fixed, all-gather from 3 (F:197-212)
- CB sizes F:1862-1874, allocations F:2574-2643; Q plan F:1350-1420; chains F:1009-1054 and kernels/dataflow/chain_link.hpp
- cache hit: F:4156-4193, F:691-980, F:3928-4053 (replans with one Sq); hash ring_joint_sdpa_device_operation.cpp:1301/1351
- chunk -> tile row sites: ring_joint_reader.cpp:1058-1135,1455; ring_joint_writer.cpp:450-463; compute_streaming.hpp:2306-2408,2716,2798

## Premise probe (config only, no kernel change)
A uniform Q 608 (19 tile rows) arm at a K chunk that fits L1 has 4 chunks on its busiest core; the 19-row group
of the two-variant program would have 3. So group B's time = 0.75 x that arm's attention time, and the 8-row
group = 7/8 of Q 256's. Projection: gain = T(Q192) - max(7/8 T(Q256), 3/4 T(Q608)).
With attention about 12.9 s a call at Q 192 (from 1501's idle profile and 1510's Q 256 -> Q 192 gain):
(a first line here said 32.8 s a call; it used 4.55 forwards a call in error. The lines that count are the
per-forward ones under 'Probe launched' below, written before any result.)

## Next step
See the end of this file (updated as the probe goes).

## Probe launched 2026-12-08 17:11 EST (lines written before any result was read)
- Chain: `ttp detach chain1540 ... bash tt-project/t1540/chain1540.sh` from run 5833; state in tt-project/t1540/chain1540.*;
  result file /home/smarton/fasth3/data/t1540/PROBE.txt (last line `CHAIN1540 DONE`).
- Arms: flashq608k192_15 and flashq608k160_15, one blx04 broker job each (600 s, preemptable), tree
  /home/smarton/fasth3/data/t1510/tree-59c3debd2a7d (1510's tree for its Q 320 / K 384 arm), plan = 1510's
  (1 warm clip seed 44, timed seeds 44, 42, 43; 6 forwards a call).
- Reference rows of 1510 on the same tree (seconds; call / first forward / later forwards each):
  Q 192: 28.826 / 4.447 / 4.358 (job 145); Q 256: 29.088 / 4.507 / 4.416 (job 142); Q 320 K 384: 28.812 / 4.441 / 4.373 (job 154).
- Projection for the two-variant program, per forward: attention = max(7/8 x (A + 0.058), 3/4 x (A + f608 - 4.358)),
  A = attention at Q 192, about 2.66 s a forward (2.4 to 3.0 from 1501's idle profile). Gain = A - that.
- PASS line (60 ms a forward): f608 (later forwards of the better Q 608 arm) at most 5.08 s: passes at every A in the range.
- MISS line: f608 5.28 s or more, or neither arm fits L1: misses at every A in the range.
- Between 5.08 and 5.28 s: open, reported as such.
- Either way this task lands nothing: the two-variant program is over the 400-line landing check and has no
  `why this size:` line in this spec. A pass goes on as a follow-up with that line; a miss closes the cut.

## Exact next step
Read /home/smarton/fasth3/data/t1540/PROBE.txt, set f608 against the lines above, write result.json (cells
kernel-split-15s, kernel-split-10s, landing; no_push), `ttp obligation progress o569`, `tp-commit --check`.

## State 2026-12-08 17:15 EST (run 5833 handed off waiting)
- First arm flashq608k192_15 is blx04 broker job 237 (submitted 17:11 EST); the second arm follows in the same chain.
- Wait probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5833/chain1540.rc`.
- On the wake also record `ttp progress report result --key probe-q608 "<rows>"` and `ttp obligation progress o569`,
  and at the final hand-off `ttp obligation receipt o569 "<evidence>"`.
