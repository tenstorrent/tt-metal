# Task 1540 notes (dense ring SDPA: same Q tile rows on each of the 110 cores)

## State 2026-12-08 20:40 EST, run 5910, later part (read this first, then the 20:25 section)

- **blx04 device hold** (spec update 20:16 EST): no blx04 device job is submitted until the coordinator lifts it
  (`fasth3-blx04-users-first` exits 0 again; device-lint exits 75 meanwhile). Task 1540 has no queued or running
  broker job. `chain1540h` is written and linted but NOT launched.
- **Land head**: worktree `tt-project/worktrees/t1540-land`, branch `ttp/t1540-dense-ring-sdpa-kernels-the-same-number--land`,
  head `141f1387e2f1a666cd59932d8fdf639395446223` = origin/ltx-rt `891bd27dc747` + the extra-cores commit
  (cherry-pick of 16490d010193; the test was rewritten in the tip's `_one_block_transformer` style). 4 files, 139 added
  lines. 17 SDPA/floor-rung tests passed on it (against build 16490d010193's libraries).
- **Its build**: key `141f1387e2f1` (the tip brought 43 C++ lines in 6 tt_metal/ttnn files, so build 16490d010193
  cannot stand for the exact head). Detached as `build1540l` from run 5910:
  rc `tt-project/state/runs/5910/build1540l.rc`, target `/home/smarton/fasth3/data/builds/141f1387e2f1`
  (done when `.fh-build-ok` is there; lock `/home/smarton/fasth3/data/builds/141f1387e2f1.lock`).
- **Tree copy for the device job**: `/home/smarton/fasth3/data/t1540/tree-141f1387e2f1` (`COMMIT`, `BUILD` files set).
- **Head check chain** `tt-project/t1540/chain1540h.sh` (arms `head10` then `flashonhead_15`, 10 s cell first per the
  19:15 EST update): writes `/home/smarton/fasth3/data/t1540/HEAD141.txt`, last lines `HEADCHECK PASS|FAIL` and
  `CHAIN1540H DONE`. Wanted frame hashes: Flash 10 s first + last s44 `0b9816e082610250` and HyperFlow 8-step
  `hmos-n124-f8-t-s44` `e3cfdbb1a5528bec` (task 1510's head10l and servedbase rows, the base's bytes), Flash 15 s
  first + last s44 `8adfa694a6742f08` (arm flashon112_15). Launch after the lift, from this worktree:
  `ttp detach chain1540h --idle-ok "waits on the tree build, then the blx04 broker" -- bash tt-project/t1540/chain1540h.sh`
  The first job on the new build pays the cold kernel compile (about 300 s at 15 s), so head10 may take 2 jobs.
  If ltx-rt moved again with build inputs, rebase the land branch, rebuild, and change SHA and the tree copy first.
- **Picture rows**: `qual1540` (rc `tt-project/state/runs/5910/qual1540.rc`) writes
  `/home/smarton/fasth3/private/flash/timings/QUAL-flashon112_15-vs-flashx0_15-n362.txt` and
  `/home/smarton/fasth3/data/t1540/AUDIO-1540.txt`. VBench (`vb1540`) ended rc 75, route none: yyz2-c31u02 has a
  serving worker, yyz2-d30u08 has no parity clip, no exabox node listed. Rerun
  `fasth3-score --list /home/smarton/fasth3/data/t1540/vb/list.txt` once `tt-project/harness/bin/fasth3-score-bean up` passes.
- Order after the lift and a PASS of the written lines: head chain -> `HEADCHECK PASS` -> whole test file by exact id on
  the land head with its own build -> ponytail review lane on the exact head -> `ttp slop --diff` -> `ttp checks` ->
  `ttp push --detach` from the land worktree -> landed notes (ttp note, note to sulphur, fasth3-gap-row, obligation receipt).

## State 2026-12-08 20:25 EST, run 5910 (read this first)

### Stop check (spec step 2): PASS
/home/smarton/fasth3/data/t1540/AB112.txt, same build 16490d010193, blx04 jobs 277 (off) and 283 (on), seeds 44/42/43:
later forwards 4.216 s (on, 112 cores at Q 256) against 4.355 s (off, Q 192 on 110 cores) = 139 ms a forward gained
(line: 60 ms). Calls: on 28.627, 27.813, 27.697 s (mean 28.046); off 30.424, 28.537, 28.570 s (mean 29.177; its first
timed clip is 1.9 s over the other two, so the steady pair is 27.76 s against 28.55 s, about 0.8 s a call = 6 x 139 ms).
Author's table 27.77 s. Decode differs between the jobs (2.053 against 2.428 s) and is not this change.
Switch off is byte-equal to task 1510's tested head: flashx0_15 frames_sha256 76a6c9fdf316e21f (s44),
9d13beba5a0b32c6 (s42), f2454415371f6f58 (s43) = the hashes in t1510's verdict1510e.py. Start noise equal per seed.
10 s first + last cell: no job. Its whole idle time is 45.5 ms a forward (task 1501), under the 60 ms line, and no
core count up to 112 deals its chunks evenly (Q 256: 532 chunks = 4 x 133 cores; Q 192: 714 = 6 x 119 or 7 x 102).

### Picture lines for the 15 s first + last cell (written 20:25 EST, before any clip, crop, table or picture row of
### the two arms was opened; only step times and frames_sha256 were read; not to be rewritten)
Rule: /home/smarton/fasth3/private/flash/RULE-add-1510.txt as written, with OFF = flashx0_15 (job 277) and
ON = flashon112_15 (job 283). Order of reading (task 1511's lesson): flicker rows and pulse first, then the rest.
- PASS (the cell goes on by default and lands): gain line holds (ON mean call 0.1 s or more under OFF: 28.046 against
  29.177, read above); picture lines 1-7 each hold as written or miss by no more than the rule's tolerated miss
  (task 1488's dense arm-to-arm spread for that measure); background row holds (bgkept ON at most 0.01 under OFF,
  three-seed mean); the 2x fur crops at frames 8/24/120 and the ON-minus-OFF difference video show the same scene and
  motion, no new artifact, no tile seam; VBench (fasth3-score) not worse than OFF beyond the same spread, or said
  where its rows are not in; audio own-quality rows of ON no worse than OFF's.
- MISS: a flicker, pulse, held-frames or fur line beyond the tolerated miss, a background row more than 0.01 under,
  or a visible new artifact or seam: the cell stays off, nothing lands, the rows and the playable pair are reported.
- Tools: tt-project/t1540/qual1540.sh (copy of t1510's qual1510.sh, paths changed) -> table
  /home/smarton/fasth3/private/flash/timings/QUAL-flashon112_15-vs-flashx0_15-n362.txt, outputs
  /home/smarton/fasth3/data/t1540/post/flashon112_15-vs-flashx0_15/; audio1540.sh -> AUDIO-1540.txt; VBench list
  /home/smarton/fasth3/data/t1540/vb/list.txt.

## State 2026-12-08 18:40 EST, run 5854 (read this first; the sections below are the earlier probe plan, unchanged)

### Probe result (two kernel variants, Q 608): MISS
/home/smarton/fasth3/data/t1540/PROBE.txt. K 160: blx04 job 244, exit 6, `TT_THROW: Statically allocated circular
buffers on core range [0-0 - 10-9] grow to 1767488 B which is beyond max L1 size of 1572864 B` (program.cpp:2716).
K 192: blx04 job 237, exit 7, ran out its 600 s inside a cold model load, no answer. The two-variant route is closed.

### Route taken: 112 SDPA cores at Q 256 (commit 16490d010193e41485ff811289eb831fb0826257 on this branch, not landed)
At 14208 rows Q 256 has 784 chunks = 7 x 112. The ring joint SDPA now reads `SDPAProgramConfig.sub_core_grids` as
extra worker cores after the 11x10 rectangle: (11,8) and (11,9), the last two of the all-gather column, free at
num_links 2. They join no K/V chain or row multicast and read K/V from DRAM. Every core then takes 7 chunks = 56
tile rows. Switch: `MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0` gives back task 1510's (192, 512) on 110 cores.
Files: attention_minimax_h3.py (+18), test_flash_minimax_h3.py (+29/-15), ring_joint_sdpa_device_operation.cpp
(+24), ring_joint_sdpa_program_factory.cpp (+65/-22). CPU: the test file's 11 tests pass against build
38050129ed12; the C++ was syntax-checked only (clang++-20 -fsyntax-only, -Werror). Committed with
SKIP=check-models-do-not-import-tests (the hook fails on models/tt_dit/tools/diffvae_bench.py:756, not my file).
Never run on a device yet. Risks: a core with work in no chain while a multicast flag is on (a wrong max-Q would
hang); the core set is no rectangle; the extras share column 11 with the all-gather workers.
10 s rung 77824: idle only 45.5 ms a forward and an even split needs 133 cores of 120: no change (arithmetic).

### Build
`ttp detach build1540 ... fasth3-build --tree 16490d010193...` from run 5854, started 18:23 EST; earlier trees took
about 35 min. Path /home/smarton/fasth3/data/builds/16490d010193 (marker `.fh-build-ok`), log
/home/smarton/fasth3/data/builds/16490d010193.log, rc /home/smarton/fasth3/tt-metal/tt-project/state/runs/5854/build1540.rc.

### Stop-check A/B (spec step 2)
Tree copy /home/smarton/fasth3/data/t1540/tree-16490d010193 (COMMIT, BUILD). run1540.sh uses the keyed build when
the tree copy has a BUILD file; new arm label `flashx0*` = extra cores off. Driver tt-project/t1540/chain1540b.sh:
waits on the build lock, then arm flashx0_15 (off: Q 192 on 110 cores; pays the cold kernel compile) and arm
flashon112_15 (tree default: Q 256 on 112 cores); up to 3 jobs of 600 s an arm (exit 7 = clock ran out, resumed).
Result: /home/smarton/fasth3/data/t1540/AB112.txt, last line `CHAIN1540B DONE`; state tt-project/t1540/chain1540b.*.

Lines written before any result of this A/B is read (not to be rewritten):
- PASS: flashon112_15's later forwards are at least 60 ms a forward faster than flashx0_15's (same build, same
  chain, clips after each arm's first). Then: picture, flicker and background rows by
  /home/smarton/fasth3/private/flash/RULE-add-1510.txt on seeds 44, 42, 43 (on against off, same noise; flicker
  rows first), tests by id, review, checks, landing.
- STOP: under 60 ms a forward gained, or the on arm is slower: land nothing, hand off with the rows.
- FAULT: the on arm hangs, throws or the device faults: land nothing; report the job's last 20 log lines and its
  first error line; the off arm's rows still stand as the same-build baseline.
- NO ANSWER: an arm has no steady clip after its 3 jobs: no verdict; say so, name what ran out.
Reference (task 1510, its tree, task 1442's build; mean call s; later forwards s each): Q 192 28.826; 4.358;
Q 256 on 110 cores 29.088; 4.416. Author's table: 27.77 s at 15 s (gap about 1.05 s), 15.22 s at 10 s (15.228 s).
Estimate, unmeasured: 0.27-0.31 s a forward if rows are lock-stepped; about 30 ms if the rotated Q split already
hides the uneven deal.

### Exact next step
When AB112.txt ends `CHAIN1540B DONE`: read it, apply the lines above, write the hand-off. Budget: the task has
about $13 left; picture rows and landing do not fit beside the verdict: they go to a `continue:` follow-up.

### State 2026-12-08 18:47 EST, run 5878 (woken by the under-use alarm on build1540; nothing new measured)
- The build was not hung: its cmake configure was cloning CPM packages from GitHub at about 0.2 MB/s (taskflow,
  268 MB, took about 20 min) with the host's load at 71. At 18:45 EST it was past taskflow, on capnproto. Left
  running; marked idle by design (`ttp detach <run 5854>/build1540.rc --idle-ok ...`).
- chain1540b (pid 1496427) still waits on the build lock. No device job of the 112-core A/B is submitted yet,
  AB112.txt does not exist, no verdict, nothing landed. No code or driver changed in this run.
- To keep in mind when the rows are read: with the extra cores the factory turns the rotated Q split off
  (`sub_core_grids cores are in no mcast row`), which may cost the on arm time.
- If the build fails, the chain's arms end with "T1205_INPUT no finished build" and AB112.txt is still written:
  then read /home/smarton/fasth3/data/builds/16490d010193.log for its first error line before anything else.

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

## State 2026-12-08 20:30 EST, run 5910, verdict (read this first)

Cell kernel-split-15s: picture verdict by the lines written at 20:25 (before any clip was opened): **MISS, nothing lands.**
- Speed (jobs 277 off, 283 on; /home/smarton/fasth3/data/t1540/AB112.txt): later forward 4.355 -> 4.216 s (139 ms, stop check PASS);
  calls off 30.424, 28.537, 28.570 s; on 28.627, 27.813, 27.697 s; author's table 27.77 s.
- Rows (/home/smarton/fasth3/private/flash/timings/QUAL-flashon112_15-vs-flashx0_15-n362.txt, ON/OFF 3-seed means):
  - line 1 static_leaves flicker 0.15500 / 0.14833: over the 1.03 line by 0.00222; tolerated spread of task 1488's two dense arms
    0.00167 (0.157 vs 0.158 printed) -> MISS beyond the tolerated miss (seed 43: 0.159 / 0.144 drives it).
  - line 2 pulse 0.0313 / 0.0303: over by 0.00102, tolerated spread 0.0011 -> tolerated miss.
  - line 3 held frames 3.3 / 2.3 %: over by 1.0, tolerated spread 1.67 -> tolerated miss.
  - static_text, fur f8/f24/f120, thin lines, luma, last frame, frame 0: hold.
  - first pass: luma PSNR 28.63 dB, latent PCC 0.9902, audio cosine 0.4751.
- Background row (post/flashon112_15-vs-flashx0_15/bgkept/*-raw.json, driver tt-project/t1540/bgkept1540.sh): ON 0.7587, OFF 0.7583: holds.
- Audio (/home/smarton/fasth3/data/t1540/AUDIO-1540.txt): ON no worse (LUFS -15.2/-13.9/-11.6 against -15.8/-13.9/-11.8; no clipping).
- VBench: no rows (vb1540 rc 75, route none); cannot change a MISS.
- Finding: the ON arm's frame hashes (8adfa694a6742f08 s44, 102b98c86283a498 s42, 121f169a4ec9a11b s43) equal task 1510's arms
  flashq256_15 and flashq256b_15, the dense Q 256 picture served before 1510 landed. The extra cores change no bytes against Q 256;
  the picture difference is only Q 256 against 1510's Q 192. This A/B is the mirror of 1510's own.
- Reconcile: `fasth3-reconcile bucket ... 5.875 48 139` rc 1: bucket 282.0 ms a forward (task 1501's 339.6 less 1510's 57.6) against
  139 ms taken, 143 ms open. Not profiled on the new head: with extra cores the rotated Q split is off, and the bucket sums core idle
  time while the ring step's wall time follows the slowest core and the all-gather hop.
- Tests: land head 141f1387e2f1: whole test_flash_minimax_h3.py 45 passed; on base 891bd27dc747 -k floor_rung: 12 failed, 5 passed.
- Cell kernel-split-10s: no job (task 1501's whole idle time 45.5 ms a forward is under the 60 ms line; no core count up to 112
  deals the chunks evenly). 10 s stays 15.228 s against the author's 15.22 s.

Closing steps: stop build1540l (feeds no landing), chain1540h never launched and is dropped (blx04 hold; cell missed), write
result.json status done, no_push, follow-up with the decision on the 15 s cell (re-judge on more seeds with lines first, or close).
Code stays on this branch: 16490d010193 (land head 141f1387e2f1 on ttp/t1540-...--land, not pushed).

## 2026-12-08 20:35 EST, run 5910, hand-off written
- result.json: status done, outcome shelved, no_push; one follow-up (re-judge on six seeds, lines first; land only if they hold).
- Ponytail lane (opus) on 891bd27dc747..141f1387e2f1: fail, one block: no op test of the extra-core path against torch in
  test_ring_joint_sdpa.py::test_ring_joint_sdpa_shapes (needs a device; step 3 of the follow-up). Notes: four test cases for lengths
  that never reach the change; 10 s gets no even share. Caller path at 14208 rows and the off value confirmed.
- By eye (crop sheets quills, chest, seed 44): same scene, no seam or new artifact. Videos not played.
- build1540l stopped, /home/smarton/fasth3/data/builds/141f1387e2f1 (partial, 1.4 G) removed. chain1540h never launched; dropped.

## 2026-12-08 20:45 EST, run 5910, send-back 1 (de-slop scan)
The hand-off check sent the hand-off back with the de-slop scan counts. Nothing fixed: result.json now has `slop_answer` (also in self_check): the findings are in tt-project/t1540 drivers and notes that never reach ltx-rt, name matches with files this task did not touch, and the one table entry of the unlanded code. Next step: none, stop.
