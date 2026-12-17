# task 2067: yyz2-c31u02, clean-up of finished tasks' FastH3 data under /mnt/raid/smarton

Run dir of the work: R = /home/smarton/fasth3/tt-metal/tt-project/state/runs/8429 (run 8429, 12-17).
Records (not in git): /home/smarton/fasth3/data/t2067/record/ (inventory, box sha256, match lists, copy lists, removal scripts and logs).

## State at 11:25 PST 12-17

- Phase 1 done 11:10:26-11:11:01 PST: 28 targets removed (13 whole folders, the reproducible parts of 4), 321.68 GB freed.
  /mnt/raid: 880G, 577G used, 303G free (66%) at 10:46 PST -> 277G used, 603G free (32%) at 11:11 PST.
- Phase 2 runs detached (`R/rm/phase2.sh`, log `R/phase2.log`, rc `R/phase2.rc`): it waits for the copy job `copy2067`
  (results of t1917, t1659, t1895, t1631 not yet on the project host, 6.9 GB at about 1.2 MB/s, end about 12:45 PST),
  then removes each of these four folders whose copy check passed, closes its ledger entry, and writes the final df.
- 10 ledger entries closed (below). No result file lost: every result file removed had a copy on the project host with
  the same sha256 before its removal.

## State at 15:35 PST 12-17 (run 8481)

- The first phase 2 driver (`R/rm/phase2.sh`) stopped at 15:02 PST with `PHASE2 STOP: copy job not finished after 4 h;
  nothing removed`: the copy route gave 0.2-0.6 MB/s and cut rsync 8 times. The copy job `copy2067` (pid 3543881) still
  runs: t1917 and t1659 are copied and checked, t1895 is at 68 of 359 files, t1631 (36 files, 2.26 GB) comes last.
- Phase 2b runs detached from run 8481: `tt-project/t2067/p2b.sh`, log and rc `W/p2b.log`, `W/p2b.rc`
  (W = tt-project/state/runs/8481). Stage d removes fasth3-t1659 and fasth3-t1917 at once and closes #8772 and #10693;
  stage e waits for the copy job (7 h cap), then does the same for fasth3-t1895 (#10538) and fasth3-t1631 (#8559).
  Added check: every file matched to a host copy still has that copy at its size.
- The wait's `on_pass_cmd` is `python3 tt-project/t2067/finish.py`: on `PHASE2B OK` it copies the logs to the record
  folder, appends "## Phase 2 result" to this file, commits it and writes the `done` hand-off.

## Method

1. All 18 candidate tasks are `done` (`ttp task FastH3 show`); only queued task 1556 names any of them.
2. Inventory of every entry with `find -xdev` (no link followed): 111,549 entries. Content sorted into reproducible
   (weights fetched from public sources or copied from the project host, python envs, uv and HF caches) and results.
3. sha256 of every result file on the box (4,634 files). Matched by size then sha256 against the project host:
   3,800 files (51.95 GB) had a copy already (in /home/smarton/fasth3/data 2,790, /home/smarton/fasth3/private 756,
   tt-project 57, empty files 197); 834 files (30.64 GB) had none.
4. Unmatched files pulled box -> host with rsync into /home/smarton/fasth3/data/t<id>/from-c31u02/ and checked with
   `sha256sum -c` against the box's sums (log lines `CHECK <id> rc=0 expect=N list=N bad=0` in `R/copy2067.log`).
   Exception t1678: its 118 unmatched files are 23.76 GB, over the spec's 20 GB limit, so they stay on the box.
5. Before each removal: a fresh listing showed 0 entries new or changed since the hashed inventory; `verify-cover.py`
   showed every file under the targets is reproducible, matched, copied and checked, or empty (UNCOVERED=0); on the box
   the script checked that every entry is ours, that one device holds the folder and no mount lies in it, unlinked the
   symlinks that point outside the target (the link only, each logged as UNLINK in rm1.log), and checked processes:
   the arguments of every account's processes and the cwd, exe and open files of our own. The cwd and open files of
   other accounts' processes cannot be read without root. Then `rm -rf --one-file-system` on that target only.

## Per folder (GB decimal; "before" is apparent size, hard links counted per name)

| folder | before | removed | on the box now | result files: copy found / copied and checked | ledger |
|---|---|---|---|---|---|
| fasth3-t1603 | 5.58 | 5.58 (whole) | - | 984 / 72 | #8494, #8552 (t1630's files) closed |
| fasth3-t1686 | 11.66 | 11.66 (whole) | - | 417 / 55 | no open entry |
| fasth3-t1693 | 8.29 | 8.29 (whole) | - | 381 / 49 | no open entry |
| fasth3-t1700 | 6.09 | 6.09 (whole) | - | 269 / 33 | #9088 closed |
| fasth3-t1745 | 0.002 | whole | - | 1 / 0 | no open entry |
| fasth3-t1749 | 0.016 | whole | - | 9 / 0 | no open entry |
| fasth3-t1756 | 0.52 | 0.52 (whole) | - | 244 / 49 | #9918 closed |
| fasth3-t1785 | 0.12 | 0.12 (whole) | - | 127 / 6 | #10015 closed |
| fasth3-t1792 | 20.85 | 20.85 (whole) | - | weights copy only (5 files, sums equal the project host's) | #10237 closed |
| fasth3-t1793 | 0.088 | whole | - | 46 / 6 | #10136 (t1808's files) closed |
| fasth3-t1809 | 0.060 | whole | - | 33 / 5 | #10162 closed |
| fasth3-t1908 | 0.006 | whole | - | 0 / 7 | #10605 closed |
| fasth3-t2052 | 0.021 | whole | - | 10 / 1 | no open entry |
| fasth3-t1678 | 36.04 | 12.22 (dev, dev1691, devF: all had copies) | 23.8: ref 14.23, tf24 4.70, tf36 4.83, in, bin, lnk | 238 / 0; 118 files (23.76 GB) have no copy and stay | #8857 (dev1691) closed; #8809 stays open |
| fasth3-t1659 | 149.59 | 146.72 (weights fetch 145.4, venv, uv-cache, hf-home) | 1.87 until phase 2 | 39 / 8 (1.67 GB) in phase 2 | #8772 in phase 2 |
| fasth3-t1917 | 81.29 | 80.12 (weights fetch 80.1, hf-home) | 1.17 until phase 2 | 64 / 30 (0.84 GB) in phase 2 | #10693 in phase 2 |
| fasth3-t1895 | 38.22 | 29.31 (weights copy 27.4, venv, uv-cache, VAE part) | 7.91 until phase 2 | 681 / 359 (2.11 GB) in phase 2 | #10538 in phase 2 |
| fasth3-t1631 | 3.15 | 0 | 3.15 until phase 2 | 257 / 36 (2.26 GB) in phase 2 | #8559 in phase 2 |
| fasth3-checks | 4.01 | kept, in use | 4.01 | not touched | entries left |
| fasth3-score | 4.98 | kept, in use | 4.98 | not touched | entries left |
| fasth3-t1735 | 5.74 | kept, in use | 5.74 | not touched | entries left |

Copies made (all `COPY rc=0`, `CHECK rc=0 bad=0`): /home/smarton/fasth3/data/t<id>/from-c31u02/ for t1785 (6 files),
t1793 (6), t1809 (5), t2052 (1), t1603 (72), t1686 (55), t1693 (49), t1700 (33), t1756 (49), t1908 (7).

## Next step (only if a wake comes: the driver failed or finish.py refused)

1. Read `W/p2b.log` (short). `KEEP`, `SKIP`, `STAGE .. STOP`, `NOTCLOSED`, `PHASE2B STOP` or `PHASE2B PARTIAL` name what
   stayed and why. A plain route fault: start `tt-project/t2067/p2b.sh` detached once more with `--idle-ok` (a folder
   already gone logs `GONE`, a closed entry is left alone; finish.py reads `W/p2b.log`, so copy the new log there).
   Never an undo twice.
2. A folder whose copy check did not pass stays on the box: report it as kept with the reason, its entry left open.
3. `python3 tt-project/t2067/finish.py --dry` prints the notes section and the hand-off from the logs; without `--dry`
   and with TTP_RESULT set it writes them (it needs all four folders removed and their entries closed).
4. Hand-off `done`, `no_push` "clean-up and notes only, no code", outcome kept; follow-up: fasth3-t1678's 23.76 GB of
   results on the box (ref, tf24, tf36) with no host copy; entry #8809 stays open until that is decided.
