# t1666 notes (run 6431, 2026-12-09)

Goal: no FastH3 job body with the old trap (`trap 'true' TERM HUP INT` + `timeout -k`) left where a new chain can copy
or run it. f201 part skipped (outage, update of 16:55 EST; ledger entry 8745 covers the files there).

## Done so far (all in `tt-project/t1666/scratch/`, nothing on a box changed yet)
- Ported by `t1658/port1658.py 1612`: job1603.sh, job1622.sh, job1644.sh, job1633.sh, job1654.sh, job1660.sh
  (task 1660 ended without porting; 1661 and 1652 were ported by their own tasks).
- job1653.sh: `scratch/old/job1653.norm.sh` (joblog -> say, grep anchor) then port1658.py 1612 with number 1588.
- flashtask1467.sh: `port1467task.py` (sets 4 lines to the arm1526d anchors, runs port1658.py 1526d, sets them back).
- job1467.sh: `port1467job.py` (timeout loses `-k 25`; reap() names what is left, no KILL). `bash -n` only.
- Drivers: drive_flash1603/1622/1644/1660.py by `patch` of t1658/driver.diff; drive_flash1633/1654/1467.py hunk 1 by
  patch, hunk 2 by `hunk2.py`; drive1653.py by `port1653drv.py` (hand port, unproven on a device).
- `scratch/old/`: the originals (branch-only ones too: 1617, 1634, 1648 miss anchors, not ported).
- Ledger chore 7235 (blx04) renewed to 2026-12-16 18:14 EST.

## Box state read about 18:15 EST (read again before any change)
- yyz2-c21u08 `/mnt/raid/smarton/fasth3-c21u08` bin old: job1603.sh job1612.sh job1617.sh job1634.sh job1637.sh.
- yyz2-d30u08 `/mnt/raid/smarton/fasth3-d30u08` bin old: job1612.sh job1631.sh job1637.sh job1648.sh job1653.sh
  (job1667.sh is open task 1667's: not touched).

## Next steps, in order
1. Copy scratch ports over the tracked files (t1603/lane, t1622/lane, t1644/lane, t1653, t1467) and add the
   branch-only pairs (1633, 1654, 1660) under `t1666/ported/`; tp-commit.
2. Case sets in `t1649/dry1649.sh` (1603, 1622: DIFFS 4:1; 1644, 1633, 1654, 1660: 3:1; 1653: extra sed rules and
   DONE-check-a29b7b89691c); run through fasth3-cpu, detached.
3. Boxes, under `ttp lock <alias>` and only while job.lock is free: replace job1603.sh, job1612.sh, job1637.sh from
   the ported tracked copies, move the rest aside as `.pre-stoppath`; one ledger entry per box, 7 d.
4. c21u08 clean-up of tasks 1634 and 1656 (undo1634c.sh, `undo1656.sh yyz2-c21u08`, the two `_factored_<hash>`
   cache folders of prime job k1634p1-121529, the `*factor*` find), close ledger entry 8583.
5. `bash tt-project/t1658/wait1658.sh pick <alias> <folder>` for both boxes; result.json (no_push).

Left to report: t1486's author1486.sh, port1486.sh, prof1486.sh carry the old trap (not in the spec's list).

## State at 18:33 EST (2026-12-09), run 6431 after the 4th compaction

Done since the first commit (82623a698aaf):
- Ported copies are now in place over the tracked files: t1603/lane/job1603.sh + t1603/drive_flash1603.py,
  t1622/lane/job1622.sh + t1622/drive_flash1622.py, t1644/lane/job1644.sh + t1644/drive_flash1644.py,
  t1653/job1653.sh + t1653/drive1653.py (hand port, unproven on a device), t1467/job1467.sh (bash -n only),
  t1467/flashtask1467.sh + t1467/drive_flash1467.py (were untracked in the root; the untracked original
  driver was replaced by its ported form, the original flashtask1467.sh is in t1666/scratch/old/).
- Branch-only bodies of finished tasks 1633, 1654, 1660: ported pairs in t1666/ported/.
- t1649/dry1649.sh: case sets for 1603, 1622, 1644, 1633, 1654, 1660, 1653. t1666/dry1666.sh runs them in a
  row; detached as `dry1666` (log and rc in state/runs/6431/). 1603: all ok (8 ok, 0 miss).
- Not ported (anchors missing): t1486's author1486.sh, port1486.sh, prof1486.sh; branch-only job1617.sh,
  job1634.sh, job1648.sh (originals in scratch/old/). Their staged copies get moved aside.
- Undo scripts of tasks 1634 and 1656 copied to scratch/undo/. Calls:
  `undo1634c.sh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08 941295c29c7f`, `undo1656.sh yyz2-c21u08`.
- yyz2-c21u08 read at 18:29 EST (read-c21.sh): job.lock free; one `_factored_ec86e9a3` cache folder under
  cache/dit/minimax-h3/; old bin: job1603.sh job1612.sh job1617.sh job1634.sh job1637.sh.

Next, in this order:
1. Read dry1666.log; fix a failing case set and rerun that number only.
2. c21u08 under `ttp detach <name> --lock yyz2-c21u08`: clean-up of 1634/1656 (follow-up 17776), restage
   job1603/1612/1637 with drivers, move aside job1617.sh and job1634.sh; ledger entry; close 8583.
3. d30u08 the same way: restage job1612/1637, move aside job1631/1648/1653; never job1667.sh; ledger entry.
4. `wait1658.sh pick` for both lanes; f201 skipped (outage; ledger entry 8745 covers its files).
5. Notes, `tp-commit --check`, result.json (no_push).

## State at 18:35 EST (run 6431, after the 5th compaction)
- Lane changes: `t1666/box1666.sh <alias> [change|undo]` started detached for both lanes (run folder logs `box1666-c21u08.log`, `box1666-d30u08.log`; result in `t1666/scratch/stage-<alias>/RESULT`). At 18:33 EST both still wait on the lanes' locks (c21u08: ttproject task 11502; d30u08: Quad task 15554). The script replaces 1603/1612/1637 pairs from git HEAD, moves 1617/1634 (c21u08) and 1631/1648/1653 (d30u08) aside as `.pre-stoppath`, adds the ledger entry, and on c21u08 runs the 1634/1656 undo scripts and removes the spike file and the one `_factored_ec86e9a3` cache folder.
- Dry results of the first run: 1603 all ok. 1622, 1644, 1654, 1660: rc 2 (the harness plan `wex,ex` has no canvas). 1633: 3 misses, `say` not defined in the ported body.
- Fixes at 18:35 EST: dry1649.sh takes a plan per body (`PLN`, canvas z1536x672 for 1622, 1644, 1654, 1660) with canvas-named stand-in pictures; bodies that call `say` without defining it get `say() { job_say "$@"; }`. Rerun detached as `dry1666b` (1622 1644 1633 1654 1660), logs in `t1666/scratch/dry/`.
- Next: read `dry1666b.log` and `dry1666.log` (1653); read both box logs; when c21u08's clean-up is clean, `ttp note` what was removed and `ttp machines change close 8583`; `bash tt-project/t1658/wait1658.sh pick <alias> <folder>` for both lanes; hand-off. f201: skipped (outage), ledger entry 8745 covers its files.

## State at 18:38 EST (the two sections above first carried clock times 30 min ahead; corrected at 18:42 EST)
- Dry: 1603 and 1653 all ok (8 ok, 0 miss each). Rerun `dry1666b` (1622 1644 1633 1654 1660) runs detached: rc file `tt-project/state/runs/6431/dry1666b.rc`, per-body logs `t1666/scratch/dry/dry-<n>.log`.
- Step 3 read (wait1658.sh pick), both OK with gate=1 body=1 passed=1 and a DONE line: yyz2-c21u08 job k1656t1-172823-base (job1656, DONE 12:30:53 EST); yyz2-d30u08 job t1652-t1-194649-1 (abjob1652, DONE 14:53:15 EST). f201: not read (outage; ledger entry 8745 covers its files).
- Both lane runs (`box1666-c21u08`, `box1666-d30u08`) still wait on the lanes' locks at 18:41 EST. Committed head: 8000305f69a1 plus this note.
- Exact next step for the wake: `tail -n 15 tt-project/state/runs/6431/box1666-<alias>.log | cut -c1-240` and `cat t1666/scratch/stage-yyz2-<alias>/RESULT`; a run that ended 75 (job.lock held) is started again the same way (`ttp detach box1666-<alias>-2 --lock yyz2-<alias> --idle-ok "waits on the lane's lock" -- bash tt-project/t1666/box1666.sh yyz2-<alias>`). When c21u08's log shows both undo scripts rc 0, `FACTOR left in cache (4 levels): 0` and an empty `LEFT of 1634/1656`: `ttp note` what was removed (tree-941295c29c7f, t1634c, tasks/t1634c-*.env, out/fl1634*, jobs/k1634*, tmp/stage1634c, t1656, in/test_t1634_spike.py, the one `_factored_ec86e9a3` cache folder with its size; the spec expected two factored folders, one was there) and `ttp machines change close 8583`. If the clean-up could not run: ledger entry for task 1656's files with undo `bash tt-project/t1666/scratch/undo/undo1656.sh yyz2-c21u08`, 7 d. Then read `tail -n 6 tt-project/state/runs/6431/dry1666b.log`, and write the hand-off (conclusion lines are in the section "State at 18:33 EST" and in this one).

## State at 18:50 EST (run 6439, the wake after the lane runs; this section first carried clock times 7 min ahead, corrected at 18:55 EST)
- Both lane runs of run 6431 ended rc 4 with NOTHING changed on either box: `another base: bin/job1634.sh` (c21u08) and
  `bin/job1648.sh` (d30u08). Cause: a bug of box1666.sh, not the boxes: ssh joins its words and the far shell splits
  them again, so the aside list ("a b") arrived as two words and its second name was read as a file to replace. Fixed
  (the list goes as one word with commas; commit 69b157f3c6d0). Left on the boxes by the first run: the temporary
  copies `bin/.job<n>.sh.t1666` and `in/.drive*.py.t1666` (hidden names, no job reads them; the second run renames them).
- Second lane runs started detached at 18:50 EST: `box1666-c21u08-2`, `box1666-d30u08-2` (logs and rc in
  state/runs/6439/; RESULT in t1666/scratch/stage-<alias>/). No open task's drivers name the bodies they touch
  (grep of the folders of tasks 1677, 1675, 1673, 1667, 1659, 1657, 1668: none).
- Dry rerun b: 1622 and 1633 all ok (8 ok, 0 miss each). 1644, 1654, 1660 missed on the harness's plan again (their
  bodies want `-z<w>x<h>-` inside a token, and 1654 takes z768x1344 or z1344x768 only): plans fixed in dry1649.sh,
  rerun `dry1666c` (1644 1654 1660) started 18:50 EST, rc file state/runs/6439/dry1666c.rc.
- Next: as in the section above (read both box logs and RESULT files; c21u08 clean: `ttp note` what was removed and
  `ttp machines change close 8583`; then the hand-off).

## State at 18:55 EST (run 6439, after its 1st compaction)
- Dry rerun c: 1644 all ok (8 ok, 0 miss); 1654 and 1660 still run.
- arm1526d.sh: its own dry script `t1666/dry1526d.sh` (the body is no job<n>.sh: no stop call, its stop is a signal to the
  body or 25 s past T1467_DEADLINE; it runs unchanged against a throw-away folder /home/smarton/fasth3/data/t1666/dry-1526d,
  with task 1649's stand-in driver). Started detached 18:53 EST as `dry1526d` (rc file state/runs/6439/dry1526d.rc).
- Both second lane runs still wait on the lanes' locks (c21u08: a ttproject holder since 18:46 EST; d30u08: Quad task 15554's
  job b6smoke3 since 18:47 EST).

## State at 18:58 EST (run 6439, after its 2nd compaction)
- yyz2-d30u08: DONE at 18:54 EST (run `box1666-d30u08-2` rc 0, between jobs, under the lane's lock). Replaced from the ported
  tracked copies: bin/job1612.sh, in/drive1612.py, bin/job1637.sh, in/drive1637.py (DONE-stage1637 rewritten, its check
  passes). Moved aside as `.pre-stoppath`: bin/job1631.sh, bin/job1648.sh, bin/job1653.sh. No old trap is left under a
  runnable name there. Ledger entry 8783 (undo `ttp lock yyz2-d30u08 -- bash tt-project/t1666/box1666.sh yyz2-d30u08 undo`,
  ends 2026-12-16 18:54 EST).
- yyz2-c21u08: run `box1666-c21u08-2` still waits on the lane's lock (a ttproject holder, shared, since 18:46 EST).
- Dry: 1644 and 1654 all ok (8 ok, 0 miss each); 1660 runs; `dry1526d` waits behind it.
- `t1666/finish1666.sh [run folder]`: the closing steps as one call. It writes `t1666/scratch/FINISH`; when c21u08's log
  shows both undo scripts rc 0, clean-up rc 0, no `*factor*` name left and an empty LEFT list, it posts the note of what was
  removed and closes ledger entry 8583 (once). Exit 0 all done, 1 a lane run has not ended, 4 read FINISH.
- Exact next step for a wake: `bash tt-project/t1666/finish1666.sh` (if not run by the wait), read `t1666/scratch/FINISH`;
  a c21u08 run that ended 75 is started again (`ttp detach box1666-c21u08-3 --lock yyz2-c21u08 --idle-ok "waits on the
  lane's lock" -- bash tt-project/t1666/box1666.sh yyz2-c21u08`, then `finish1666.sh <its run folder>`); a clean-up that
  could not run: ledger entry for task 1656's files with undo `bash tt-project/t1666/scratch/undo/undo1656.sh yyz2-c21u08`,
  7 d, entry 8583 stays open. Then the hand-off (no_push).

## State at 19:04 EST (run 6439, after its 3rd compaction)

- Dry runs, all ok (8 ok, 0 miss each): 1603, 1653, 1622, 1633, 1644, 1654, 1660 (`dry1666.sh`), `t1526/arm1526d.sh`
  (`dry1526d.sh`: static, A, B, C, D, E, G, F; rc 0 at 19:03 EST). `t1467/flashtask1467.sh` (`dry1467t.sh`, new):
  static, A, B, C, D, E, G ok; case F (about 90 s) was still running at 19:03 EST, rc file
  `state/runs/6439/dry1467t.rc`.
- yyz2-d30u08: done at 18:54 EST (ledger entry 8783). yyz2-c21u08: `box1666-c21u08-2` still waits on the lane's
  lock (a ttproject post-land check, pid 2027929, shared, since 18:46 EST).
- Bodies left with the old trap in the tracked tree (git grep at 19:02 EST): `t1486/author1486.sh`, `port1486.sh`,
  `prof1486.sh` (finished task 1486, not in the spec's list). `port1467task.py` names port1486.sh and prof1486.sh as
  inputs it can take: next, try it on both into `scratch/`; author1486.sh runs the authors' own test under
  `timeout -k`, which the stop-file port does not fit.
- Exact next step: as in "State at 18:58 EST" (finish1666.sh once the c21u08 run ended, then the hand-off).

## State at 19:06 EST (run 6439): everything but yyz2-c21u08 is done

- `dry1467t` ended 0 at 19:04 EST: `t1467/flashtask1467.sh` all ok (static, A, B, C, D, E, G, F). With it every ported
  body of this task has a dry run that passed, but `t1467/job1467.sh` (`bash -n` only: it is the lane's job script
  around the task body, with no driver of its own).
- Task 1486's three bodies (`t1486/author1486.sh`, `port1486.sh`, `prof1486.sh`) are NOT ported: `port1467task.py`
  does not write them (anchors missing), and author1486.sh runs the authors' own test under `timeout -k`. Commit
  53a5bab7189d put a guard before their first command: each prints `refused, this body still has the old trap` and
  exits 3 before anything opens. A port by `t1658/PORT-STOPPATH.md` removes the guard. Their box, yyz2-d35u08, is no
  lane of `harness/bin/fasth3-lanes.txt` today; it was not read.
- yyz2-d26u08 (read only, 19:05 EST): 2 scripts under bin and tasks, none with the old trap. om-f3-gbh02 and f202
  were not read (not in the spec's list; f202 is frozen). f201: outage, nothing read or changed, ledger entry 8745.
- yyz2-c21u08: `box1666-c21u08-2` still waits on the lane's lock (ttproject post-land check, pid 2027929, shared,
  since 18:46 EST; 23 min old at 19:04 EST).
- The hand-off text for the end is drafted in `t1666/handoff-draft.json`: the wake runs
  `bash tt-project/t1666/finish1666.sh`, reads `t1666/scratch/FINISH`, fills the `<C21 ...>` parts of the draft
  (the lane's result line, its ledger entry from `scratch/stage-yyz2-c21u08/ledger.out`, whether 8583 is closed) and
  writes it as its own run's result.json. Cases: FINISH exit 1 = still waiting (hand off `waiting` again with the
  same probe); a c21u08 rc of 75 = start `box1666-c21u08-3` as in "State at 18:58 EST"; clean-up not clean = ledger
  entry for task 1656's files (undo `bash tt-project/t1666/scratch/undo/undo1656.sh yyz2-c21u08`, 7 d), 8583 stays
  open, follow-up named like follow-up 17776.

## Final state at 19:35 EST 12-09 (run 6448): done
- yyz2-c21u08: `box1666-c21u08-2` got the lane's lock at 19:24 EST after 34.8 min and ended rc 0. Replaced from the
  ported copies: bin/job1603.sh, in/drive_flash1603.py, bin/job1612.sh, in/drive1612.py, bin/job1637.sh,
  in/drive1637.py; moved aside as .pre-stoppath: bin/job1617.sh, bin/job1634.sh; `LEFT old trap under a runnable
  name: []`. Ledger entry 8788 (ends 2026-12-16 19:24 EST; undo `ttp lock yyz2-c21u08 -- bash
  tt-project/t1666/box1666.sh yyz2-c21u08 undo`).
- Clean-up of tasks 1634 and 1656 there (follow-up 17776): undo1634c rc 0, undo1656 rc 0; also removed
  in/test_t1634_spike.py and the one factored cache folder
  cache/dit/minimax-h3/transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9_factored_ec86e9a3 (30G; the spec
  expected two, one was there); `FACTOR left in cache (4 levels): 0`, `LEFT of 1634/1656: []`. `finish1666.sh` posted
  the note and closed ledger entry 8583 (FINISH exit 0, 19:26 EST).
- Date slip fixed: box1666.sh line 77 took the date from the host's zone (UTC), so entry 8788 and the lane's RESULT
  file said `19:24 EST 12-10`. The entry's text now says 12-09 (`ttp machines change edit 8788 --what`), the script
  takes the date in America/Toronto; scratch/stage-yyz2-c21u08/RESULT and FINISH keep the wrong `12-10` as written.
- Tasks 1652 and 1661 ended `done` and ported their own bodies; 1660's was ported here.
- Nothing is left to do for this task but the follow-ups in the hand-off (f201's first stop-path job; task 1486's
  three guarded bodies; the first real job of the hand-ported pairs).
