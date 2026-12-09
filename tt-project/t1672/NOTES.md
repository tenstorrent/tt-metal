# Task 1672 notes (state of 16:45 EST 12-09)

Goal: Flash 10 s text, our ltx-rt tip (f45ee407c95d, build key a29b7b89691c) against the author's
branch (4bf18ea1f153 over main 87a83b29395d), both on one box inside one lock hold. Table and notes only.

## Done
- Rule: RULE-1672.md (commit 24b95ec7e8a6), copy in /home/smarton/fasth3/private/flash/RULE-add-1672.txt.
- Box: yyz2-d30u08 (lane /mnt/raid/smarton/fasth3-d30u08). c21u08 is out (31 of 32 chips; coordinator
  16:28 and 16:35 EST: start nothing there at all, no file or CPU work either), d26u08 not READY, f201 only
  if the d30u08 wait passes 45 min (160 W limit: say so on its rows; twin first, tt-project/t1597/submit1597.sh).
- Rows only from jobs that start after 15:46 EST 12-09 (Quad reset d30u08 about 15:41-15:45 EST).
- Staging: both trees and his prebuilt main are on the lane (stage1672.sh DONE at 16:38:40 EST, after
  three failed tries of the main copy: the lane's one ssh connection drops under load).
- Change ledger: yyz2-d30u08 entry #8768 (files only; undo is an rm of t1672/, tree-f45ee407c95d,
  bin/abjob1672.sh, out/ss1672*, jobs/t1672-*; expires in 3 days).
- Files here: stage1672.sh, drive_ours1672.py (unchanged copy of task 1652's drive_flash1652.py),
  drive_his1672.py (task 1642's driver + stop path of 610bb9728a6a, text clips, -r2 repeats),
  abjob1672.sh (lane job body), collect1672.sh (CPU-only import check of both drivers on the lane),
  chain1672.sh (the detached chain), table1672.py (builds the table by the rule; tested on task 1652's and
  task 1642's records only: its arms.txt and flash-*.log parts have seen no real file yet).

## Running (detached, holds no worker place)
- `ttp detach chain1672b` (second launch, 16:43 EST): log tt-project/state/runs/6392/chain1672b.log, rc file
  tt-project/state/runs/6392/chain1672b.rc. The first launch (chain1672) ended rc 6 at 16:40 EST before any
  device job: the collect check of his tree died with a bus error (rc 135) because build_Release/lib/_ttnncpp.so
  on the lane was a 60 MiB partial file (source 90537528 bytes) that a dropped rsync left and the next rsync,
  though it ended rc 0, did not replace. Copied again at 16:41 EST; then his main, its compiler folder, his tree
  and our tree were compared by checksum with the lane (rsync -c --dry-run: no file differs; verify.log and
  verify2.log in the chain folder). Lesson: after a dropped rsync, rc 0 of the next one is no proof; compare by
  checksum before the DONE marker. Its own files: /home/smarton/fasth3/data/t1672/chain/
  (stage.log, prepare.log, TREES-READY, jobs-t1672-j<n>.log, job-<n>.result, back.log, DONE).
- Steps: prepare (drivers and job body to the lane, collect check; `prepare failed` ends it with rc 6
  before any device job), then three jobs, ONE LOCK HOLD EACH (`ttp lock --step test yyz2-d30u08`):
  job 1 `h` (his tree alone, compiles its kernels on the lane; spare rows), job 2 `oh` (repetition 1,
  ours first), job 3 `ho` (repetition 2, his first). Each 570 s at most. Both arms of a repetition are
  inside one job, so inside one hold. A job on record is never run again (relaunch the same chain).
- Rows come back to /home/smarton/fasth3/data/t1672/lane-yyz2-d30u08/{out/ss1672{o,h}<n>,jobs/t1672-j<n>}.
- Chain exit: 0 three jobs done; 6 a job or the prepare failed (read the log's last lines); 3 staging;
  75 no lock in 3 h; 7 stop asked.

## Next (the run after the chain ends)
1. `tail -n 20 tt-project/state/runs/6392/chain1672b.log`; `cat /home/smarton/fasth3/data/t1672/chain/job-*.result`.
   A failed job: quote the last 20 lines and the first error line of its jobs-<tag>.log and flash-<a>.log.
   Job 1 cut at its budget (rc 7) is fine: the kernels stay and jobs 2 and 3 still run.
2. `python_env/bin/python tt-project/t1672/table1672.py --first` -> `ttp note "FIRST: ..."`.
3. `table1672.py --out /home/smarton/fasth3/private/flash/timings/GAP-1672-d30u08.txt`; check a few rows
   by hand against the records; add: switches that differ from serving defaults (ours ran traced with
   DYNAMIC_LENGTH=0, LOWRES_STEPS=0, H3_SOL_ATTN=0, PROMPT_REUSE=0; his ran his defaults: dynamic length
   on, eager forwards), padded rows and block sizes (task 1474: 76800 ours against 73728 his), the
   ab-check beside task 1474's table and task 1652's base rows (13.935 / 14.012 s are call_s: the encode
   section is inside, 0.004-0.005 s a steady clip with prompt reuse), gap lines against 13.54 s and 8.0 s.
4. Differences: for each stage his code wins by the rule, read both trees (`git show origin/ltx-rt:<path>`
   against `git show 4bf18ea1f153:<path>`), size it in seconds a clip from the rows, say what a port needs.
   One follow-up per difference, titled with its measured seconds. One line against his table (his box,
   clock, firmware, load, prompts and seeds are not known).
5. result.json: `message` under 800 characters, cells rule, trees-ready, jobs, table, differences,
   no_push "a table and notes only"; `ttp obligation receipt o569`; close ledger #8768 if the lane files
   are removed, else leave it to expire; `tp-commit --check` clean.

## Run 6414 (17:11 EST 12-09, after the project host's reboot at 17:02 EST)
- chain1672b died with the reboot while it waited for the yyz2-d30u08 lock: no device job had run. Its
  job-1.result (rc 143, lock wait) and log are set aside in /home/smarton/fasth3/data/t1672/chain/cut-by-reboot/.
- chain1672.sh changed: a job whose lock was never taken leaves no record (return 9, or exit 7 on a stop), and a
  stop ends the chain instead of running through to "DONE three jobs".
- Relaunched 17:12 EST: `ttp detach chain1672c --resumable` (log tt-project/state/runs/6414/chain1672c.log,
  rc tt-project/state/runs/6414/chain1672c.rc). The lane did not reboot (up 22 h, 32 chips); prepare and the
  import check passed again (17:13 EST).
- 17:13 EST: the chain got the lock at once, but the job body refused to open (exit 75, nothing opened): the chips
  were held by a process of Quad's tray test (/mnt/raid/smarton/traytest-land-9af668cd-d30u08-1209T2031, job.sh
  since 15:34 EST, its reliability.sh --stop started 17:13 EST). The chain tries again every 60 s (3 h limit).
- Next: as in "Next" above, with the log and rc of run 6414.

### Run 6414, hand-off state (17:20 EST 12-09)
- No device job of this task has opened a chip yet; no clip is timed.
- chain1672c (pid 628491, `--resumable`) waits on the yyz2-d30u08 lock; at 17:16 EST the lock was held by task 1669
  (chain1669-pic) since 17:13 EST: it took the lock in the minute after job 1's first try was refused (75, chips held by
  Quad's tray test). The chain tries again every 60 s (3 h limit).
- Lane host at 17:16 EST: 1-minute load 43-53 on 60 CPUs (two weka client threads at 100%, Quad's suite-pool stub runs,
  task 1669's CPU work). Every row carries its load; the rule gives a verdict only where the two arms' mean loads are
  within 5 inside a repetition. Read the loads first at the wake.
- `wait1672.sh` now probes `state/runs/6414/chain1672c.rc`: passes when the chain ended, or when `job-2.result` exists
  and `/home/smarton/fasth3/data/t1672/chain/FIRST-noted` does not (touch it after the `FIRST:` note). No f201 fallback.
- At the wake for job 2: `table1672.py --first`, `ttp note "FIRST: ..."`, `touch .../chain/FIRST-noted`, hand off `waiting`
  again on the same probe if job 3 is still due. At the chain's end: the "Next" section above.

## Run 6419 (2026-12-09, 17:15-17:50 EST)

- **Job 1 failed, no clip timed** (t1672-j1, arm h, 17:18:31-17:19:51 EST, lane load1 108 -> 101, device open 56 s,
  closed cleanly, exit 6). First error line:
  `RuntimeError: Unable to load the tensor from .../t1672/dit/minimax-h3/transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9/TP4_0_SP8_1_mesh4x8_bf16/time_embedder.linear_1.weight.tensorbin.  The file does not exist.`
  Cause (read on the lane): stage1672.sh linked his cache leaves to the lane's own cache after a `test -e` only. The
  lane's Flash leaf has 501 of the reference's 505 files (the four time_embedder.linear_{1,2}.{weight,bias} files
  are not stored by our tip), and its VAE layout folders carry a hash (`TP1_0_mesh4x8_fp32_c8fc...`) that his tree
  does not look for. It counts as one of the 3 device jobs: **2 left**.
- **Cache fix done 17:39:55 EST** (cachefix1672.sh + cachelane1672.sh, CPU only, no lock): `t1672/dit` on the lane is
  now a tree of its own, 2021 links into the lane's cache + 4 files (6.9 MB) copied from the project host + 5 empty
  cache_dict.json; the 1042 files of the transformer and both VAE leaves have the reference's sha256. Marker
  `t1672/CACHE-OK` on the lane (manifest 2be7d76d3b22, 2030 files). Work folder /home/smarton/fasth3/data/t1672/cachefix.
- **Route**: the ssh route to the yyz2 boxes is a forward on the user's Mac; it was down about 17:02-17:30 EST
  (project host reboot). Coordinator update 17:36 EST: a lost route is no failure. chain1672.sh now waits on a
  reach test with no lock held, counts no try for it, and reads a job whose ssh was cut back from the lane's
  `jobs/<tag>/result` (abjob1672.sh writes it at its end).
- **Plan** (RULE-1672.md addendum): job 2 = `ho all` (his arm with the whole budget: kernels compile cold; ours when
  110 s are left), job 3 = `oh`. One counting repetition only -> stages "measured but not ruled" + a follow-up.
- **Chain**: `chain1672d` (run 6419), rc file tt-project/state/runs/6419/chain1672d.rc, state in
  /home/smarton/fasth3/data/t1672/chain (job-1.result kept; the old DONE moved to DONE.job1). Wake: wait1672.sh.
- **Next step at the wake**: `python_env/bin/python tt-project/t1672/table1672.py --first` -> `ttp note "FIRST: ..."`
  -> `touch /home/smarton/fasth3/data/t1672/chain/FIRST-noted`; after job 3:
  `table1672.py --out /home/smarton/fasth3/private/flash/timings/GAP-1672-d30u08.txt`, hand-check rows, the ab-check,
  gap and reconcile lines, the read of both trees per faster stage, follow-ups, `ttp obligation receipt o569`.
  table1672.py has seen no real rows yet: check its output against the logs by hand.

## Run 6419, results (18:15 EST 12-09): jobs 2 and 3 ran, table written, nothing ruled
- Chain chain1672d ended rc 0 at 17:56 EST. All 3 device jobs are used (job 1 no clip, jobs 2 and 3 both trees). No further job by this task.
- job 2 (t1672-j2, 17:41-17:50 EST, his first): ours / his whole clip 14.385 / 14.711 s, steady forward 2061.2 / 2031.1 ms,
  audio 0.065 / 0.480, video 1.424 / 1.508, set-up 0.177 / 0.328, text encode 0.329 / 0.193; mean load1 66.6 / 53.6.
- job 3 (t1672-j3, 17:50-17:56 EST, ours first): 14.150 / 15.509 s, steady forward 2063.2 / 2049.5 ms, audio 0.057 / 0.646,
  video 1.384 / 1.803, set-up 0.117 / 0.492, text encode 0.195 / 0.247; mean load1 23.9 / 79.2.
- Rule verdict: loads 13 and 55 apart (rule: within 5), so no stage is ruled; rows are to be repeated under level load.
- Both trees ran 73,728 padded rows; ours bucketed + traced audio, his dynamic-length + eager audio.
- Table: /home/smarton/fasth3/private/flash/timings/GAP-1672-d30u08.txt (sections 1-6 from table1672.py, hand-checked on
  the n2 whole-clip means; section 7 = READ-1672.txt here: verdict, differences, gap, reconcile, ab-check, conclusion).
- Next step: none for this task but the hand-off (result.json in the run folder, receipt for o569). Follow-ups: the repeat
  under level load (job body needs the soak's YIELDED wait of task 1667's job script), and the forwards read (his 0.08-0.18 s).

## Run 6419, job 4 queued (18:06 EST 12-09)

- Coordinator's update of 18:01 EST: the table needs one repetition the rule can count; ONE more both-tree job
  after Quad's run on yyz2-d30u08 has ended (job 1 timed no clip and does not count against the limit; the rule
  file RULE-1672.md stays as written). At most 600 s, preemptable.
- `chain1672.sh` now goes on after job 3: `quiet()` (no lock; read-only: no live reliability.sh of a
  traytest-land folder, twice 60 s apart, and 1-minute load under 8; deadline 5400 s, then exit 8 and no job),
  then `run 4 t1672-j4 570 ho` (his tree first, then ours: the rule's next repetition, n4).
  `table1672.py` reads repetition 4 (`out/ss1672o4`, `out/ss1672h4`, `jobs/t1672-j4/arms.txt`).
- Launched detached as chain1672e (pid 355698), 18:05 EST:
  log `tt-project/state/runs/6419/chain1672e.log`, rc `tt-project/state/runs/6419/chain1672e.rc`.
  First reading 18:06 EST: `soak=0 load1=15.61` (Quad's run has ended; the load is falling).
  Last reading: `/home/smarton/fasth3/data/t1672/chain/QUIET-last`. Job record: `.../chain/job-4.result`.
- Wake check: `ttp detach --check .../state/runs/6419/chain1672e.rc` (or `tt-project/t1672/wait1672.sh`).
- Next step at the wake (a new run; write result.json only to that run's folder):
  1. `tail -n 8` of the chain log; `cat /home/smarton/fasth3/data/t1672/chain/job-4.result`.
     rc 0 or 7 with clips: go on. Exit 8 (not quiet) or a device-open failure (a collision, no failure
     record, no reset): launch the same chain again detached and hand off `waiting`.
  2. `python_env/bin/python tt-project/t1672/table1672.py --out /home/smarton/fasth3/private/flash/timings/GAP-1672-d30u08.txt`
     (it overwrites the file: sections 1-6), then bring `READ-1672.txt` up to date (n4 row, each tree's
     1-minute load at start and end from `lane-yyz2-d30u08/jobs/t1672-j4/arms.txt`, the verdict by the
     rule's exact text: n2 and n3 fail its load test, so n4 is at most one counting repetition; read the
     rule's clause on fewer than two counting repetitions and say plainly what it counts) and append it
     to the table file again as section 7.
  3. `ttp progress report result "<quiet-box row>" --key d30u08-quiet`; the answer line says which stage
     differences the rule counts; `ttp obligation receipt o569 ...`; result.json `done` with `message`
     (under 800 characters) and follow-ups titled with measured seconds (forwards: his 14-30 ms a
     forward ahead at equal 73,728 rows = 0.08-0.18 s a clip; arms on our tip only: bucketed as served,
     MINIMAX_H3_DYNAMIC_LENGTH=1, softmax shift off; picture check before any default).

## Run 6433 (2026-12-09, 18:28-18:55 EST): job 4 read, table final, hand-off done
- Job 4 (t1672-j4, yyz2-d30u08, 18:20:45-18:26:05 EST, 320 s, rc 0, his tree first): 6 timed clips a tree. 1-minute load at
  each tree's start -> end: his 4.80 -> 5.01, ours 4.92 -> 5.58 (clip-row means his 4.60, ours 6.20: within the rule's 5).
- n4, ours / his: whole clip 14.122 / 14.468 s; six forwards 12.349 / 12.249 s (+0.099 s, 16.6 ms a forward, his ahead);
  text encode 0.202 / 0.159; set-up 0.115 / 0.205; audio decode 0.057 / 0.433; video decode 1.383 / 1.405.
- Verdict: by the rule's letter no stage is ruled (n2 and n3 fail its load test; one repetition passes it). In the one
  repetition the rule's load test accepts, his code is ahead by more than 0.05 s a clip only in the six forwards together.
- Table: /home/smarton/fasth3/private/flash/timings/GAP-1672-d30u08.txt (320 lines; sections 1-6 by table1672.py, section 7
  is READ-1672.txt appended; rerunning table1672.py overwrites the file, so append READ-1672.txt again after it).
- Correction in the read: the softmax shift of task 1652 is not on our tip; it is an unlanded saving, not a cause.
- Kept on the lane for the profile task (coordinator's order of 18:21 EST): /mnt/raid/smarton/fasth3-d30u08/t1672/
  with tree-4bf18ea1f153 (his tree), main-87a83b29395d (his prebuilt main), jit/ (his kernel cache), dit/ (links to the
  lane's weight leaves), in/ (the two drivers); and /mnt/raid/smarton/fasth3-d30u08/tree-f45ee407c95d (ours).
  Ledger #8768 stays open, ends 2026-12-16 18:31 EST. Nothing of this task runs on the box; chain1672e ended rc 0.
- No fifth job. A second quiet repetition with ours first (about 330 s) would let the rule rule; only on the coordinator's word.
