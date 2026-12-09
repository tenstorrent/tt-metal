# t1622 notes (Flash first + last rungs at 1536x672 and 768x1344, seed-44 on-against-off pairs)

## State, run 6121 (2026-12-09, 03:30 EST)

Done:
- Pictures fitted (fit1622.py): /home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z{1536x672,768x1344}.png, FIT.json beside them.
- Rule file, before any clip: /home/smarton/fasth3/private/flash/RULE-add-1622.txt (sha256 bd7bb992...), copy here (commit 3f5864e6bc05).
  Never rewrite it: a change is a dated addendum file.

Lane choice (03:30 EST): yyz2-c21u08 (host bh-glx-803-c21u08, folder /mnt/raid/smarton/fasth3-c21u08, lock `yyz2-c21u08`).
It is the only lane with a finished and checked tip build: DONE-build-a29b7b89691c, DONE-check-a29b7b89691c, tree-b3c81d4fdda5.
yyz2-d30u08 had a build-a29b7b89691c folder but no DONE marker and no tree-b3c81d4fdda5 at 03:30 EST; its lock was held by Quad task 15399.

Plan of step 2 (render chain), files all under tt-project/t1622/:
- drive_flash1622.py = t1603/drive_flash1603.py with the picture-size asserts made per plan size (lines 130, 415, 431).
- lane/job1622.sh = the box's bin/job1620.sh (lane/job1620.orig.sh) with names, driver path in/drive_flash1622.py and
  T1205_FRAME/T1205_END = in/frames/ex4-{first,last}-z<size>.png taken from the plan's size.
- lane/t1622-on.env: T1593_TREE=tree-b3c81d4fdda5, T1593_BUILD=build-a29b7b89691c, T1603_CONVERT=1; t1622-off.env adds MINIMAX_H3_AGMM_TABLE_FLOOR=0.
- lanehold1622.sh (one hold: ON then OFF, 570 s), lane1622.sh (chain: four cells in turn, each hold under `ttp lock yyz2-c21u08`, then rsync).
- Plans: w + clip token `ex4s-z<size>-n243-f6-e-s44` (10 s) and `...-n362-...` (15 s). Labels flashon-t1622-<cell> / flashoff-t1622-<cell>.
- Results come back to /home/smarton/fasth3/data/t1622/out/<label>/ (json, mp4, rows, frames/*.yuv, audio).
- Launch: `ttp detach lane1622 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1622/lane1622.sh`; hand off waiting.

Step 3 (measures, on blx04 through fasth3-cpu as task 1488 took them): tools in /home/smarton/chat-run/, t1429/steps1429.py, t1438/pulse1432.py,
private/sharp-chili/crisp.py, t990/bgstab.py; t1488/qual1488.sh lines 35-36, 114-169, 315-341 show the calls and the table rows.
Copies under t1622/tools/ for hard-coded 1344x768 windows; each copy first reproduces the original's numbers on a task-1488 clip.
VBench only through harness/bin/fasth3-score --list (detached). Outputs: /home/smarton/fasth3/private/flash/firstlast-rung-shapes/.

Step 4: table (t1584/SHAPES.txt row style), t1611/table1611.py RENDERED map + rebuild SHAPES-72.txt, ROWS note, one note to sulphur,
`ttp obligation receipt o569`.

## Render chain (started 03:31 EST 12-09, run 6121)

- Files: drive_flash1622.py, lane/job1622.sh, lane/t1622-{on,off}.env, lanehold1622.sh, lane1622.sh (commit e868f4d52811).
- Staged on yyz2-c21u08 (hashes match): in/drive_flash1622.py, bin/job1622.sh, tasks/t1622-{on,off}.env,
  in/frames/ex4-{first,last}-z{1536x672,768x1344}.png. Change ledger entry 8521 (undo = rm of those files and of out/flash*-t1622-*, jobs/t1622-*).
- Detached job `lane1622b` (started from /home/smarton/fasth3/data/t1622/out with --results '*.fetched'):
  log tt-project/state/runs/6121/lane1622b.log, rc file tt-project/state/runs/6121/lane1622b.rc.
  retry_when: tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6121/lane1622b.rc
  Last line `LANE1622 DONE rc=<0 all four fetched | 1 some missing | 2,3,4,6 a job code that would repeat>`.
  A second start resumes: cells with /home/smarton/fasth3/data/t1622/out/<cell>.fetched are skipped, kept arms are skipped on the box.
- Per cell the clip files land in /home/smarton/fasth3/data/t1622/out/flash{on,off}-t1622-<cell>/ (json, mp4, rows.npy, frames/*.yuv, audio, noise).
- First check on each pair when it is back: json `bucket`/`buckets_seen` = 77824 (on) / 82688 (off) at 10 s, 113664 / 120320 at 15 s,
  and equal noise sha256 in both arms (rule A2, VALID ARM). Job seconds and the 1-minute load are in the chain log (`start` lines) and times.json.
- If the c21u08 queue is slow: yyz2-d30u08 has DONE-build-a29b7b89691c, DONE-check-a29b7b89691c and tree-b3c81d4fdda5 since about 03:35 EST
  (lock held by Quad task 15399's landing smoke since 01:13 EST). To use it: job1622.sh needs the other hostname and T, the staging and a
  ledger entry; LANE1622_BOX / LANE1622_DIR switch the hold and chain scripts. A pair never splits over two boxes.
- Obligation o569: progress sent 03:33 EST; next is due within 2 h (the chain reports each fetched cell).

## State at 04:30 EST 12-09 (end of run 6121): two detached jobs run, nothing rendered yet

- Render chain `lane1622b`: still at the yyz2-c21u08 lock at 04:22 EST (3 waiting; holds of FastH3 tasks 1593, 1617, 1612 went first).
- Rule addendum (written before any clip was opened): RULE-add-1622-addendum-2026-12-09.txt (+ .sha256; copy in
  /home/smarton/fasth3/private/flash/). Self-check clip is task 1474's flashld1/flashlb1 pair (task 1488's clips are gone from
  blx04); perframe's A9 BOX gives nan at 768x1344, so the fur rows use tools/perframe1622.py with A5's box.
- Tools (commit 4cd9fc7ede3e): tools/{method,perframe,crisp,crops,pulse,steps,export,first}1622.py, windows1622.json,
  selfcheck1622.sh, SELFCHECK.txt (part 1: 20 PASS, 0 FAIL at 1344x768; synthetic clips of both new canvases ran end to end).
  cadence.py, dark.py, bands.py, bgkept.py, bgstab.py are used as they are (they read the size from the clip).
- qual1622.sh <cell>: validity (rung + noise hash; exit 4 if not valid), first pass, the rows of 1488's table with A5's
  windows, bgkept/bgstab, raw export + difference video, side-by-side (off left, on right), crops, table
  /home/smarton/fasth3/private/flash/firstlast-rung-shapes/QUAL-<cell>.txt. Work files /home/smarton/fasth3/data/t1622/post/<cell>/.
  NOT yet run on real driver output or on a 362-frame cell: read its log first; untested branches are named in the
  hand-off of run 6121 (TOLERATED MISS branch of emit(), n/a branches for pulse and bgstab, QUAL1622_FURROW=a9,
  the file-time fallback of first1622.py when()).
- Post job `post1622` (post1622.sh, started 04:28 EST from /home/smarton/fasth3/data/t1622/post, --results '*.qual'):
  per cell waits for out/<cell>.fetched or the chain's rc file, runs qual1622.sh (log post/<cell>.qual.log, marker
  post/<cell>.qual), then sends the raw exports of measured cells to fasth3-score --list (post/vb1622.list, logs post/vb/,
  post/vb1622.log; exit 75 there = no scoring route, send again later). Last line `POST1622 DONE rc=<0|1>`.
  log tt-project/state/runs/6121/post1622.log, rc file tt-project/state/runs/6121/post1622.rc.
  retry_when: tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6121/post1622.rc

## Exact next step (next wake)

1. tail tt-project/state/runs/6121/lane1622b.log and post1622.log. A cell with no .fetched: read the chain's `hold try` lines
   and the job log on the box (jobs/t1622-*/flash.log: last 20 lines, first error line) before naming a cause; start
   lane1622.sh again the same way (it resumes), then post1622.sh.
2. A cell whose qual1622.sh failed: read post/<cell>.qual.log, fix the script (rename a temp file over it), run it again
   detached (`ttp detach --cores 4 qual1622 -- bash tt-project/t1622/qual1622.sh <cell>`).
3. Look at the pairs yourself (side-by-side, difference videos, crops) before quoting a number; seconds of each arm with
   the 1-minute load from times.json / the job's start line; gap, reconcile and conclusion lines of the spec.
4. Per-shape table in 1584's row style, RENDERED map of tt-project/t1611/table1611.py + rebuild of SHAPES-72.txt, ROWS note,
   one note to sulphur, obligation receipt o569, undo and close change ledger 8521.
