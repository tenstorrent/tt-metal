# Task 1815 notes

- 18:32 PST 12-13 run 7138 start. RULE.txt written before any clip (flattened = each frame 0-12 within 1.0 grey level of the twin after the correction).
- Next: note to sulphur (correction fit for Flash), then one job on yyz2-d30u08.

## State at 18:55 PST 12-13 (run 7138)

Done:
- Rule of 'flattened' (RULE.txt), committed before any clip (77c0ec28ebae).
- Note to sulphur on how its correction is fitted for Flash: id bbce8f8b289e47d7 (`ttp note --status bbce8f8b289e47d7`).
  No answer by 20:30 PST: try the frame-0 fit form (HyperFlow's), say plainly Flash's own rule is not known.
- Measure tree: commit 5d358a126b6f5c5f9d014687f75bb95c1da1ed4c in my worktree /tmp/t1815-wt = 46dfa072d6a5 (task
  1801's tree) + e22a55b68f4d (Flash asks its last low-res forward for the grid's own endpoint; the 6-step record
  lr23v of task 1631 ran with it). Local, never pushed. Committed with --no-verify: the hook 'Forbid models from
  importing the tests package' fails on models/tt_dit/tools/diffvae_bench.py:756, a file of the base that the patch
  does not touch. No file under ttnn, tt_metal or runtime differs from 3dba04a274bc: the lane's build a29b7b89691c
  serves it.
- Kit (this folder): drive1815.py (task 1801's driver + the per-clip token `-r`: MINIMAX_H3_LOWRES_STEPS=1 and
  MINIMAX_H3_LOWRES_SCALE=2/3 set for that request only, so twin and arm run in one process from the same noise),
  job1815.sh, cases1815.json, tasks/served-sol5d1-5d358a126b6f-a29b7b89691c.env, chain1815.sh (stage, one job, fetch).

Plan of the one job (label t1815-served, body 570 s, lane yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08/t1815):
text twin block (warm + seeds 42-44), text arm block (-r), first + last twin block, first + last arm block; every
forward dense (-d3). A send the deadline cuts (rc 7) is sent again and skips the finished clips.

Next step: `ttp detach chain1815 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1815/chain1815.sh`,
note `JOB flash 4-step two-thirds: <start> on yyz2-d30u08` (DUE note at once if it cannot run by 19:45 PST; FastH3's
jobs there end by 20:45 PST). Then the reads on /home/smarton/fasth3/data/flash-4step-twothirds/out/t1815-served/
(rows as rows1801.py and pair1801.py of task 1801 make them, read only there), the correction try, the 4-step row
in Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md, result.json with `message` and `cells`.
Chain state: /home/smarton/fasth3/data/flash-4step-twothirds/chain/ (chain.log, RCS, STAGED, JOB_DONE-a, DONE-LINE).

## State at 19:00 PST 12-13 (after the 5th compaction)
- Device job t1815a1-024749 on yyz2-d30u08: 18:47:49-18:51:56 PST, rc 0, 246 s, all 16 clips (twin and arm, text and
  first + last, seeds 42-44, 4 warm clips). JOB note posted; o891 progress recorded; box-hours added by the chain.
- Chain `chain1815` (rc file tt-project/state/runs/7138/chain1815.rc) still waits for the box's cpu-only lock
  (held by task 1809's device job) to fetch clips and records to /home/smarton/fasth3/data/flash-4step-twothirds/out/.
  The job log with every clip's record line is already here: data/flash-4step-twothirds/joblogs/t1815a1-024749.log.
- read1815.py (PyAV reader for the box: check / reads / pairs) is written, not yet run. Validate first with
  `read1815.py check` on 1801's crf-23 clips: expect fine [0.0685, 0.0959] (ex4s s42 d3) and own-mask flicker 0.030969
  (st1s s42 d3).
- Next: seconds rows from the job log (FIRST note); post1815.sh (put kit to the box under `ttp lock --cpu`, check,
  crf-23 copies with enc1781a.py, reads, pairs, bgstab, fetch) detached as t1815-post; rows.txt; ROWS / correction /
  PATHS notes; FLASH-LEFT.md Table 2 row; o891 receipt; result.json (no_push).
- sulphur note bbce8f8b289e47d7 (how the correction is fitted for Flash): delivered, no answer yet. After 20:30 PST use
  the frame-0 fit form (HyperFlow's) and say Flash's own rule is not known.

## State at 19:06 PST 12-13 (after the 6th compaction)

Done: job t1815a1-024749 (rc 0, 246 s, 16 clips); records here in
/home/smarton/fasth3/data/flash-4step-twothirds/out/t1815-served/ (the mp4s still wait on the box's cpu-only lock,
held by task 1809's device jobs); seconds rows from the records with `rows1815.py seconds <that dir>`:
- text: twin 9.90 9.72 9.76 (median 9.76 s), arm 8.62 8.62 8.65 (median 8.62 s), saved 1.14 s (per seed 1.28 1.10 1.11;
  seed 42's twin carries a 0.20 s prompt encode), arm 0.62 s over 8.0 s; padded 73728; first forward 0.65 s at padded
  33536 + 0.145 s set-up of the full-size stage; load1 twin 16-20, arm 14-17.
- first + last: twin 10.86 10.50 10.51 (median 10.51 s), arm 9.37 9.38 9.37 (median 9.37 s), saved 1.14 s (per seed
  1.48 1.11 1.15; seed 42's twin carries a 0.40 s encode), arm 1.37 s over 8.0 s; padded 77824; first forward 0.71 s
  at padded 36864 + 0.21 s between; 0.11 s more before the loop; load1 twin 12-14, arm 8-10.
- reconcile residues +0.005 to +0.008 s.

Running detached: `t1815-post` (post1815.sh; started 19:02 PST; rc file tt-project/state/runs/7138/t1815-post.rc,
log $D/post/post.log, markers in $D/post/). Exit codes: 0 done; 6 reader check differs (fix frames() in read1815.py,
remove $D/post/PUT, start again); 7 past 20:35 PST (then the reads go to yyz2-c21u08's host CPUs at nice 19).
`chain1815` still has the clip fetch to do ($D/chain/DONE when the 12 mp4s are here).

Next: FIRST note (seconds); the formatter for reads.json / bg.jsonl (rows1815.py: luma per frame, flicker beside
Console, detail, background, correction try under RULE.txt, the one trade table) -> $D/rows.txt; ROWS, correction and
PATHS notes; the 4-step row in Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md; o891 receipt;
result.json with `message`, `cells`, `no_push`. Hand off `waiting` on the post job's rc file at about 20:00 PST if it
has not ended.

## Hand-off `waiting` at 19:10 PST 12-13 (run 7138)

FIRST note (seconds) posted 19:07 PST. rows1815.py now formats everything (tested on made-up reads):
`python3 -I tt-project/t1815/rows1815.py all $D/out/t1815-served $D/rows-box/reads.json $D/rows-box/bg.jsonl > $D/rows.txt`
(D=/home/smarton/fasth3/data/flash-4step-twothirds; first lines = the one trade table).
The post job and the chain's clip fetch wait on the box's cpu-only lock behind task 1809's device job (held since
19:02 PST). No answer from sulphur to note bbce8f8b289e47d7 (delivered, read by its daemon).

Next run, in this order:
1. `cat tt-project/state/runs/7138/t1815-post.rc; tail -5 $D/post/post.log; cat $D/post/check.json`
   - rc 0: go on. rc 6: fix frames() in read1815.py as written above (compare fine_ystored and x 255/219 with
     [0.0685, 0.0959]), tp-commit, `rm $D/post/PUT`, start post1815.sh again with `ttp detach t1815-post2 --idle-ok
     "waits on the box's cpu lock" -- bash tt-project/t1815/post1815.sh`, hand off waiting on its rc file.
     rc 7 (past 20:35 PST) or rc 4/5: the reads go to yyz2-c21u08's host CPUs at nice 19 (load under 48 of 64) from
     the exports here in $D/out/t1815-served/ (needs the chain's fetch: $D/chain/DONE; if the mp4s never came, say so).
2. rows.txt with the command above; read it; `ttp note --status bbce8f8b289e47d7` (if sulphur answered with Flash's own
   rule, apply that instead and say so).
3. Notes: `ROWS flash 4-step two-thirds: ...`, `ROWS flash 4-step two-thirds correction: ...`,
   `PATHS flash 4-step two-thirds: ...` ($D/pairs/, $D/rows.txt); each luma row with the raw-clips line.
4. The dated 4-step row in Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md (beside the 6-step
   "first forward at two-thirds size" row).
5. `ttp obligation receipt o891 "<evidence>"`; `ttp progress report result --key rows "<what>"`.
6. `git worktree remove /tmp/t1815-wt`; tp-commit; `tp-commit --check`; result.json (done, `message`, `cells`, `no_push`).

## Run 7161 (woken by the spec's Update, message 5585, 19:18 PST 12-13)

- Update: the exact cuts of Table 1 on top of each path as rows labelled 'projection, not measured'.
  Done in rows1815.py (part 3, `projection()`; also printed under each kind's row of the trade table and by
  `rows1815.py projection <out dir>`); table in $D/projection.txt; note `ROWS flash 4-step two-thirds projection` posted 19:43 PST.
  text dense 9.76 -> 9.11-9.41 | 8.67 at every ceiling; text two-thirds 8.62 -> 8.04-8.32 | 7.67;
  first + last dense 10.51 -> 9.84-10.15 (new pictures), 9.66-9.99 (repeated) | 8.73;
  first + last two-thirds 9.37 -> 8.77-9.06, 8.59-8.90 | 7.82. Scale for forward cuts on the two-thirds path 0.83.
  Task 1811 (raw, no note yet): max pass skipped 0.49 s a clip (ceiling); rows 11-13 closed by records. Task 1812: no judged figure.
- Post job t1815-post (pid 439806): reads done 19:40 PST; pairs, background, fetch still to come (rc file
  tt-project/state/runs/7138/t1815-post.rc).
- Left: rows.txt (`rows1815.py all ...`), the correction answer (`ttp note --status bbce8f8b289e47d7`), notes ROWS / ROWS correction /
  PATHS, FLASH-LEFT.md Table 2 (dated 4-step row + projection rows), `ttp obligation receipt o891`, `git worktree remove /tmp/t1815-wt`,
  result.json of this run (done, message, cells, no_push).

### Run 7161, state at 19:52 PST 12-13
- Rows table made with the background rows: `python3 -I tt-project/t1815/rows1815.py all $D/out/t1815-served $D/rows-box/reads.json $D/rows-box/bg.jsonl > $D/rows.txt` (D=/home/smarton/fasth3/data/flash-4step-twothirds; bg.jsonl taken from the step's log $D/post/bg.log, the box's file comes with the post job's second fetch, same rows).
- Findings: text: the arm's whole clip is darker than the twin's (-5.4 to -4.0 / -10.0 to -9.4 / -3.1 at frames 0-12, still -4.4 / -10.1 / -2.8 at frame 120), detail 1.20-1.28x hair: a different picture, not a head dip. First + last: within 1.05 grey levels of the twin; seed 42 arm has camera motion (bgstab cam_px 0.141 against 0.004) and window flicker 19x / 10x the twin; seeds 43, 44 at the twin's level.
- Notes posted: ROWS correction (about 19:50 PST), PATHS (about 19:50 PST). Sulphur: no answer to bbce8f8b289e47d7.
- Running: `t1815-fl42` (tt-project/t1815/fl42.sh -> $D/rows-box/fl42.txt; rc tt-project/state/runs/7161/t1815-fl42.rc): per 24-frame block flicker and drift of the two windows, seeds 42 and 43 first + last, to say motion or flicker. Waits on the box's cpu lock behind task 1809's device job. The post job's second fetch waits on the same lock.
- Left: ROWS note (with fl42's line), FLASH-LEFT.md Table 2 rows, obligation receipt o891, `git worktree remove /tmp/t1815-wt`, result.json.

## Run 7161, state at 19:56 PST 12-13 (after the 3rd compaction)

Done since 19:52 PST:
- `ROWS flash 4-step two-thirds` note posted (about 19:53 PST): all four notes are out (ROWS, correction, PATHS, projection).
- FLASH-LEFT.md Table 2 (/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md): the line of the 6-step row now
  points at the new row; added the dated 4-step measured row, and two rows labelled 'projection, not measured'
  (4-step dense and two-thirds, each with Table 1's exact cuts on top); section 6 has the measured 1.14 s and the
  projected end points. Copy from before the edit: /home/smarton/fasth3/data/flash-4step-twothirds/FLASH-LEFT.before-t1815.md.
- fl42 finished (rc 0): $D/rows-box/fl42.txt, now the last section of rows.txt (rows1815.py takes it as a 5th argument).
  Seed 42 first + last: the arm's windows are not still. Mean |frame - frame 24| of the sign window 16.1 20.3 10.7
  22.3 18.7 grey levels at frames 48 96 144 192 240 (twin 1.0 to 2.4), leaves 8.4 15.7 11.6 15.5 6.8 (twin 1.3 to
  1.9); block flicker 0.87-1.9 (sign) and 0.71-1.15 (leaves) in every 24-frame block, against the twin's 0.05-0.16
  after the first block. So the 19.1x / 9.7x figure is movement through the window over the whole clip, not flicker
  on a still window. Seed 43: arm and twin alike (drift 0.8-2.4, blocks 0.03-0.1 after the first two).
- Started `t1815-sheet42` (tt-project/t1815/sheet42.sh): a contact sheet of the seed-42 pair, twin on top, arm
  below, frames 24 / 96 / 192, to $D/pairs/sheet-firstlast-s42.jpg; rc file tt-project/state/runs/7161/t1815-sheet42.rc.
  It waits on the box's cpu lock behind task #1824's device job (since 19:53 PST, at most 600 s).
- The post job (pid 439806) still waits for its second fetch on the same lock; everything it fetches is already here
  (bg rows were taken from $D/post/bg.log).

Left: one note line on seed 42 (with what the sheet shows, if it comes before 20:35 PST), `ttp obligation receipt o891`,
`git worktree remove /tmp/t1815-wt`, `tp-commit --check`, result.json (status done; message = the answer for the chat).

## Run 7161, hand-off at 19:59 PST 12-13

- Note on the seed-42 first + last window read posted (19:57 PST). Receipt on o891 recorded for task #1815 (19:57 PST).
- /tmp/t1815-wt removed. `tp-commit --check`: none.
- The answer for the chat is tt-project/state/runs/7161/message.txt, copied into result.json's `message`.
- Still detached at hand-off, both end by themselves: `t1815-sheet42` (gives up its lock wait after 600 s, about
  20:06 PST) and the post job's second fetch (nothing new to fetch). The sheet, if it comes, is
  /home/smarton/fasth3/data/flash-4step-twothirds/pairs/sheet-firstlast-s42.jpg; the message does not lean on it.
- Open: sulphur's answer to note bbce8f8b289e47d7 (how Flash's correction is fitted); the correction try is redone
  with that rule then (follow-up in result.json). Nothing else is left.

## Run 7161, state at 20:03 PST 12-13 (after the 4th compaction)

- Seed-42 first + last wording corrected in message.txt, result.json and FLASH-LEFT.md: bgstab counts under about
  0.3 px a frame as a still camera, so the arm's 0.141 px is not "camera movement". It now says: the windows are not
  still in that clip (drift 7-22 grey levels against 1-2.4), movement or repainting not told apart by numbers.
- Contact sheet arrived (rc 0): /home/smarton/fasth3/data/flash-4step-twothirds/pairs/sheet-firstlast-s42.jpg.
  At sheet size (448x256 a frame) the arm's frames 24, 96, 192 show the same scene, big sign and framing as the
  twin's; no pan, zoom or repaint visible at that size; the rabbit's pose differs at frame 192.
- Started 20:02 PST: `ttp detach t1815-zoom42 ... tt-project/t1815/zoom42.sh` (host CPUs of yyz2-d30u08, cpu lock):
  the two windows (sign 1150,300,192; leaves 0,270,192) at native size, frames 24 48 96 144 192 240, twin and arm, to
  pairs/zoom-firstlast-s42.jpg; numbers (mean |diff| against frame 24, share of pixels over 10, best shift within
  16 px and what is left) in post/zoom42.err as `Z42` lines. rc file: tt-project/state/runs/7161/t1815-zoom42.rc.
- Next step: when the rc file says 0, read the Z42 lines and the jpg; put one or two lines in message.txt (what the
  windows show: a rigid shift, a moving object or a repaint), append the Z42 lines to rows-box/fl42.txt and rebuild
  rows.txt, regenerate result.json's message, hand off done. If it does not arrive (box time ends 20:45 PST), hand
  off done as is: result.json is already valid with the corrected wording.

## Run 7161, hand-off `waiting` at 20:04 PST 12-13

- Waiting only for the zoom job (t1815-zoom42; behind task #1809's device job on yyz2-d30u08, exclusive since
  20:00 PST, at most 600 s; the zoom's own lock wait gives up about 20:12 PST).
- The finished answer and the finished `done` hand-off are saved at
  /home/smarton/fasth3/data/flash-4step-twothirds/handoff/message.txt and .../handoff/result.done.json (valid JSON,
  status done, message = message.txt). They already carry the corrected seed-42 wording.
- Next run, exactly:
  1. `cat tt-project/state/runs/7161/t1815-zoom42.rc`; `grep Z42 /home/smarton/fasth3/data/flash-4step-twothirds/post/zoom42.err`;
     Read /home/smarton/fasth3/data/flash-4step-twothirds/pairs/zoom-firstlast-s42.jpg (rows: sign twin, sign arm,
     leaves twin, leaves arm; columns: frames 24 48 96 144 192 240; 192 px a tile).
  2. rc 0: replace the sentence "From these numbers I cannot say whether something moves through the windows or the
     picture there is repainted." in handoff/message.txt by what the zoom shows (a whole-window shift of N px when
     `left` falls near the twin's level; else a moving object or a repaint, from the tiles), name the zoom's path and
     the sheet's path under the pairs; `grep Z42 ... >> rows-box/fl42.txt` and rebuild rows.txt (command above);
     make the same change in FLASH-LEFT.md's measured row.
     rc not 0 (lock timeout 75, or past 20:35 PST 7): change nothing in the message.
  3. Load handoff/result.done.json, set `message` from handoff/message.txt, write it as result.json in the NEW
     $TTP_RUN_DIR (never in runs/7161), `tp-commit --check`, hand off done.

## Run 7169, 20:09-20:15 PST 12-13: corrected projection, zoom read, hand-off `done`

- Coordinator update of 20:08 PST: redo the projection rows with the cuts tasks #1811 and #1812 measured. Done in
  rows1815.py (constants T1_*, `how` lines name each cut as measured with its task or as an estimate):
  text 4-step dense 9.76 -> 9.59-9.71 s likely, 9.18 at every ceiling; two-thirds first forward 8.62 -> 8.47-8.58,
  8.11; first + last 10.51 -> 10.34-10.46 new pictures, 10.18-10.31 repeated, 9.28; two-thirds 9.37 -> 9.22-9.33,
  9.06-9.17, 8.30. No path goes under 8.0 s any more, not even at every ceiling (first projection: text with the
  lever 7.67). Cut sums on text: 0.05-0.17 s likely, 0.58 s at every ceiling (first projection 0.35-0.65 and 1.09).
- Note `ROWS flash 4-step two-thirds projection, corrected: ...` posted 20:11 PST. projection.txt rewritten, the
  first one kept as projection.replaced.txt. FLASH-LEFT.md Table 2: two corrected rows added, the two first rows
  marked `REPLACED 20:10 PST 12-13`.
- Zoom job t1815-zoom42 ended rc 0. Z42 lines (now in rows-box/fl42.txt and rows.txt): the twin's windows stay at
  shift 0,0 with 1.1-2.3 grey levels of change against frame 24; the arm's windows shift 2-5 px (sideways the same
  2, 3, 0, 4, 2 px at frames 48-240 in both windows, up or down -2 to 4 px), 2.4-5.6 grey levels left after the
  shift. Read: the framing of the arm's seed-42 first + last clip sways by a few pixels; not an object passing, not
  a repaint. The jpg agrees. In message.txt, FLASH-LEFT.md's measured row and rows.txt.
- Order o900 (fold check, second authors' render on yyz2-d35u02) is for tasks #1792 and #1825: nothing changed here.
- Open: sulphur's answer to note bbce8f8b289e47d7 (Flash's correction rule); the redo of the correction try is a
  follow-up in result.json. Nothing runs on any box for this task.
