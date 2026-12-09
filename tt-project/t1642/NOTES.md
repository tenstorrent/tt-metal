# Task 1642 notes (Flash 15 s first keyframe: 1c against the author's own clip)

State on 2026-12-09 07:35 EST. Run folder of the first run: tt-project/state/runs/6241.

## Done
- RULE-1c-vs-author.txt (commit e529d1388b6a, sha256 in the .sha256 file beside it). Never rewrite it.
- RULE-camera.txt (commit 758992d8b884): camera read, sign shift in px per seed, author / 1a / 1c, reading only
  (coordinator update of 07:16 EST; measure = task 1623's sign-shift script, copied unchanged into this folder).
- stage1642.sh ran clean (rc 0): a built tt-metal main 87a83b29395d is back on the project host at
  /home/smarton/fasth3/data/t1642/main-87a83b29395d (git worktree of the root repo + task 1452's bundle + sfpi 8.4.0;
  nothing compiled). The tree of tasks 1419/1445/1473 (tt-project/worktrees/t1419-main) had been swept.
- Inputs of the author's rig on the project host, all present: /home/smarton/fasth3/data/t1445/tree-4bf18ea1f153
  (python tree of pshah/hyperflow-flash at 4bf18ea1f153), t1445/jit-a (kernel cache, 3.7 G), t1445/dit_cache-a
  (his converted transformer leaf), t1445/cases.json and frames/, /home/smarton/fasth3/data/flash/fl2va_bf16.
- Same request: the ex4 scene's prompt, chars and sha256 are equal in tt-project/t1526/cases1526.json (task 1573)
  and t1445/cases.json; the start picture has the same sha256.

## Box
The project host (blx04) through its broker. True reason (the spec's "built only on the project host" is outdated,
the build was swept): the author's tree copy, his converted transformer leaf and kernel cache exist only there; the
main build was restaged there in minutes; a lane would need several 570 s jobs only to convert the transformer.

## Arms and data
- 1c = flashon-f1c-r2, 1a = flashoff-f1a-r2: /home/smarton/fasth3/data/t1573/lane-yyz2-c21u08/out/<label>/
- author = label flasha-r1: /home/smarton/fasth3/data/t1642/out/flasha-r1/ (to be rendered)
- cell ex4s-n362-f6-a, seeds 44 42 43. 1c seed 44 noise sha256 video 90d32643..., audio f8dff8c3...

## Author render (launched 07:27 EST 12-09, run 6241)
- Scripts committed (9e1457086812): runa1642.sh, drive_flash1642.py, chain1642.sh, blx04-submit.sh, stage1642.sh.
  CPU check, collect-only, killscan and device-lint all passed. Change ledger entry 8595 (blx04) covers
  /home/smarton/fasth3/data/t1642 (the restaged worktree + kernel cache copy); close it with
  `ttp machines change close 8595` after its undo, once the author's clips are valid and no more job is needed.
- Launch (project root): `PLAN=wex4s-n362-f6-a-s44,ex4s-n362-f6-a-s44,ex4s-n362-f6-a-s42,ex4s-n362-f6-a-s43;
  ttp detach --idle-ok "waits on the blx04 broker" chain1642 -- bash tt-project/t1642/chain1642.sh a1 flasha-r1 $PLAN 4`
- First job: blx04 broker job 466 (a1.1). Chain log and state: /home/smarton/fasth3/data/t1642/chain/a1.log, a1.state.
  End of the chain: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6241/chain1642.rc`
  (rc 0 = three clips kept; 1 = 4 jobs all out of time; 6 = job failed; 12 no job; 13 input check; 99 device fault).
  Job log: /var/log/tt-device-broker/*_<id>.log; run log: /home/smarton/fasth3/data/t1642/out/flasha-r1/batch/run.log.
- Clips land in /home/smarton/fasth3/data/t1642/out/flasha-r1/flasha-r1-ex4s-n362-f6-a-s<seed>.{mp4,json,rows.npy},
  frames/<name>.yuv, frames/<name>.audio.npy. A chain that ended 1 or 7-like can be started again the same way with a
  new name (a2): kept clips are not redone.
- Notes sent: launch note with the corrected blx04 reason; obligation o569 progress recorded.

## Camera read so far (commit 96cedad7e115; measure1642.sh, sway-*.txt, xc-*.txt in this folder)
- 1a (flashoff-f1a-r2): seed 44 sway max 310 px (at 1s/4s/9s: (0,0), (-21,-8), (59,0); largest 4-frame step 494 px),
  xc max 324 px; seed 42 sway 2 px, xc 3 px; seed 43 0 px both.
- 1c (flashon-f1c-r2): seed 44 sway max 301 px (at 1s/4s/9s: (0,0), (-20,-7), (-293,0); largest step 495 px), xc max
  325 px; seed 42 4 px both; seed 43 0 px both.
- Seed 44: a 494 px step in 4 frames is no camera move; the peak jumps after about 4 s (both measures agree on about
  22 px of slide up to there). Read stills there (camera move, cut or repaint) and say in the table that 300+ px is
  not a slide length. Author's clips: `tt-project/harness/bin/fasth3-cpu bash tt-project/t1642/measure1642.sh
  flasha-r1=/home/smarton/fasth3/data/t1642/out` once they exist.

## Rows route (decided 07:35 EST)
- qual1573.sh has blx04 paths built in; task 1573 ran it there through fasth3-cpu (lanepost1573c.sh), 7 minutes per
  pair at 4 threads, nice 19. The author's clips and the copies of 1a/1c are on the project host. So: the same script
  on the same host through fasth3-cpu (a metric and encode batch, one process at a time), so the rows are like for
  like with task 1573's table. Per-clip measures of 1a/1c (pairs-1573/m) are reused through a reflink copy.
- post1642.sh (this folder) does it detached after the chain: see its head.

## Next step (exact), for the wake after the chain ends
1. Read a1.log's last lines; if the chain failed, quote the job log's last 20 lines and first error line.
2. Valid base: each author clip json's noise_sha256 equals 1c's of the same seed (1c seed 44: video 90d32643...,
   audio f8dff8c3...), frames_shape [362, 1152, 1344], same prompt.
3. Same take per seed BEFORE rows: stills at frames 0, 120, 240, last of author / 1c, and frames PCC of 1c vs author
   >= 0.70 (RULE-1c-vs-author.txt).
4. Rows: tt-project/t1573/qual1573.sh <ARM> <BASE> with T1526_ROOT = a root whose out/ holds flasha-r1,
   flashon-f1c-r2 and flashoff-f1a-r2 (links): ARM flashon-f1c-r2 / BASE flasha-r1, then ARM flashoff-f1a-r2 /
   BASE flasha-r1. CPU on yyz2-c31u02 as task 1624 did (tt-project/t1624/cpu1624.sh, cpu/job1624.sh, cpu/cpu19;
   change-ledger entry opened and closed), never on blx04 beyond fasth3-cpu.
5. VBench of the three author clips: `ttp detach --idle-ok "waits on the scoring host" vb1642 --
   tt-project/harness/bin/fasth3-score --list <file>` (1a/1c scores:
   /home/smarton/fasth3/data/t1573/lane-yyz2-c21u08/out/post-1573/VBENCH-1573.txt).
6. Pairs (author left / 1c right; 1a left / 1c right; per seed; difference video below each colour video; about
   1280 px wide; labelled; one encode) + TABLE.txt in /home/smarton/fasth3/private/flash/kf15-1c-vs-author/.
7. Camera read: task 1623's sign-shift script copied unchanged into this folder; rows author / 1a / 1c per seed;
   `ttp note "ROWS camera: ..."`; say plainly whether the author's branch holds the camera where ours slides.
8. `ttp note "FIRST: ..."` per line; stills and 2x crops (sign, leaves, fur) read; hand-off with background:,
   verdict:, gap:, conclusion: lines, cells, no_push, the corrected blx04 reason; `ttp obligation receipt o569`.
