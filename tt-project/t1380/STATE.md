# t1380 STATE (read only this on a wake; never open NOTES.md, tables, logs or JSON whole; no Read tool on them)
Updated 22:11 PST 12-05 (run 5012; the 22:05 PST update: read the scoring state, post `RATE:`, hand off waiting on t1380post2).
BT=/home/smarton/fasth3/private/blur-textonly  OUT=/home/smarton/fasth3/data/t1380/out  D=tt-project/t1380
Host clock is UTC: every time for people from `TZ=America/Los_Angeles date '+%H:%M PST'`.
## Done (all checked; figures in $BT/ANSWER.txt, sha256 f3369e22... in $BT/ANSWER.sha256)
- Job 127 (t10: 8 small + 3 full LCM): fur line 1 MISSES (+0.12/+0.18/-0.02), lines 2-5 hold; M1(a) dynamic_degree tree 0/0/0,
  text 0/0/0 (holds, at floor); M1(b) AI look 3 of 3; M2 whole f120/f239 tree 0.742/0.367, text 0.875/0.835. $BT/t10/TABLE.txt
  has the dynamic column (table1380.py). Notes: `ROWS motion`, `ROWS pairs`.
- Job 158 shapes (st31 = stream 3 small + 1 full Euler, st4 = stream as served 4 Euler, ero4 = start picture 4 small + 3 full
  LCM): $BT/<shape>/TABLE.txt, LOOK.txt (AI look, stills only), pairs in $BT/t10/pairs/<shape>/. M3 HOLDS on all three; no
  +0.3 fur gain on any; text-only keeps the background on ero4 (kept_min 0.816 against 0.348; tree REPAINTED 3 of 3) and changes
  nothing on streams; seconds text/tree st31 6.63/6.92, st4 9.56/9.84 (8.0 s target: over by 1.6/1.8), ero4 11.57/11.87.
  Notes: `ROWS st31`, `ROWS st4`, `ROWS ero4` (coordinator). ANSWER.txt: IN SHORT point 6 + section FURTHER SHAPES.
- sulphur, replies to its note 225e7f3275c94fe1: f2c12cf589d78df9 (8+3 motion rows), 65cfedb9488dd979 (st31),
  d54bfdd0f21216f7 (st4), eb19295978b4c5cf (ero4). Each shape reply promised its dynamic_degree row in one more reply; the
  8+3 reply said TT Console's three clips are scored as a floor check. Mystic rows are task 1386's, not mine.
- Request key (task 1385, landed): MINIMAX_H3_PROMPT_KEYFRAMES=0 in the worker's environment, ltx-rt commit
  https://github.com/tenstorrent/tt-metal/commit/3170ed33b257 . My text-only clips used the driver's own request of that form.
- `ttp obligation progress o496/o497` sent 20:29 PST (next by 22:29 PST). Mystic pair moved to task 1386; job 156 unmeasured.
## Running (take over, relaunch nothing blind; never signal a scoring process)
- `t1380b` (run 4981; its child post1380b.sh runs `fasth3-score --list $BT/shapes-dd.txt`): dynamic_degree of the 18 shape clips
  -> $BT/{st31,st4,ero4}/vb/*.dd.log. 22:09 PST: st31 1/6, st4 0/6, ero4 0/6; TT Console's 3 clips scored (dd 1/0/0).
  First exabox job 259280 (24 min asked) ended rc=75 after 23:25 with 1 of 18; the list's ONE retry is job 259306
  (bh-glx-110-a08u14, 30 min limit, since 21:44:19 PST, ends by 22:14 PST; scores land about 4 min later); st31 tree s43 is on a
  blx04 place. A dd clip takes about 1390 s on exabox (2-3 clips a job), over 1580 s on blx04. `RATE:` note sent 22:10 PST.
- If the retry leaves clips out, the list ends and t1380post2 exits 3: relaunch only as the line under `Per-shape` says (the
  driver's first job asks 24 min, too short for dd: expect its rc=75 and the 30 min retry, about 55 min in all; no other route).
## Per-shape motion rows (the 21:20 PST update; nothing else until the last shape is posted)
- Detached `t1380post2` (run 5008, $D/postwait1380.sh; log tt-project/state/runs/5008/t1380post2.log, `tail -c 1500`) posts each
  shape the minute its 6 scores are in, model-free. Ends 0 = all three posted, 5 = a rule line misses (not sent: word that note
  by hand), 6 = note too long, 4 = ttp failed, 3 = the list ended and a shape lacks scores, 7 = its 3 h deadline.
- Per shape: sulphur reply to 225e7f3275c94fe1, then `ROWS motion <shape>` and `ROWS sulphur-note <shape>`; markers
  $BT/<shape>/{sulphur-note,motion-note,sulphur-note-row}.posted. Print only: python3 -I $D/motionpost1380.py <shape>.
- List ended and a shape lacks scores: only `ttp detach t1380c --idle-ok "waits on exabox Slurm jobs" --
  tt-project/harness/bin/fasth3-score --list $BT/shapes-dd.txt` (scored clips are skipped); then bash $D/motionpost1380.sh.
## Next (after the last shape is posted; details of each item: `git log -p -1 -- tt-project/t1380/STATE.md` shows the old text)
1. `ROWS motion console` (dd 1/0/0: the score is not at its floor for every clip of this scene); `python_env/bin/python -I
   $D/table1380.py $BT/t10 > $BT/t10/TABLE.txt.tmp && mv` it over TABLE.txt (the shape tables are refreshed by the post).
2. $BT/ANSWER.txt: replace the row `dynamic degree (VBench)  scoring at 20:30 PST ...` in FURTHER SHAPES (dated addition),
   add TT Console's dd to MOTION; sha256sum -> ANSWER.sha256. M3 has no dd line: dd is reported beside it.
3. $D/message-draft.md (75 lines; edit by sed/python, never open whole): add job 158, motion (M1/M2), the three shapes
   (rows, head drop, seconds, TT Console's row 2.39/2.45/2.31); replace MINIMAX_H3_PROMPT_PICTURE by the key and commit
   above; fill @@VBENCH@@ (line 51) and @@SPEND@@ (line 75: tasks 1315/1339/1342/1345/1380).
4. `ttp obligation receipt o496 "<evidence>"` and o497; hand-off `done`: message = the draft, the spec's 13 cells
   (mystic-pair = moved to task 1386), no_push, exabox jobs (grep t1380 tt-project/exabox/JOBS.md | tail), followups
   (more scenes before the key becomes default; matmul switches one at a time on chest fur), tp-commit --check.
