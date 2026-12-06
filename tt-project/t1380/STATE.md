# t1380 STATE (read only this on a wake; never open NOTES.md, tables, logs or JSON whole; no Read tool on them)
Updated 22:27 PST 12-05 (run 5014; the 22:19 PST update: 13 unscored clips resubmitted as three lists, post job restarted).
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
- 22:16 PST: exabox job 259306 (16 clips at once, 30 min) scored 3 and stopped 13 at 1757 s (the three that ended took
  1723-1755 s); t1380post2 ended 3. Scores then: st31 3/6, st4 1/6, ero4 1/6 (all 0.0). Fix: harness commit d8899920
  (fasth3-score-exabox: a dynamic_degree batch asks 30 min at once). Node bh-glx-120-a06u08 is drained: two nodes usable.
- Detached `t1380e` (run 5014, $D/score1380e.sh): one `fasth3-score --exabox --list $BT/<shape>/vb/list-dd3.txt` a shape
  (st31 3 clips, st4 5, ero4 5; logs $BT/<shape>/vb/score-dd3.log, `tail -c 500`), started st31, st4, ero4. Its own log:
  tt-project/state/runs/5014/t1380e.log. A dd clip: about 1390 s with up to 6 at once. Expected: st31 22:50, ero4 23:00,
  st4 23:15 PST. `RATE:` note sent with the job ids.
- Detached `t1380post3` (run 5014, $D/postwait1380.sh with LISTRC=runs/5014/t1380e.rc): posts each shape the minute its 6
  scores are in, model-free (sulphur reply to 225e7f3275c94fe1, `ROWS motion <shape>`, `ROWS sulphur-note <shape>`; markers
  $BT/<shape>/{sulphur-note,motion-note,sulphur-note-row}.posted). Ends 0 = all three posted, 5 = a rule line misses (not
  sent: word that note by hand), 6 = note too long, 4 = ttp failed, 3 = the calls ended and a shape lacks scores, 7 = 3 h.
  Print only: python3 -I $D/motionpost1380.py <shape>.
- If it ends 3: read `tail -c 500` of each score-dd3.log; relaunch only `ttp detach t1380f --idle-ok "waits on exabox Slurm
  jobs" -- bash $D/score1380e.sh` (scored clips are skipped) and the post job with LISTRC on the new rc file.
## Next (after the last shape is posted; details of each item: `git log -p -1 -- tt-project/t1380/STATE.md` shows the old text)
1. (`ROWS motion console` posted 22:23 PST: dd 1/0/0.) `python_env/bin/python -I
   $D/table1380.py $BT/t10 > $BT/t10/TABLE.txt.tmp && mv` it over TABLE.txt (the shape tables are refreshed by the post).
2. $BT/ANSWER.txt: replace the row `dynamic degree (VBench)  scoring at 20:30 PST ...` in FURTHER SHAPES (dated addition),
   add TT Console's dd to MOTION; sha256sum -> ANSWER.sha256. M3 has no dd line: dd is reported beside it.
3. $D/message-draft.md (75 lines; edit by sed/python, never open whole): add job 158, motion (M1/M2), the three shapes
   (rows, head drop, seconds, TT Console's row 2.39/2.45/2.31); replace MINIMAX_H3_PROMPT_PICTURE by the key and commit
   above; fill @@VBENCH@@ (line 51) and @@SPEND@@ (line 75: tasks 1315/1339/1342/1345/1380).
4. `ttp obligation receipt o496 "<evidence>"` and o497; hand-off `done`: message = the draft, the spec's 13 cells
   (mystic-pair = moved to task 1386), no_push, exabox jobs (grep t1380 tt-project/exabox/JOBS.md | tail), followups
   (more scenes before the key becomes default; matmul switches one at a time on chest fur), tp-commit --check.
