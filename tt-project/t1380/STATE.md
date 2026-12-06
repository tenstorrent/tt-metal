# t1380 STATE (read only this on a wake; never open NOTES.md, tables, logs or JSON whole; no Read tool on them)
Updated 20:36 PST 12-05 (run 4992, handed off `waiting` after its 2nd compaction, as the 19:30 PST update orders).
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
- `t1380b` (run 4981): dynamic_degree of the 18 shape clips ($BT/shapes-dd.txt) -> $BT/{st31,st4,ero4}/vb/*.dd.log; marker
  $BT/shapes.dd.done. Check: tt-project/harness/bin/ttp detach --check tt-project/state/runs/4981/t1380b.rc
- `t1380ddttc` (run 4992): TT Console's 3 clips -> $BT/t10/vb/ttc-s4*.dd.log; rc tt-project/state/runs/4992/t1380ddttc.rc
## Next
1. Scores: grep -m1 -o '"dynamic_degree": *[0-9.]*' $BT/{st31,st4,ero4}/vb/*.dd.log $BT/t10/vb/ttc-s4*.dd.log (a log with
   no score: say so, rerun nothing blind). Then `python_env/bin/python -I $D/shape1380.py <shape>` for each shape and
   `python_env/bin/python -I $D/table1380.py $BT/t10 > $BT/t10/TABLE.txt.tmp && mv` it over TABLE.txt.
2. $BT/ANSWER.txt: replace the row `dynamic degree (VBench)  scoring at 20:30 PST ...` in FURTHER SHAPES (dated addition),
   add TT Console's dd to MOTION; sha256sum -> ANSWER.sha256. M3 has no dd line: dd is reported beside it.
3. One reply per shape to sulphur (`ttp note --reply 225e7f3275c94fe1`, ends `[Authored by AI]`): per-seed and mean dd, tree
   against text-only, pass/fail against 'not lower by more than 0.10'; TT Console's floor check in the 8+3 one. One short
   coordinator note with the dd rows per shape (<=900 chars each, never bundle shapes).
4. $D/message-draft.md (75 lines; edit by sed/python, never open whole): intro says jobs 127 and 129 -> add job 158;
   add motion (M1/M2) and the three shapes (rows above, head-drop rows, seconds, TT Console's row 2.39/2.45/2.31);
   'What happens next' item 1 names MINIMAX_H3_PROMPT_PICTURE: replace by the key and commit above (it exists, sulphur
   runs its A/B); fill @@VBENCH@@ (line 51) and @@SPEND@@ (line 75: tasks 1315/1339/1342/1345/1380).
5. `ttp obligation receipt o496 "<evidence>"` and o497; hand-off `done`: message = the draft, cells (13 of the spec;
   mystic-pair = moved to task 1386), no_push, exabox jobs (grep t1380 tt-project/exabox/JOBS.md | tail), followups
   (more scenes before the key becomes default; matmul switches one at a time on chest fur), tp-commit --check.
