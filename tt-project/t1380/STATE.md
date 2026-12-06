# t1380 STATE (read only this on a wake; never open NOTES.md, tables, logs or JSON whole; no Read tool on them)
Updated 23:45 PST 12-05 (run 5025: a wake with no new update; nothing changed: st4's clip 36 min into scoring, ero4's second in line; same wait handed back).
BT=/home/smarton/fasth3/private/blur-textonly  OUT=/home/smarton/fasth3/data/t1380/out  D=tt-project/t1380
Host clock is UTC: every time for people from `TZ=America/Los_Angeles date '+%H:%M PST'`.
## Done (all checked; figures in $BT/ANSWER.txt, its sha256 in $BT/ANSWER.sha256)
- Jobs 127, 129 (8+3 and full fidelity) and 158 (st31, st4, ero4): rows, tables, looks, pairs, notes and sulphur replies as in
  the earlier header (`git log -p -2 -- tt-project/t1380/STATE.md`). $BT/t10/TABLE.txt refreshed 23:25 PST (TT Console's
  dynamic_degree 1/0/0).
- dynamic_degree: 8+3 0/0/0 both arms; st31 6 of 6, all 0, `ROWS motion st31` and reply to sulphur 7debeff34aa766fa posted
  22:49 PST. st4 and ero4: 5 of 6 each, all 0 (text-only 0/0/0 in both; tree seeds 42 and 44 = 0; tree seed 43 is out).
- Exabox: nothing of ours runs there (jobs 259326 and 259328 COMPLETED 23:10 and 23:19 PST); the jobs record is in a note
  of 23:38 PST and in $D/handoff-done.json (metrics.exabox_jobs).
- The final chat message is $D/message-final.md (complete, for the case that every score is 0); the done hand-off with it,
  the 13 cells, no_push and three follow-ups is $D/handoff-done.json. `ttp obligation progress o496/o497` sent 23:27 PST.
## Running (take over, relaunch nothing blind; never signal a scoring process)
- The two clips left, tree request seed 43 of st4 and of ero4, are scored on blx04's 4 places by the list calls of detached
  `t1380e` (run 5014): st4's is scoring (pid 3654079, since about 23:10-23:27 PST), ero4's waits in line (pid 4155211,
  ticket wait.1495). A dynamic_degree clip takes about 38-45 min there. Expected: st4 by 00:15 PST 12-06, ero4 by 00:35 PST.
- Detached `t1380post3` (run 5014; rc file tt-project/state/runs/5014/t1380post3.rc) posts each shape the minute its 6
  scores are in (`ROWS motion <shape>`, reply to sulphur's 225e7f3275c94fe1, `ROWS sulphur-note <shape>`; markers
  $BT/<shape>/{motion-note,sulphur-note,sulphur-note-row}.posted). Ends 0 = all posted, 5 = a rule line misses (note not
  sent), 6 = note too long, 4 = ttp failed, 3 = the calls ended and a shape lacks scores, 7 = 3 h limit (01:21 PST 12-06).
- Hand-off of run 5021: `waiting` on that rc file with on_pass_cmd `bash $D/finish1380.sh`. Once the post job ended 0 and
  `python3 -I $D/finish1380.py check` passes (18 scores of the three shapes all 0, notes posted) it adds the motion
  scores to ANSWER.txt (+ sha256), files the receipts of o496 and o497 (markers $BT/receipt-o49{6,7}.posted) and writes
  handoff-done.json as the done hand-off. No model run is needed on that path.
## Next (only if a model run wakes: the on-pass script said why, in its output tail)
1. Post job ended 5 (tree seed 43 scored 1 on a shape: text-only less tree = -0.33, the -0.10 line MISSES there):
   `python3 -I $D/motionpost1380.py <shape> | head -30` prints the row; word that shape's `ROWS motion <shape>` and its
   reply to sulphur by hand (`ttp note --reply 225e7f3275c94fe1 "<text> [Authored by AI]"`, one note a shape), then
   rewrite point 4 and the "Three more shapes" row of message-final.md, the summary, metrics and cells of
   handoff-done.json and the ANSWER.txt addition (finish1380.py `answer` prints the true scores; its "Reading" lines
   assume all 0: edit them) for that shape; the default-on follow-up then leaves that shape out.
2. Post job ended 3 or 7 with a score missing: `tail -c 500 $BT/<shape>/vb/score-dd3.log`; relaunch only
   `ttp detach t1380f --idle-ok "waits on exabox Slurm jobs" -- bash $D/score1380e.sh` (scored clips are skipped) and the
   post job with LISTRC on the new rc file; hand off `waiting` again with the same on_pass_cmd on the new post rc file
   (edit RC= in finish1380.sh).
3. Then by hand what finish1380.sh does: `python3 -I $D/finish1380.py answer`, receipts o496 and o497, the done hand-off
   from handoff-done.json (cp to $TTP_RUN_DIR/result.json), `tt-project/harness/bin/tp-commit --check`.
