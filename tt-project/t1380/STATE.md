# t1380 STATE (read only this on a wake; never open NOTES.md, tables, logs or JSON whole; no Read tool on them)
Updated 19:43 PST 12-05 (run 4981, handed off `waiting` after its 2nd compaction, as the 19:30 PST update orders).
BT=/home/smarton/fasth3/private/blur-textonly  OUT=/home/smarton/fasth3/data/t1380/out  D=tt-project/t1380
## Done
- Job 127 (8 small + 3 full LCM, ErosMax v1t, seeds 42/43/44): measured in $BT/t10 (TABLE.txt, ANSWER.txt, pairs/, look/).
  Rule line 1 (fur +0.3) MISSES (+0.12/+0.18/-0.02); lines 2-5 hold; kept_min text 0.845/0.823/0.830, tree 0.179/0.143/0.825;
  s/clip tree 14.48/15.03, text 14.23/14.14; chest fur full-fidelity less served +0.25/+0.10/+0.59 (switches cost chest fur).
- Motion of job 127: M2 rows in $BT/t10/motion2.json; AI look (stills only) in $BT/t10/LOOK-MOTION.txt: prompted action
  in both arms 3 of 3 (M1b holds); text-only keeps the steady shot 3 of 3, tree's camera/scene changes on 42 and 43.
  M2 means: whole f120/f239 tree 0.742/0.367 text 0.875/0.835; head tree 0.507/0.317 text 0.554/0.419.
- Further shapes: driver $D/drive_t1380b.py, chain $D/chains1380b.sh, post step $D/post1380b.sh <st31|st4|ero4>,
  table $D/shape1380.py <shape> (-> $BT/<shape>/TABLE.txt, about 45 lines; M3 verdict lines at its end).
- Mystic pair MOVED to task 1386 (19:35 PST update). blx04 job 156 was already submitted (19:32 PST), folder $OUT/mys/:
  let it finish, measure nothing of it; `LINE: mystic job` note sent. Cell mystic-pair = 'moved to task 1386'.
- Notes sent: update acks, `LINE: mystic job` (with the stat of the two read-only files). sulphur-note.txt committed.
## Running (take over, relaunch nothing blind)
- `t1380dd` (run 4966): exabox job 259194, dynamic_degree of job 127's six clips -> $BT/t10/vb/srv-*.dd.log (0 bytes at 19:41).
  Check: tt-project/harness/bin/ttp detach --check tt-project/state/runs/4966/t1380dd.rc
- `t1380b` (run 4981, rc tt-project/state/runs/4981/t1380b.rc): mys chain (job 156, behind sulphur's 155), then ero chain
  (18 clips: st31, st4, ero4; up to 3 jobs; CAP 7, 3 used), then post st31/st4/ero4, then dd scoring of the shapes.
  Markers: $BT/{st31,st4,ero4}/post.done, $BT/shapes.post.done, $BT/shapes.dd.done; log $D/postb.log (tail -c only).
## Next (order of the 19:35 PST update)
1. `ROWS motion` note (<=900 chars) when the six dd scores are in: grep -m1 -o '"dynamic_degree": *[0-9.]*' each log;
   M1(a) text mean not lower than tree's by more than 0.10; M1(b) holds; M2 means above; camera reading above.
2. Rebuild $BT/t10/TABLE.txt (python_env/bin/python -I $D/table1380.py $BT/t10 > tmp, mv); fill ANSWER.txt VBENCH part;
   ANSWER.sha256. First sulphur note (`ttp note --to sulphur`, job 127 rows; VBENCH_LINE in $D/sulphur-note.txt; key comes
   from task 1385: check `ttp task FastH3 show 1385 | grep -m3 landed`). Then `ROWS pairs` note (once): $BT/t10/pairs/
   tree-vs-text-s4x.mp4, text-vs-textfull-s4x.mp4, subfolders st31/ st4/ ero4/; lossless clips $OUT/srv, $OUT/ero.
3. Per shape st31, st4, ero4 after post.done: head -60 $BT/<shape>/TABLE.txt; look by a subagent on $BT/<shape>/look/
   (class KEPT/MOVED/REPAINTED per clip at frames 0/60/121/182/242, prompted action, camera) -> $BT/<shape>/LOOK.txt;
   one `ROWS <shape>` note and one sulphur note per shape (holds/misses by M3; never bundle shapes).
4. `ttp obligation progress o496/o497` every 2 h (sent 19:43 PST); progress note every 30 min; WAIT20 if a job waits 20 min.
5. Hand-off: message from $D/message-draft.md (@@VBENCH@@, @@SPEND@@), cells, spend of 1315/1339/1342/1345/1380,
   exabox jobs 259170, 259194 (+ tt-project/exabox/JOBS.md, grep t1380), no_push, tp-commit --check.
