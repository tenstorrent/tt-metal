# Task 1400 state (short; updated 06:20 PST 12-06, run 5071)

R=/home/smarton/fasth3/private/blur-textonly/motion2

- Rule: R/RULE-MOTION2.txt, sha256 c1afe0c0...9d60 (01:35 PST, before any clip); addition 1
  (R/RULE-MOTION2-ADDITION1.txt, sha256 2411230e...f898, 01:55 PST, still before any clip).
- Scenes: s1 = ex6 (woman and yak, camera orbit, the case's own prompt); s2 = ex5w (store picture of ex5, this task's
  prompt tt-project/t1400/prompt-ex5w.txt: the customer walks out to the right).
- blx04 jobs 247 (s1) and 248 (s2) ended; 12 clips, exports R/clips, pairs R/pairs (tree request left, text-only right),
  sheets R/look. Notes "ROWS motion2 s1" and "ROWS motion2 s2" posted in run 5049.
- Scene 1: DONE, holds on every line. Six dynamic_degree scores all 1 (exabox jobs 259570 and 259571); note
  "ROWS motion2-vbench s1" posted 03:51 PST.
- Scene 2: lines (b), (c), (d), (f) hold; line (e) MISSES (sign flicker text-only 0.603 against tree request 0.540,
  x1.117, limit 1.03). Scores at 06:11 PST: 3 of 6 in, all 1 (text s42, text s44, tree s42). Text s43 and tree s43
  are still being scored on blx04's 4 shared places by after1400.sh s2 of run 5039 (detached, still running; it
  rebuilds R/ROWS-s2.txt and R/table-s2.json and then writes R/vb-s2.done). blx04's load average was about 97, so
  each scorer got about a third of a core for 2.7 h (55 min CPU each at 06:11 PST; alive, never touched by hand).
- Run 5071 (06:09 PST): tree s44 had not started, so it went to exabox: R/vb/list-s2-tree-s44.txt, detached job
  score1400s2x of run 5071 (log tt-project/state/runs/5071/score1400s2x.log, its .rc appears when it ends), Slurm job
  259741 on bh-glx-110-a08u14, CPU only, 30 min limit. The local tree list skips a clip whose log is locked or scored.
  R/vb/score-s2-tree-x.log links to that log, and finish1400.py now reads score-<scene>-<arm>*.log, so the texts
  name where each clip was scored and the Slurm jobs that scored one (tested on a temp copy with stand-in scores).
- Coordinator's decision of 03:20 PST 12-06 (the spec's Update): the miss on (e) is read as the walking customer's head
  passing the sign window; the default stays. Once both scenes' VBench rows are in and line (a) holds on both: ONE
  reply to sulphur with both scenes' rows, the (e) miss with that read, and the pairs path; then the note
  "ROWS sulphur-note motion2" and the hand-off. Line (a) missing on a scene: rows with that seed's pair path and the
  look, no note to sulphur; the coordinator decides.

## The ending (written and dry-tested in run 5059)
- tt-project/t1400/finish1400.sh is the wait's on_pass_cmd (also runnable by a run:
  TTP_RESULT=$TTP_RUN_DIR/result.json bash tt-project/t1400/finish1400.sh). It needs R/vb-s2.done and 6 of 6 scores,
  then finish1400.py composes the texts from the result files into R/final/ and checks them against the tables.
  Exit 0: the note "ROWS motion2-vbench s2", the reply to sulphur, the note "ROWS sulphur-note motion2", the receipt of
  obligation o497 and the done hand-off. Each post has a marker file in R (vbench-s2.posted, sulphur-note.sent,
  sulphur-rows.posted, receipt-o497.posted), so a second run posts nothing twice.
- Exit 1 wakes a run; its output says which case:
  - "N of 6 scores" with the clips lacking: rerun that arm's list detached,
    ttp detach <name> --idle-ok "waits on exabox Slurm jobs" -- tt-project/harness/bin/fasth3-score --exabox --list R/vb/list-s2-<arm>.txt
    (it skips scored clips); never a scoring process by hand. Then wait again with the same on_pass_cmd.
  - "vb-s2.done is not there": the probe passed on its time ceiling; record `ttp obligation progress o497` and wait again.
  - composer exit 3 (line (a) misses): post "ROWS motion2-vbench s2" with the scores, that seed's pair path
    (R/pairs/s2-tree-vs-text-s<seed>.mp4) and the look (R/look-s2.json); no note to sulphur; hand off done with
    note-sulphur in cells_unrunnable; the coordinator decides.
  - composer exit 4: a file disagrees with what the texts were written for; read R/final/compose.out.
