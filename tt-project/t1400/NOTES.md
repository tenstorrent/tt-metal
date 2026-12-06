# Task 1400 notes for the next run (same text as STATE.md at 02:40 PST)

- Rule: /home/smarton/fasth3/private/blur-textonly/motion2/RULE-MOTION2.txt, sha256 c1afe0c0...9d60 (01:35 PST, before any clip).
  Addition 1 (RULE-MOTION2-ADDITION1.txt, sha256 2411230e...f898, 01:55 PST, still before any clip): the look also says
  "repainted or cut" a clip; a miss of line (b) with more such clips in the tree request is "not decided", never a hold.
- Scenes: s1 = ex6 (woman and yak, camera orbit, the case's own prompt); s2 = ex5w (store picture of ex5, this task's
  prompt tt-project/t1400/prompt-ex5w.txt: the customer walks out to the right).
- blx04 jobs 247 (s1) and 248 (s2) ended; 12 clips, exports R/clips, pairs R/pairs (tree left, text-only right), sheets R/look.
  R=/home/smarton/fasth3/private/blur-textonly/motion2
- Done in run 5049 (02:27-02:40 PST): looks written (R/look-s1.json, R/look-s2.json), rows rebuilt (R/ROWS-s1.txt,
  R/ROWS-s2.txt), notes "ROWS motion2 s1" and "ROWS motion2 s2" posted, obligation o497 progress at 02:36 PST.
  Look aids: cuts1400.py (frame-difference spikes, R/cuts-<scene>.json), strip1400.py (frame strips, under
  /home/smarton/fasth3/data/t1400/lookaid), signflick1400.py (scene 2 shop-sign window by clip part, R/signflick-s2.json).
- Scene 1 so far: lines (b), (c), (d) hold; line (a) waits for the six dynamic_degree scores.
- Scene 2 so far: lines (b), (c), (d), (f) hold; line (e) MISSES (sign-window flicker text 0.603 against tree 0.540,
  ratio 1.117, bound 1.03): scene 2 is a MISS whatever line (a) says. Read: the gap sits in frames 120-200, where the
  walking customer's head crosses the sign window, and one seed (43) carries it; with nobody in front the sign reads the
  same (0.27 and 0.27 in frames 24-120). No note to sulphur for scene 2; the coordinator decides.
- VBench (dynamic_degree only), started by after1400.sh of run 5039 (still running, detached): s1 on exabox, Slurm jobs
  259570 (tree, bh-glx-110-a08u14) and 259571 (text, bh-glx-110-a02u14), 30 min each; s2 text on exabox job 259573
  (bh-glx-110-a08u14, 02:36 PST); s2 tree fell back to blx04's 4 places
  (the exabox connection was busy at 02:31-02:35 PST): about 19 min a clip, one after another a list.
  Markers: R/vb-s1.done, R/vb-s2.done (both lists of the scene ended; "scores N of 6" inside). Scores: R/vb/<clip>.log, line "VB {json}".

## Left to do (a model run, once both markers exist)
1. Per scene: python_env/bin/python -I -B tt-project/t1400/measure1400.py table <scene> > R/ROWS-<scene>.txt.tmp && mv it
   over R/ROWS-<scene>.txt; note "ROWS motion2-vbench <scene>" (the six scores, line (a), the verdict, no TT Console clip).
   A list that ended without its scores: run the same fasth3-score --exabox --list R/vb/list-<scene>-<arm>.txt again
   (detached; it skips scored clips), never a scoring process by hand.
2. Scene 1 holds on every line: ttp note --reply 225e7f3275c94fe1 "<rows> [Authored by AI]", then note
   "ROWS sulphur-note motion2 s1". A miss or not decided: no note to sulphur. Scene 2: no note to sulphur (line (e)).
3. ttp obligation receipt o497 "<evidence>"; tp-commit --check; result.json (status done, no_push) with the chat message:
   per scene rows, verdict, limits (three seeds, AI look, scene 2's own prompt), no TT Console clip, pairs, seconds beside
   task 1380's 14.19 s and 14.75 s, reconcile, the card's settings beside ours (task 1380's ANSWER.txt lines 149-164), sources.
