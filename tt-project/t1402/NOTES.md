# Task 1402 notes (02:50 PST 12-06)

Renders are done: blx04 job 252 (served arm, 6 clips) and job 253 (recipe + third arm, 12 clips), both exit 0, both on
tree 4357e651603e. Step 7 (hedgehog seed 43) is done: R/s43/ROWS-s43.txt, note posted 02:42 PST.
(R = /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2)

Running detached under run 5043 (rc files tt-project/state/runs/5043/post1402.rc and vb1402.rc appear when each ends):
- post1402: post1402.sh A, then B. What its result means: the last log line of a scene is
  "table <path>: VERDICT ..."; a line with FAILED or MISSING names a step whose output is absent (rerun the script, it
  resumes; finished outputs are skipped).
- vb1402: VBench rows of scene A; it posts its own note once all 12 scores are in and writes R/vb-A.done.

Next step:
1. Read R/ROWS-A.txt and R/ROWS-B.txt narrowly (head -75, the LINES block, the SECONDS block, R/verdict-<S>.json).
2. View R/crops/<S>-subject-s<seed>.png and R/look/<S>-strip-s<seed>.jpg, write the look per seed (read by an AI).
3. Notes "ROWS mystic-scene2 A" and "ROWS mystic-scene2 B" with the verdict by RULE-SCENE2.txt.
4. Both scenes hold: ttp note --reply 98c26b059f3a0765 "<rows> [Authored by AI]", then note "ROWS sulphur-note mystic-scene2".
   A scene misses or is not decided: no note to sulphur, no further arm; name the line and its numbers.
5. ttp obligation receipt o497 "<evidence>" once the verdicts exist and are checked; result.json.

The hedgehog rows of tasks 1386/1380 came from two trees (recipe f08d45a1ebf1, served 17a93d75a765; the 8-bit chunk
cross-fade change 988af3f8762d lies between them): say so wherever those rows are set beside this task's.
