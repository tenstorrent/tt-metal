# task 1402 state (updated 02:50 PST 2026-12-06)

Rule: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2/RULE-SCENE2.txt (01:52 PST, before any clip). R below = that folder.
Scenes: A = ex6 (woman and yak, prompted orbit), B = ex1 (FreshMart store front, still camera). Seeds 42, 43, 44.
Both arms rendered on tree 4357e651603e (origin/ltx-rt), one model load a job:
- served arm (v1tm025, 8 small + 3 full LCM, text-only): blx04 job 252, exit 0, 6 clips under /home/smarton/fasth3/data/t1402/out/mys
- recipe arm (v1nm025 + LightX2V v1.3 at 1.0, 4 small + 3 full LCM, tree request) and third arm (the same, text-only):
  blx04 job 253, exit 0, 12 clips under /home/smarton/fasth3/data/t1402/out/lxf
Chain files: tt-project/t1402/mys.* and lxf.* (state, log, results, done), spec-mys.txt, spec-lxf.txt.

Done: rule-first, renders-served, renders-recipe, s43-read (R/s43/ROWS-s43.txt, note posted 02:42 PST).
Running detached under run 5043:
- post1402 (bash tt-project/t1402/post1402.sh A, then B): exports, measures, pairs, crops, strips, tables
  R/ROWS-A.txt and R/ROWS-B.txt. Log and rc: tt-project/state/runs/5043/post1402.{log,rc}. A rerun resumes.
- vb1402 (bash tt-project/t1402/vb1402.sh): VBench on scene A's 6 as-served clips of the two rule arms; writes
  R/ROWS-A-vbench.txt, posts the note ROWS mystic-scene2-vbench itself, then R/vb-A.done.

Next: when R/ROWS-A.txt and R/ROWS-B.txt exist, read LINES / VERDICT / SECONDS, look at R/crops and R/look, post the
notes ROWS mystic-scene2 A and B. Both HOLD: note to sulphur (ttp note --reply 98c26b059f3a0765) and the note
ROWS sulphur-note mystic-scene2. A miss or NOT DECIDED: no note to sulphur, no further arm, the line and numbers go
to the coordinator. Then ttp obligation receipt o497, result.json.
