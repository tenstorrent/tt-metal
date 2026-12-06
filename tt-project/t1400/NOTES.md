# Task 1400 notes (read first on a wake; updated 06:20 PST 12-06, run 5071)

What is waited on: scene 2's last three VBench dynamic_degree scores. Text s43 and tree s43 are scored on blx04's
4 shared places by the detached job after1400s2 of run 5039 (tt-project/state/runs/5039/after1400s2.log; its .rc
appears there when it ends); marker of its end: /home/smarton/fasth3/private/blur-textonly/motion2/vb-s2.done.
Tree s44 is scored on exabox (Slurm job 259741, started 06:09 PST) by the detached job score1400s2x of run 5071
(tt-project/state/runs/5071/score1400s2x.log; its .rc appears there when it ends). The wait's probe passes when both
have ended, or at 08:05 PST for the progress line of obligation o497.

Why it took this long: blx04's load average was about 97 from 03:30 to 06:11 PST, so the two local scorers got about
a third of a core each (55 min CPU in 2.7 h). They are alive; a scoring process is never touched by hand.

What the result means: scene 1 holds on every line of RULE-MOTION2. Scene 2 misses line (e) only; the coordinator
decided at 03:20 PST 12-06 that the default stays (the customer's head passes the sign window). Line (a) on scene 2
holds for certain when text s43 scores 1; with text s43 = 0 it misses only when the tree request scores 1, 1, 1.

Exact next step: tt-project/t1400/finish1400.sh (the wait's on_pass_cmd) posts the rows, the one reply to sulphur, the
receipt of obligation o497 and writes the done hand-off. When it exits 1 a run wakes: STATE.md lists each case.

Rules that bit this task:
- Scoring only through tt-project/harness/bin/fasth3-score --exabox --list <file>; never start, kill or time out a
  scoring process by hand. A list falls back to blx04's places while the exabox route is down.
- Obligation o497: progress with evidence at least every 2 h; the receipt once the deliverable is posted.
- Every figure in a note comes from the files under the result folder (finish1400.py reads them), never from the spec.
- python: /home/smarton/fasth3/tt-metal/python_env/bin/python -I -B. Times for people in PST.
- No TT Console clip exists for these scenes: each rows note says so. Limits with every verdict: three seeds, an AI
  look, scene 2's prompt is this task's own, audio not measured.
