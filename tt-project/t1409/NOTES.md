# t1409 notes (12-06 08:05 PST)

Read STATE.md first. This file holds what a resumed run needs beyond it.

- Sulphur note draft: t1409/sulphur-note.txt (2,889 characters with the @SCORES@ placeholder; whole note at most
  3,000). Scores line with figures must fit in about 119 characters, else drop the "Fur detail at frame 8" sentence.
  Pending wording: "VBench of the 6 market clips: pending (exabox job running); a short second note brings it."
- Figures: rows/orbit.txt, rows/faces.txt, rows/faces-look.txt, rows/motion.txt under
  /home/smarton/fasth3/private/mystic-h4x/; hedgehog rows /home/smarton/fasth3/private/mystic-twopass/rows/judge.txt.
- Exabox job 1: Slurm 259813, bh-glx-110-a08u14 (bh_110a_sc16, CPU only), 12-06 07:29:24-07:52:10 PST, rc 0,
  3 clips (O8). Job 2 (text scores): see the last row of exabox/JOBS.md with "t1409 scoring".
- CPU tests: the command with the checks plugins (STATE of run 5077; `ttp clip`, exact ids in
  test_lowres_steps_minimax_h3.py). Commit and push need SKIP=check-models-do-not-import-tests (that hook fails
  on ltx-rt itself, in an LTX file this task does not touch).
- finish1409.py/.sh and draft-prompt-default.patch are obsolete (superseded by 3a5a9adc668d): do not use.
- Hand-off while waiting: wake_tier standard, no next_step, no on_pass_cmd (the daemon refused that form).
