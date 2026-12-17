# Task 2050 notes (run 8293, 21:05 PST 12-16)

State: finished as a sizing. None of the three pieces is built; no device job ran; nothing landed.
Full record with the numbers and sources: `tt-project/t2050/EXACT-CUTS.md` in the project root
(tp-commit 6766650f66f5 on fasth3-opt), with a correction line in `tt-project/t2046/FLASH-GAP.md`.

- Reference pins on the voice form: 0.42 s (voice) / 0.44 s (sheet) measured by task 1809 job 5, but the same job
  read pair PSNR 25.5-30.1 dB against as served: not byte-equal, so it cannot land under this task's bar. Not built,
  not re-run. Open only as a non-exact lever judged on the quality lines (follow-up in the hand-off).
- Max-pass fixed cost X3: exact part 0.02-0.03 s a clip (task 1811's LLK read; 0.15-0.19 s is the ceiling of the
  whole phase, task 1685), 60-90 lines in a kernel every model shares. Under 0.1 s: not built.
- Prompt encode beside the picture encode: one mesh, one command queue, so only host work can hide: at most
  0.03-0.05 s, new inputs only; 0 on the measured row. Under 0.1 s: not built.
- flash6-b10 not run here: task 2049's pair job on the same lane gives the first as-served Flash 10-at-once row.
- Gap: 15.40 s single-clip against 8.0 s; exact levers left together about 0.15-0.4 s; gap left 7.0-7.25 s.

Next step: none in this task. This branch holds notes only (no_push).
