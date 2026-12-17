# Task 2049 notes (Flash: opt-in small first forward)

## Done
- Pass line written before any clip: tt-project/t2049/PASSLINE.md, commit 25c1208a0ca5 (project root, branch fasth3-opt). Never rewrite it.
- FIRST note posted.
- Base: this branch sits on task 2040's head b4aecc31cfea (size switch MINIMAX_H3_LOWRES_SIZE carried here; 2040 does not land it).
- Build with this head's key: /home/smarton/fasth3/data/builds/eead2da1685c (exists).

## Decisions
- Voice form pair goes to blx04 through its broker (the lane yyz2-c21u08 has no ref2va weights, cache or voice inputs; no room for them).
  blx04 reason line needed, one FastH3 job at a time, at most 600 s.
- The pair's form is driver arm `b` of t1808/drive1808.py (start picture anchored first + voice). Job 257's 15.40 s was arm a2 (free picture, no low-res form).
- Key name: MINIMAX_H3_FLASH_LOWRES_JOB=1 (per job), with MINIMAX_H3_LOWRES_STEPS=1, MINIMAX_H3_LOWRES_SIZE=736x416, MINIMAX_H3_LOWRES_UPSCALE=learned;
  worker loads MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1104/ref/upscaler.safetensors.

## Next step
1. Gate key in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py + CPU tests (test_flash_minimax_h3.py).
2. Kit under tt-project/t2049/ (drive2049.py from t2029/drive2029.py, job2049.sh, chain2049.sh, blx04-submit.sh), tp-commit each.
3. Lint, occupancy, submit pair job (cells D:52 S:52 ...) detached; hand off waiting if it outlasts the run.
4. Read rows in pass-line order; stop at the first miss.
