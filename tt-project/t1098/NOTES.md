# Task 1098: all dense with a low-res first forward and VAE tile overlap 32, at 1344x768 and 1024x768

Serves obligation o364 (the user's shimmer order). Measurement, clips and a proposal only: nothing goes to ltx-rt.

## What exists

- Rule, written 05:10 PST 2026-12-01 before any clip: `/home/smarton/fasth3/private/streaming/dense-lowres/RULE.txt`.
  Never rewritten: later additions are dated lines at its end.
- Low-res scale: 2/3 at 1344x768 (latent 48x84 -> 32x56). At 1024x768 the pipeline's size rule (`_lowres_stage`) refuses
  2/3 (latent 48x64 -> 32x42.67), so the 1024x768 Lddd arm runs 5/8 (latent 30x40, 640x480 px). Every table row says so.
- Driver `drive_t1098.py`, job script `run1098.sh` (one job, two processes: A renders and decodes with overlap 64,
  B decodes the same latents with `H3_VAE_TILE_OVERLAP=32`), chain `chain1098.sh` (at most 2 jobs, 600 s each),
  `note1098.py` (interim clip times from a job's records), `export1098.py` (crc-checked lossless copies, raw freed).
- Data: `/home/smarton/fasth3/data/t1098/` (tree `tree-ad0eadcc6592`, frames `frames/1344` and `frames/1024`,
  job records `out/ad0eadcc6592-all/`, lossless copies `exports/`). `jit` is a reflink copy: remove at hand-off.

## Device job

- Chain `chain1098` launched 05:18 PST 2026-12-01 (detached from run 3967); job 1 of at most 2 is blx04 broker job 893.
- Job exit 0: all clips and decodes done. 7: out of time or preempted (the chain resubmits once, the driver resumes
  from its records). Anything else: failed; read `out/ad0eadcc6592-all/batch/run.log` (last 20 lines, first error).
- After each job the chain posts the interim clip times itself (`ttp note`, `ttp obligation progress o364`,
  `ttp progress report result`) and makes the lossless copies.
- The chain ends by writing `tt-project/t1098/chain1098.done` with its exit code.

## Next step

1. `python3 -I tt-project/t1098/note1098.py /home/smarton/fasth3/data/t1098/out/ad0eadcc6592-all` for the times;
   check `flags_ok` and `pattern_ran` in `renders.jsonl` and the "low-res first stage: 1 of 4 forwards at latent
   32x56" (1344) and "30x40" (1024) lines in `batch/run.log`.
2. Score with `score1098.py` (stages in its header), VBench through `fasth3-score --list` (detached).
3. Write `TABLE.txt`, pairs and `index.html` in `/home/smarton/fasth3/private/streaming/dense-lowres/`.
4. Hand-off: result note per cell, `ttp obligation receipt o364`, remove scratch and `data/t1098/jit`.
