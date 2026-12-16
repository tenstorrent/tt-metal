# Task 1965: ErosMax plain fast first + last, 10 s: the LCM step on the device (behind a switch)

Run 7885 started 05:17 PST 2026-12-16. Fork: ltx-rt 7e0d7e11c5af.

## Pass line (written before any A/B job)
- Saving at least 0.1 s a clip (switch on against off, same job, same noise, seeds 42-44, steady clips), AND
- every same-noise pair passes the verdict line (VBench not worse than off, side-by-side look clean) and the
  background-stability line.
- Else: stop, turn nothing on, hand the numbers back as a proposal (the line stays open; only the owner closes it).

## Design
- Switch: `MINIMAX_H3_LCM_DEVICE_STEP=1` (off by default; off = today's bytes). Untraced LCM jobs only (a fresh
  noise tensor after a trace capture is not safe; the 4x8 denoise is eager).
- On: the latents stay on the device for the whole stage. Each step: `v *= sigma*(1-sn)`, `held *= 1-sn`,
  `held += v`, `held += bf16(sn*noise)`; the noise is drawn on the host from the same generator in the same order
  (video, then audio) and uploaded after the forward's dispatch, so draw + scale + upload run while the device
  computes the forward. No velocity read-back and no latent re-upload on non-last steps. The last step of a stage
  steps on the device too and the latents are read back once, as the Euler branch does (bf16 final latent).
- Scheduler helper `lcm_step_coefficients(i)`; CPU test against `lcm_step`.

## State (updated 05:44 PST, after the 4th compaction)
- [x] code + CPU test: commit d2770f22abba (alone on ltx-rt tip a4828ebf596f, task 1962's landing; 52 added lines,
      3 files). It is 56f56bf5e7b5 plus a docstring fix in `_denoise` (the ponytail note). THIS IS THE LAND HEAD.
- [x] CPU proof by hand (`ttp checks --tests` cannot route this test: "no plain local pytest check of the project
      holds the named tests"): head `-k lcm` 6 passed; with a4828ebf596f's code files and the head's test file the
      new test fails with AttributeError (no `lcm_step_coefficients`). Logs: run 7885's cpu-head.log, cpu-base.log.
- [x] ponytail lane (opus subagent a4e81381ce43e2495) on 56f56bf5e7b5: Ship, one note (stale docstring), fixed in
      d2770f22abba. ponytail.json must name d2770f22abba (send the reviewer the docstring delta, then write it).
- [x] kit in tt-project/t1965, staged on blx04 at /home/smarton/fasth3/data/t1965 (tree-56f56bf5e7b5, job/, out/);
      ledger entry 11014 (ends 2026-12-19 05:30 PST).
- [x] A/B job a1 = broker job 035 (tree 56f56bf5e7b5), ran 05:37:53-05:42:03 PST, completed exit 0; rows
      /home/smarton/fasth3/data/t1965/out/a1-1/rows.jsonl (17 clip rows; also `load` rows: filter `row == "clip"`
      before `fasth3_ab.py table`). Host load1 about 48 during the job: judge on the denoise section.
      NEXT: stop condition first (saving under 0.1 s a clip or a failing pair: land nothing).
- [ ] pairs: `fasth3-cpu python tt-project/t1965/pairs1965.py /home/smarton/fasth3/data/t1965/out/a1-1 /home/smarton/fasth3/private/lcm-device-step-1965`
      (sheet + first-pass rows), VBench with `fasth3-score --list` (detached), background row with
      tt-project/t990/bgstab.py (off as dense, on as arm).
- [ ] landing (only if the pass line holds; switch off by default): device test on the exact head d2770f22abba
      (stage tree-d2770f22abba as a hard-link copy, job a2 through chain1965.sh), ponytail.json on that head, a land
      branch holding only the code commit, `ttp push --detach` (`--land` if needed), landed note,
      `bin/fasth3-gap-row beyond-list <s> <commit> 1965`; follow-ups (default-on for this cell, other LCM cells,
      what is left to 8.0 s); harness follow-up: task 1965 as an owner of row beyond-list.
