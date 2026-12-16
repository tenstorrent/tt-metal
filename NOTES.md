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

## State (updated 05:36 PST, after the 3rd compaction)
- [x] code + CPU test: commit 56f56bf5e7b5 (alone on ltx-rt tip a4828ebf596f, task 1962's landing; +50 -2, 3 files).
      Local run before the rebase: 6 passed (`-k lcm` of test_scheduler_minimax_h3.py, build 91b739f8f40b).
      Still to prove: `ttp checks --tests models/tt_dit/tests/models/minimax_h3/test_scheduler_minimax_h3.py::test_lcm_step_coefficients_step_as_lcm_step_does --base origin/ltx-rt`.
- [x] kit in tt-project/t1965 (task 1962's kit, arms off / on), staged on blx04 at /home/smarton/fasth3/data/t1965
      (tree-56f56bf5e7b5, job/, out/); ledger entry 11014 (ends 2026-12-19 05:30 PST).
- [ ] A/B job a1: chain `t1965-a1` detached (pid 732489; rc file $TTP_RUN_DIR/t1965-a1.rc of run 7885), broker job 035
      submitted 05:30:58 PST, label a1-1, rows /home/smarton/fasth3/data/t1965/out/a1-1/rows.jsonl, chain log
      /home/smarton/fasth3/data/t1965/chain.log. A job that ends 7 is sent again as a1-2, a1-3.
      NEXT: read the rows; stop condition first (saving under 0.1 s a clip or a failing pair: land nothing).
      `python tt-project/t1965/fasth3_ab.py table <rows.jsonl> --reconcile off on <parts> | tt-project/harness/bin/fasth3-reconcile`;
      rows of arm on must carry the log line "stepped on the device".
- [ ] pairs: `fasth3-cpu python tt-project/t1965/pairs1965.py /home/smarton/fasth3/data/t1965/out/a1-1 /home/smarton/fasth3/private/lcm-device-step-1965`
      (sheet + first-pass rows), VBench with `fasth3-score --list` (detached), background row with
      tt-project/t990/bgstab.py (off as dense, on as arm).
- [ ] landing (switch off by default): land branch at 56f56bf5e7b5, checks, ponytail lane, `ttp push`, landed note,
      gap row; follow-ups (default-on for this cell, other LCM cells, what is left to 8.0 s); rows-owners entry.
