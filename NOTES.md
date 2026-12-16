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

## State
- [ ] code + CPU test
- [ ] kit in tt-project/t1965 (from task 1962's kit), tree export on blx04, ledger entry
- [ ] A/B job 1 (off/on, seeds 42-44) -> check the stop condition first
- [ ] pairs: sheet, VBench (fasth3-score), background row
- [ ] landing (switch off by default), gap row, follow-ups, rows-owners
