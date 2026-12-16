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

## State (updated 05:58 PST, after the 6th compaction)

- Land head: d2770f22abba (code alone, 52 added lines, on a4828ebf596f = origin/ltx-rt at 05:51 PST). Notes and kit commits sit above it on the task branch and stay off ltx-rt.
- Land worktree: `tt-project/worktrees/t1965-land`, branch `ttp/t1965-land` at d2770f22abba. `ttp checks --target origin/ltx-rt` passed there (4 checks, the added test rerun 5 times; `$TTP_RUN_DIR/checks.log`, run 7885).
- Ponytail: pass on d2770f22abba (`$TTP_RUN_DIR/ponytail.json`), one note fixed (docstring).
- Land script: `tt-project/t1965/land1965.sh` (`ttp push` from the land worktree, then the `landed:` note). Run only after the gates below pass:
  `ttp detach t1965-land -- bash <worktree>/tt-project/t1965/land1965.sh`; result in `$TTP_RUN_DIR/t1965-land.rc` and `/home/smarton/fasth3/data/t1965/land.log`. Afterwards remove the land worktree and branch.
- No `fasth3-gap-row` in this task: the switch is off by default, so served clips do not have the saving, and 0.275 would overwrite task 1962's 0.13 on row `beyond-list`. The default-on follow-up records `beyond-list 0.405` (0.13 + 0.275).
- Job a1 (blx04 broker job 035, tree 56f56bf5e7b5 = the land head less a docstring, 05:37-05:42 PST, exit 0, 665 box seconds booked), 6 timed clips an arm, chip clock 1350 MHz, host load 42-50:
  - denoise section off 6.661 s, on 6.386 s: 0.275 s a clip saved (round 1 0.312, round 2 0.239); clip 8.622 -> 8.320 s.
  - per step off -> on: 0.858 -> 0.759, 0.755 -> 0.667, 0.670 -> 0.656, 2.455 -> 2.381 (upscale + set-up + first full forward), 1.932 -> 1.909.
  - reconcile: forwards 0.200 + set-up 0.087 = 0.287 in the parts the arm changes; residue encoder 0.044 (host noise), the rest under 0.02; sum 0.302.
  - ab-check: profile bucket 0.294 s a clip (uploads 0.182 + rest 0.112) against 0.275 s: `fasth3-reconcile bucket` exit 0.
  - gap: on arm 8.32 s against 8.0 s: about 0.3 s left at load 46-50; on the quiet-host base 8.45 - 0.10 - 0.275 = about 8.08 s (estimate).
  - off arm byte-identical to ltx-rt: all 8 off clips have the sha and audio sha of task 1962's clips at the same place (`/home/smarton/fasth3/data/t1962/out/g1-1/rows.jsonl`).
  - on arm repeats: same inputs give the same bytes (r1 warm s42 = r2 timed s42 = 7ff2be3a68). On shas r1 timed a0e6f386d7 / af3fbe1dd1 / 8497d0d63d, r2 timed 7ff2be3a68 / fca8577f88 / e22d5fd3a3. Job a2's clips should carry a1's shas clip for clip.
- Pairs (round 1, off against on), sheet folder `/home/smarton/fasth3/private/lcm-device-step-1965/`:
  - s42 PCC 0.99421, export PSNR mean 31.34 dB (min 24.36 at f39), audio cosine 0.147; s43 0.99829, 35.42 (28.61 at f126), 0.750; s44 0.99784, 33.42 (22.68 at f62), 0.746.
  - look: worst frames of all three pairs viewed: same scene and background, no seams or artifacts, another motion path in the middle.
  - audio's own quality, off/on: rms 0.1003/0.0993, 0.1253/0.1213, 0.1109/0.1090; silent windows of 100: 30/28, 38/38, 42/42; no NaN; clipped share at most 1.2e-5. Alike. The audio cosine of 0.147 on s42 is a first-pass miss, reported.
  - background (bgstab.py, mp4 reading): swim_mean 0.1578/0.1490/0.1673 -> 0.1579/0.1484/0.1578, ratio_own 1.022/1.085/0.939, line at 0.116: inside. static_frac dense 0.70/0.66/0.69, arm 0.705/0.684/0.698. Static cameras (0.04 px a frame).
  - VBench (off): s42 0.9700 / 0.9734 / 0.7045, s43 0.9733 / 0.9762 / 0.7290 (subject, background, imaging); the other 4 rows from `vb/*.log`.
- Running detached (run 7885): `t1965-vb` (VBench; `$TTP_RUN_DIR/t1965-vb.rc`), `t1965-a2` (job a2: the same A/B on tree-d2770f22abba, timeout 375 s; at 05:54 PST blx04 ran another owner's job 038 and task 1967's job 039 waited, the chain re-submits by itself).
- Gates before the landing: VBench on not worse than off; job a2 exit 0, `on` rows carry "stepped on the device", shas equal a1's, saving at least 0.1 s.
- Next step: read `t1965-vb.rc` and the 6 `VB` lines, `t1965-a2.rc` and `/home/smarton/fasth3/data/t1965/out/a2-1/rows.jsonl`; land; write result.json (table, reconcile, gap, sheet path, verdicts, follow-ups: default-on for this cell, the other LCM cells, what is left to 8.0 s, the harness owners row). If job a2 is not in by about 06:35 PST: hand off `waiting` on `ttp detach --check $TTP_RUN_DIR/t1965-a2.rc`.

## State at 06:04 PST (after the 7th compaction)

- VBench done, passes (`t1965-vb.rc` 0). subject / background / imaging: off s42 0.9700 / 0.9734 / 0.7045, s43 0.9733 / 0.9762 / 0.7290,
  s44 0.9735 / 0.9783 / 0.7310; on s42 0.9698 / 0.9770 / 0.7077, s43 0.9733 / 0.9752 / 0.7291, s44 0.9738 / 0.9785 / 0.7362.
  Means: off 0.9723 / 0.9759 / 0.7215, on 0.9723 / 0.9769 / 0.7243. Largest drop on one seed 0.0010 (background s43), under off's
  seed-to-seed SD (0.0025). Every quality gate of step 4 is through.
- Where the switch acts: `policy.py` `SAMPLER_LCM_DEFAULT` is empty, so a job steps with LCM only where `MINIMAX_H3_SAMPLER=lcm` is set;
  `pipeline_minimax_h3.py` `lcm_on_device = not traced and env == "1"`: every untraced LCM job, a traced job keeps the host step.
- `bin/fasth3-rows-owners.json` is in the harness's own repository (line 84, `beyond-list` owners [925]): a harness follow-up adds 1965.
  No `fasth3-gap-row` in this task (switch off by default; the default-on follow-up records beyond-list 0.405).
- Kit added: `tt-project/t1965/gate1965.py` (a2 against a1: same bytes, on clips stepped on the device, saving >= 0.1 s; prints `GATE {json}`),
  `tt-project/t1965/finish1965.sh` (gate, then `land1965.sh`: `ttp push` from the land worktree, `landed:` note; log
  `/home/smarton/fasth3/data/t1965/finish.log`), `tt-project/t1965/mkresult.py` (writes run 7885's result.json:
  `python3 mkresult.py landed <sha12> '<GATE json>'` or `waiting`; a later run changes `RUN` in it to its own run folder).
- Job a2 (the A/B on the exact land head d2770f22abba): submitted as blx04 broker job 041 at 06:00:21 PST (try 24), about 250 s of running.
  `$TTP_RUN_DIR/t1965-a2.rc` appears when the chain ends.
- Exact next step: when `t1965-a2.rc` is 0: `ttp detach t1965-land -- bash tt-project/t1965/finish1965.sh` (absolute path), read
  `t1965-land.rc`, `finish.log`, `land.log`; then `python3 tt-project/t1965/mkresult.py landed <sha12> '<GATE json>'`; remove the
  land worktree `tt-project/worktrees/t1965-land` and branch `ttp/t1965-land`; `tp-commit --check`.
- 06:10 PST: job a2 runs as broker job 041 (started 06:10:09 PST). Coordinator update (order o954, voice clips with first + last lose
  the voice, for tasks 1946/1947/1952/1959/1964/1966): nothing changes here (switch off by default, off byte-identical); acked; the
  hand-off says so and puts the voice forms behind that bug's fix in the other-cells follow-up.

## State at 06:20 PST (after the 8th compaction)

- Job a2 (blx04 broker job 041, the exact land head d2770f22abba, 06:10-06:15 PST, exit 0): gate passes. All 17 clips
  byte-equal to job a1's, all 8 switch-on clips stepped on the device, denoise 6.638 -> 6.367 s (0.271 s saved), clip
  8.53 -> 8.22 s at host load 23-31, 1350 MHz. The GATE line is in `tt-project/t1965/gate-a2.json`.
- Landing: started 06:15 PST, detached as `t1965-land` in run 7885 (`finish1965.sh`: the gate again, then
  `land1965.sh`: `ttp push` from the land worktree, then the `landed:` note). Outcome: run 7885's `t1965-land.rc`
  and `/home/smarton/fasth3/data/t1965/land.log` (`land: landed <sha>`).
- Hand-off: `python3 tt-project/t1965/mkresult.py landed <sha12> "$(cat tt-project/t1965/gate-a2.json)"` writes the
  final result.json (with the chat message) into the run's own folder; `mkresult.py waiting` writes the wait on the
  landing. After the landing: remove worktree `t1965-land` and branch `ttp/t1965-land`.
- Order o954 (the voice bug): nothing changed here for it; the switch is off by default and off is byte-identical.

## Landed, 06:18 PST

- `ttp push` exit 0: [d2770f22abba](https://github.com/tenstorrent/tt-metal/commit/d2770f22abba) is the tip of
  ltx-rt (fast-forward from a4828ebf596f). The `landed:` note is posted. Land worktree and branch removed.
- Final hand-off written with `mkresult.py landed d2770f22abba "$(cat tt-project/t1965/gate-a2.json)"` (status done,
  outcome landed, `no_push`, the cells, 6 follow-ups, the chat message). Nothing is left for this task.
