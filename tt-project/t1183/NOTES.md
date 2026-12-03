# Task 1183: ErosMax full (v1n) at 20 and 30 steps on the hedgehog start frame

Order o426 (message id 2385). No push: renders, a rule, a page and notes only.

## Finished in run 4335 (18:20 PST 2026-12-02)

Result: NEITHER ARM PASSES. Both S20 and S30 are SOFT by RULE.txt. No further arm (the spec's stop condition).

- One device job: **blx04 job 307** (broker log `/var/log/tt-device-broker/2026-12-03_012515_307.log`), submitted
  17:25 PST, ended 18:06 PST, completed, exit 0, 235.4 s on the device (load 78.6 s, S20 render 67.2 s, S30 render
  69.6 s). Both arms kept; `proof.json` passes all 11 checks for each.
- Chain `chain1183` ended 0 (`s2030.done`); it exported both clips and queued one `ttp notify` at low per clip.
- Whole-frame sharpness share at frames 0 / 8 / 16 / 24: S20 0.90 / 0.86 / 0.86 / 0.88, S30 0.89 / 0.86 / 0.85 /
  0.82, C50 0.86 / 0.83 / 0.82 / 0.79, E 1.16 / 1.26 / 1.24 / 1.22. Line a (E minus 0.15) fails at all four frames
  for both arms; line b (store sign) fails too; the crops of the hedgehog's face show the blur against E.
- Written by hand in run 4335: `steps-20-30/BYEYE.txt` (an AI read the sheets and crops) and
  `steps-20-30/CONCLUSION.txt`. Then `post1183.py table page` was rerun: `steps-20-30/index.html` embeds both.
  `RULE.txt` unchanged (`sha256sum -c RULE.sha256` OK).
- Ledger: #7041 (data folder `/home/smarton/fasth3/data/t1183`, ends 2026-12-04), #7042 (result folder, kept).
- No weight-cache leaf was built. Nothing is left running.

## Where things are

- Result folder: `/home/smarton/fasth3/private/erosmax-full-ref/steps-20-30/` (RULE.txt, proof.json, TABLE.txt,
  BYEYE.txt, CONCLUSION.txt, index.html, clips/, diff/, crops/, read/, tcrop/, lossless/, measure/).
- Rerun a post stage: from `/home/smarton/fasth3/data/t1183/tmp`,
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1183/post1183.py <stage>...`
  (stages: refs export proof measure diff crops tcrops table page).

