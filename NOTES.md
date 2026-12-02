# Task 1136 notes (darkening from frame 0, LightX2V 4 and HyperFlow 8, base H3)

State at 02:55 PST 2026-12-02 (run 4123). No code change on this branch yet (head 81d383b479ef + notes commits).

## Where things are
- Rule: /home/smarton/fasth3/private/darkening/RULE.txt (never rewrite; its header time is 8 min late: written 01:17 PST).
- Output folder /home/smarton/fasth3/private/darkening/: step1-fits.txt, step1-dark.txt, step1-main-align.txt, stage-a.txt,
  stage-b.txt, stage-b-native.txt, authors-lx.txt, size-448-twin.txt. To come from the after-job reads: device-lx.txt,
  device-hf.txt (+ .json), stage-e-lx.txt, stage-e-hf.txt, clips/, sheets/.
- Scripts: tt-project/t1136/ in the project root (tp-commits up to 8d45894cae4c): fit1136.py, stage_a/b/e/f.py,
  drive_t1136.py, run1136.sh, chain1136.sh, after1136.py, after1136.sh, method1136.py (copy of task 1124's method).
- Data: /home/smarton/fasth3/data/t1136/ (out/lx, out/hf hold the device clips; stage_e_lx, stage_e_hf the CPU decodes).

## Found so far (frame 0 Y as stored against the start picture; faithful copy 0.859 x + 16)
- Step 1: main and ltx-rt, both models, 1344x768: gain kept (0.86), an even loss of about 2 stored levels
  (M2 0.858-0.863 x + 13.7-13.9). Main's "0.827 x + 17.8" was the fit's crop against a stretched picture, not a gain loss.
- (a) export step: faithful. (b) authors' VAE alone on CPU: mean -1.0 at 448x256, -0.8 on native-scale crops.
- (c) CPU part of our encode path: no move. (d) from code: frame 0 is decoded from the model's own latent 0.
- Authors' LightX2V on CPU, 448x256: mean -1.8, no drift. Our HyperFlow on device at 448x256 (task 1124's job 114):
  mean -3.7, drifts to -6.1 at frame 120; like-for-like check waits for the authors' HyperFlow reference
  (/home/smarton/fasth3/data/t1124/ref-ex4-hf, about 04:30 PST).
- Working conclusion: mostly the model's own (VAE round trip about 0.8-1.0 + the transformer's copy), unless the
  device stages show a port part. Candidate to test: rounding in the device RGB to YUV kernel (stage f).

## Running
- blx04 broker jobs 132 (LightX2V, chain c1136lx) and 133 (HyperFlow, chain c1136hf), submitted 02:29 PST, tree
  e1d48ddcc360 default path, seed 44, arms a (plain), b (chained from a), c (+2 lift), d (chained from c, +2), f (+3).
  2 of 3 jobs used. State: tt-project/t1136/c1136{lx,hf}.{state,log,results,done}.
- Detached after1136 (run 4123): waits for both chains' .done, then per label after1136.py (facts, fits, drift, method
  forms, clips, sheets, stage f) and stage_e.py (device encode and decode against the authors' VAE on CPU).
  Ends by writing tt-project/t1136/after1136.done. If it died with the run: relaunch
  `ttp detach --idle-ok "waits on the blx04 broker" --step none after1136 -- bash tt-project/t1136/after1136.sh`
  (finished parts are kept: clips and CPU decodes are skipped when present).

## Next steps
1. Read c1136{lx,hf}.results and device-{lx,hf}.txt, stage-e-{lx,hf}.txt; a failed job: last 20 log lines + first error.
2. Stage table: (a) export, (b) VAE, (c) encode, (d) rows, (e) device decode, (f) device YUV; sum against step 1's -2.
3. Port part found (e or f off the CPU by more than 0.5 level): fix on a branch rebased onto origin/ltx-rt
   (tip b6a097564b9a at 02:40 PST), exact-id CPU tests, review, ttp checks --target origin/ltx-rt, one device job left.
   None found: report it as the model's own, with the lift arms c, d, f as a measured proposal (not landed).
4. Authors' HyperFlow reference when it exists: fit1136.py png .../ex4-first-448x256.png <frames dir> 0 1 2 4 8 24 120 123.
5. REPORT.txt and the note for main in the output folder; result.json message = the full answer for the chat;
   obligation receipts o421 and o413; remove scratch /tmp/tmp.oeqakyRaKQ; tp-commit --check.
