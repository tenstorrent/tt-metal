# t914 notes (H3 VAE decode: tile overlap 32 and LoFi decoder matmuls)

Code: branch ttp/t914-h3-vae-decode-tile-overlap-32-and-lofi-d, head b536d7a455f (both switches, off by default;
env H3_VAE_TILE_OVERLAP=32, H3_VAE_DECODER_MM_FIDELITY=lofi). Base origin/ltx-rt 006e48b30d3.

## Device chain (launched 20:01 PST 11-27, detached as chain914)
- `chain914.sh`: line `dump` (run914.sh dump: HyperFlow 2 seeds at 243 frames, latents to
  /home/smarton/fasth3/data/t914/lat, done marker lat/done), then line `vae` (run914.sh vae: default, o32, lofi,
  both arms on the 5 t792 10Eros latents and the HyperFlow ones; planes to out/<arm>/planes/<clip>.npy, timings to
  out/results.jsonl; done marker out/done, or out/done.eros when the dump failed). At most 3 jobs that did work.
- Result lines: chain914.results; rc in chain914.done; job logs /home/smarton/fasth3/data/t914/out/batch-*/run.log.
- The vae job also runs the code branch's device test of the packed spare columns once: out/stitch.rc, stitch.log.
- 6 s clips are the first 9 chunks (47 latent frames) of the 10 s latents: no 6 s latents were saved. Say so.

## Next steps once chain914.done exists
1. Read chain914.results; a failed job: last 20 log lines and first error line before naming a cause.
2. `ttp detach post914 -- tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t914/post914.py first mp4 vblist sheet`
   (first.json, mp4s and 2x seam crops in /home/smarton/fasth3/private/vae-cuts-sheet, vb914.list, index.html).
   A rehearsal on t792's o64/o32 planes is in /home/smarton/fasth3/data/t914/rehearse (post914r.log in run 3311).
3. `ttp detach vb914 --idle-ok "waits on exabox Slurm jobs" -- tt-project/harness/bin/fasth3-score --list tt-project/t914/vb914.list`
4. Verdict per cell (VBench not worse than default plus a look at the crops; seams fail), out/verdict.json, sheet again.
5. Passing cells on by default for exactly that model and length (off switch kept), note to sulphur, checks
   (`ttp checks --target origin/ltx-rt`), opus ponytail review, result.json; after landing
   `fasth3-gap-row vae-decode <saved s> <commit> 914`.

## 20:12 PST 11-27: steps 2 and 3 above now run by themselves
`after914.sh` (detached as `after914` in run 3311, `--idle-ok`) waits for chain914.done, then runs post914.py
(first mp4 vblist sheet) through fasth3-cpu and the VBench list through fasth3-score. Its exit: 0 all ran, 3 the vae
line left no finished decode set, 4 the chain never ended, 5 post914 failed. The wake starts at step 1 (read
chain914.results and after914.log), then step 4.
The rehearsal of post914.py on t792's o64/o32 planes ended rc 0 (about 7 min for 10 clips and 20 crops). Its 2x
stills show a faint vertical step on flat sky in both arms (seed 4, dunes): the default at its own tile edges, overlap
32 at column 415, 1.39x the default's step. Judge it on the real planes at 1x and 2x.

## 23:37 PST 11-27: relaunched after the host reboot (booted 23:15 PST 11-27)
The reboot killed chain914 and after914 (run 3311) before the vae job was ever submitted (28 refused tries: other
FastH3 jobs first, then the broker's recovery). Done before it: dump.1 = broker job 977, completed, 2 HyperFlow latents
in lat/ (lat/done). Both scripts run again, same commands, detached in run 3368 (chain914.rc, after914.rc there).
chain914.sh now has MAXRAN=2, so with job 977 it stays at 3 jobs in all. Next wake: step 1 (chain914.results,
state/runs/3368/after914.log), then step 4 on. Budget left at this hand-off: about $6.9 of $50.

## 06:55 PST 11-28: device part done, first pass read, scoring sent to exabox, head rebased
- Device: broker job 006 (23:38-23:48 PST 11-27, exit 0), all four arms, 5 10Eros + 2 HyperFlow latents; stitch.rc 0.
- Decode wall, 3 repetitions each, host load about 70 (results.jsonl): 10 s default 1.286/1.288/1.292, o32
  1.122/1.126/1.110, lofi 1.192/1.193/1.192, both 1.033/1.036/1.050; 6 s default 0.813/0.808/0.808, o32
  0.716/0.720/0.724, lofi 0.757/0.753/0.749, both 0.669/0.671/0.670. Saved at 10 s: o32 0.17, lofi 0.10, both 0.25 s;
  at 6 s: 0.09, 0.05, 0.14 s. Device part at 10 s: 0.73 default, 0.58 o32, 0.70 lofi, 0.58 both (13 -> 11 passes).
- First pass against the default decode (first.json): o32 45.1-52.8 dB (worst frame 40.6), PCC >= 0.99952; lofi
  38.5-43.5 dB (worst frame 36.2), PCC >= 0.99890; both 37.9-43.1 dB (worst frame 35.7), PCC >= 0.99865.
  Worst column step default vs o32 at 10 s: 1.42/1.42, 1.67/1.74, 1.74/1.72, 2.73/2.74, 1.93/2.05, HyperFlow
  1.10/1.13, 1.56/1.57: the arm's strongest step is within 6% of the default's own.
- Look at 2x stills (default left, arm right; 4 of 140 crops read): o32 s4 column 415 shows a faint vertical step on
  flat sky, the same kind and strength as the default's own step in the same crop; o32 s1 (water) no seam; lofi s0 no
  difference; lofi s2 (flat grey, its strongest difference) a soft shading change, no seam or pattern. Motion crops
  (.mp4) not judged yet.
- VBench: 11 of 56 clips scored by after914 on blx04's places (still running, run 3368). A second driver sends the
  rest to exabox: `vb914x` in run 3460 (fasth3-score --exabox --list; the two lists skip each other's clips).
- Code: head rebased onto origin/ltx-rt b8c2bb48649 as 7916a5730bb (one import conflict in pipeline_minimax_h3.py,
  both sides kept; py_compile only: the worktree has no ttnn build of the new base, so the CPU tests run in
  `ttp checks --target origin/ltx-rt`).
- Default-on design, open: both switches are read once when the pipeline builds the VAE (pipeline_minimax_h3.py
  about line 1143), so a per-length default needs the decode to pick the overlap per request; a per-model default
  does not. Decide with the verdict.
## Next (standard wake, once vb914x ended)
1. `grep -c '^VB ' /home/smarton/fasth3/data/t914/vb/*.log`; table per arm x cell against default (5 seeds).
2. Verdict per cell, out/verdict.json, sheet index.html with the VBench table and verdicts.
3. Passing cells on by default, note to sulphur, `ttp checks --target origin/ltx-rt`, opus ponytail lane, hand-off.

## 07:35 PST 11-28 (run 3466): scoring environment rebuilt, scoring relaunched in order, look continued
- vb914x (exabox) ended rc 75: no exabox node took a scoring job for 900 s (a06u08 no longer in bh_wan_machines).
  Nothing was scored there.
- after914 ended rc 1 at 07:11 PST: 44 clips 'failed to execute .../t707/vbench_env/bin/python.fasth3-score'. Cause:
  task 975's disk clean-up (run 3465) deleted /home/smarton/fasth3/data/t707/vbench_env at 07:08 PST as a finished
  task's venv. It is the shared scoring environment of every task. Rebuilt at the same path by
  `tt-project/t914/vbenv-rebuild.sh` (through fasth3-cpu, rc 0, 07:16 PST): the package list equals the 11-27 list
  (tt-project/exabox/remote/score-requirements.txt), guard installed. Marker left: data/t707/KEEP-vbench_env.md.
- Scoring now: `score914.sh` detached as vb914l in run 3466 (one clip at a time on blx04's places, about 20-45 min a
  clip): list a = o32, both, lofi at 10 s 10Eros (15 clips), then list b = o32 6 s, lofi 6 s, the HyperFlow 10 s arms,
  both 6 s, default and arms HyperFlow 6 s (29 clips). Markers vb/list-a.done, vb/list-b.done. 12 default clips were
  scored before (10 10Eros, 2 HyperFlow 10 s).
- Table: `python3 tt-project/t914/vbtab914.py` (paired by seed against the default; `worse` under -0.005 mean
  difference, this task's own reading of "not worse"; writes out/vbtab.json). Run it again as clips finish.
- Look (default left, arm right), 10 stills and 2 frame strips read so far of 140 crops: o32 at 10 s s0 (snow), s3
  (kitchen, also at 6 s), s2 row (portrait): no seam, no difference to see. o32 s4 (sky) in motion (5 frames of
  crops/o32_eros10_s4_col.mp4, strip in data/t914/look): the default shows its own faint vertical steps in the sky,
  o32 shows a fainter one at its own edge: the same kind, not stronger. both s3 (window), s4 (sky): no seam.
  both s2 (grey wall) in motion: no seam or pattern; a soft shading patch at the crop's right edge in one frame.
  LoFi's own `_diff` crops for s1, s3, s4 are not read yet.
- Code: rebased onto origin/ltx-rt c4776d4f357, head 5a6965d040a, no conflict. CPU tests still not rerun (they run
  in `ttp checks --target origin/ltx-rt`).
## Default-on design for the next wake (per model at VAE build; the pipeline's model is fixed per process)
- policy.py (beside SOL_PRESETS, line 90): a table of the passing cuts per preset, e.g.
  `VAE_DECODE_CUTS = {"10eros-max": {"tile_overlap": 32, "matmul_fidelity": "lofi"}}` (only what passed), and a
  resolver (env, preset) -> (overlap or None, fidelity or None): a set env value wins.
- pipeline_minimax_h3.py lines 1143-1147 (the VAE build): take both from the resolver with `self._sol_preset()`
  (line 3568; "10eros-max" by the transformer file's stem).
- Off switch: `H3_VAE_TILE_OVERLAP=64` must give the old path exactly: pass None, not 64 (vae_minimax_h3.py:337 turns
  the spare-column packing on whenever an overlap is passed; the default arm of job 006 ran with nothing set).
  LoFi's off value: the name `math_fidelity_from_env` takes for the decoder's old fidelity (check it; test both).
- A cut that passes at one length only: the overlap would have to be picked per request in `decode`
  (vae_minimax_h3.py:1594 and :337); LoFi is fixed when the decoder is built. Then land what passes at both lengths
  and report the other with an `open condition:` line.
- Test: the 10Eros-Max preset resolves to the passing cuts and any other model to none, the off switches give
  None; it must fail on the base (run it there too, command and result in self_check).
## Next (standard wake once the 25 10Eros arm clips have a VB line, or vb914l ended)
1. `python3 tt-project/t914/vbtab914.py`; read 3-4 more crops (lofi `_diff` s1, s3, s4; one 6 s o32).
2. Verdict per cell; default-on per the design above; `ttp checks --target origin/ltx-rt`; opus ponytail lane.
3. Note to sulphur with the setting and numbers; hand off for review; after landing
   `fasth3-gap-row vae-decode <saved s> <commit> 914`. HyperFlow rows (second-model-check) come with list b.

## 07:25 PST 11-28: hand-off of run 3466 (waiting on scoring)
- Clock: the section above labelled 07:35 PST was written about 07:20 PST (my estimate ran ahead); the rebuild ended 07:16 PST and vb914l started 07:17 PST as logged.
- Look, 5 more stills (default left, arm right): lofi_eros10 s1 (sail, sky), s3 (kitchen, out of focus), s4 (sunset sky); o32_hf10 s0 column (snow); both_eros10 s1 column (blue sky). No seam and no visible difference in any; the flat skies show the same faint banding on both sides. Total read: 15 stills and 2 motion strips of 140 crops. Not read: 6 s crops other than o32 s3, the hf6 crops, the lofi clips in motion.
- At 07:24 PST: 12 of 56 clips scored (default only), vb914l running, no rc file yet.
- Wake when the 25 10Eros arm clips (o32, lofi, both at 10 s; o32, lofi at 6 s) have a VB line: `python3 tt-project/t914/vbtab914.py`, then "Next" above. The task budget is used up: the wake needs budget.

## 08:12 PST 11-28 (run 3480): scoring relaunched after the host reboot (booted 07:59 PST 11-28)
- The reboot killed vb914l: 13 of 56 clips scored (12 default, o32 eros10 one seed: within 0.002 of the default on 3 rows).
- `score914.sh` now feeds fasth3-score chunks of 5 unscored clips (list a, then b) without --local, so each chunk
  takes exabox when its connection is up (it was down at 08:15 PST) and blx04's places otherwise. Detached as vb914c
  in run 3480 (log and rc there); marker vb/all.done. Relaunch after a reboot: the same command, it resumes.
- Wait probe: `bash tt-project/t914/vbwait914.sh` (0 once the 25 10Eros arm clips have a VB line, or vb914c ended).
- Then: sections 'Next' and 'Default-on design' above, unchanged. No verdict yet, nothing on by default.

## 2026-11-28 10:30 PST (run 3504): overlap 32 on by default committed, waiting on VBench

- Branch head cc8a3b03376 on origin/ltx-rt 955a0ebe2aa (two code commits). `policy.VAE_DECODE_CUTS = {"10eros-max": {"tile_overlap": 32}}`:
  10Eros-Max (v1t, v1tm), text and image jobs; off switch `H3_VAE_TILE_OVERLAP=64`. LoFi stays the env switch
  `H3_VAE_DECODER_MM_FIDELITY=LoFi` until its verdict (add `"matmul_fidelity": "LoFi"` to the table if it passes at 6 s and 10 s).
- Review (opus, on the diff): no block. Nits 1 (empty env value) and 2 (`is None`) fixed; 3 (unused `matmul_fidelity` key) kept
  for the LoFi landing; 4 (the encoder-tiles test only checks the attribute) open.
- `ttp checks --target origin/ltx-rt`: 4 of 4 passed on 2c897f94de0e; rerun started on cc8a3b03376 (a comment line removed after `ttp slop`).
  The checks collect none of my tests. By hand (h3-host-tests.sh recipe: PYTHONPATH=harness/checks:harness/checks/subproc,
  --noconftest -p fasth3_ltx_unit_fixtures) on test_sol_schedule + test_vae_decode_stream: all pass on the head; the 9 new or
  changed cases fail with the base's sources (no `_vae_decode_cuts`, no `decode_tile_overlap`).
  tests/unit/test_minimax_h3_mm_fidelity.py cannot run here: the root python_env's ttnn lacks SDPAProgramConfig kwargs (6 older
  tests fail the same way).
- Commits need `SKIP=isort,prefer-expect-error,check-models-do-not-import-tests` (hooks fail on lines not mine).
- VBench: 17 of 56 clips scored. o32 at 10 s, 5 seeds against default: background_consistency -0.0061 mean (seed 0 alone -0.0250,
  seeds 1-4 -0.0029..+0.0013), imaging_quality -0.0002, motion_smoothness 0.0000, subject_consistency 0.0000. Seed 0 is rescored
  for both clips first in list A (the VBench env was rebuilt between the two scores).
- Scoring: `vb914.fa.list` (27 lines) and `vb914.fb.list` (23 lines) run as two detached `fasth3-score --py tt-project/t979/vbbatch979.py`
  jobs of run 3504 (vb914fa, vb914fb), queued behind other tasks at 10:26 PST. The old one-clip chain (score914.sh) ends after
  both_eros10_s0. Exabox scoring is not usable (fasth3-score's node list is stale).
- Next: once `vbwait914.sh` passes: `python3 tt-project/t914/vbtab914.py`, verdict for overlap32-eros-6s and -10s
  (if seed 0 repeats -0.025 in one env, look at that pair in motion first), sheet with the VBench table, `ttp note --to sulphur`,
  hand off for the landing; after it lands `fasth3-gap-row vae-decode 0.17 <commit> 914`. LoFi and both cells follow when fb ends.

## 2026-11-28 12:30 PST (run 3533): verdict out, nothing on by default, the switches land off

- VBench: all 56 clips scored (`vbtab914.py`, `out/vbtab.json`). Background stability: 42 pairs through task 990's tool
  (`bg/pairs.txt`, `bg/rows.jsonl`, `bg/viz/`, table `bgtab914.py`; seed 2 has no textured background: 6 rows invalid).
- Rules (set before the results): VBench worse when mean (cut - default) < -0.005; swim outside when a seed of the cut is above
  the default's highest seed of the cell by more than the tool's noise (1% at stride 12, 8% at stride 4); look: seam or swim.
- Verdict (`out/verdict.json`, on the sheet `/home/smarton/fasth3/private/vae-cuts-sheet/index.html`):
  - overlap32-eros-10s FAIL: background_consistency -0.0061 (seed 0 -0.0250, same on rescoring); seed 4 swim 0.461 -> 0.544 (1.18x).
  - overlap32-eros-6s FAIL: background_consistency -0.0053 (seed 0 -0.0235); seed 4 swim 0.295 -> 0.303.
  - lofi-eros-10s FAIL: VBench inside (bc -0.0025, iq -0.0030 and lower on all 5 seeds); seed 4 swim 0.461 -> 0.740 (1.61x; 1.60x
    in `both` too). Weak measurement (fast drone shot, mask 1% of the frame on the horizon, stride 4), but repeated in both arms.
  - lofi-eros-6s: numbers pass (bc -0.0024, iq -0.0025; swim ratios 1.00, 1.07, 1.07, 0.96, none above the default's highest seed).
    HELD off: the 6 s clips are the first 9 chunks of the 10 s latents, and the part that fails at 10 s comes after 6 s, so the
    6 s pass is no evidence that LoFi is safe on a fast camera; the fidelity is also fixed at the VAE build for every clip length,
    so a 6 s-only default needs a per-request switch that has not run on a device. Gain 0.05 s.
  - both-eros-10s FAIL (bc -0.0051, seed 0 -0.0274; swim 1.60x on seed 4). both-eros-6s (extra) fails swim (0.310 over 0.295).
  - HyperFlow (2 seeds): overlap 32 clean (VBench within 0.0005, swim ratios 1.00-1.02); LoFi bc +0.017, iq -0.002, swim +5% at 6 s.
- Look this run: `look/fd_*` (fdiff.py): LoFi seed 4 at 10 s and seed 1 at 6 s, overlap 32 seed 0 at 10 s: nothing visible at 1x;
  the 16x time-mean difference shows the tile grid for overlap 32 and a sky shading change for LoFi.
- Seed 0's VBench drop with overlap 32 is not explained (the per-frame breakdown job bc914 was stopped unrun: study).
- Code: the overlap-32 default commit cc8a3b03376 is NOT landed; kept as tag `t914-overlap32-default-not-landed`. Branch head is the
  switch commit alone, rebased on origin/ltx-rt 1422dcc51df: a55b182e028 (both switches off; 190 added lines). Host tests 93 passed;
  the 8 new cases fail on the base's sources. `ttp checks --target origin/ltx-rt`: 4 of 4 passed on a55b182e028f.
  `ttp push --detach` queued 12:20 PST: marker `tt-project/state/pushes/t914-20261128-201955-1332126.json`.
- Not done, by the verdict: `fasth3-gap-row vae-decode` (nothing saved in serving).
- Timing split (job 006, host load 66-78): device part at 10 s 0.734 default, 0.580 overlap 32, 0.699 LoFi, 0.581 both; at 6 s 0.434,
  0.370, 0.425, 0.349. Host joining (readback_join) 0.306, 0.401, 0.295, 0.311 at 10 s: load dependent. So LoFi's own gain is
  about 0.035 s at 10 s and 0.01 s at 6 s, not the 0.10 / 0.05 s of the wall numbers; default wall 1.289 = device 0.734 + readback
  0.075 + joining 0.306 + blend 0.026 + 0.148 not split by the job's timers.
