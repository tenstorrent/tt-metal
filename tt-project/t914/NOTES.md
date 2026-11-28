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
