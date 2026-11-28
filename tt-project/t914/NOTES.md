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
