# Task 1383: finish the latent-time smoothing read of the ErosMax pulse (CPU only)

Rule (never rewrite): `/home/smarton/fasth3/private/erosmax-pulse-filter/RULE-FILTER.txt`, LATENT SPACE section,
sha256 9c28fc9ae32d7380384c9828ceb8225b36b02aa28cb6749d139751e5e1a609fe (checked unchanged 18:15 PST 12-05; the
latents `/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.rows.npy` are on disk).
No device job, no ssh, no push, no PR, no change to the tree. `no_push` in every hand-off.

## Jobs (run 4972, started 2026-12-05 PST; both `ttp detach`, CPU through harness/bin/fasth3-cpu, one after the other)
1. `lat1383` (pid 4164232, started 18:15 PST): `tt-project/t1377/run-latent.sh` as it is: decodes lz25, then lz50
   (28 sign-text tiles each, 78-86 s a tile), then the read. Log and rc:
   `tt-project/state/runs/4972/lat1383.{log,rc}` (log times are UTC). Expected end about 19:30 PST.
   Outputs: `/home/smarton/fasth3/data/t1377/lz{25,50}-text.{yuv,json}`,
   `/home/smarton/fasth3/private/erosmax-pulse-filter/{rows-latent.json,TABLE-LATENT.txt}`.
2. `latb1383` (pid 518668, started 18:27 PST): `tt-project/t1383/run-b.sh`. It waits on this task's fasth3-cpu lock
   until lat1383 ends (checked: it sits in `flock 8`), exits 3 if there is no TABLE-LATENT.txt, then runs
   `leaves1383.py text`, `decode`, `leaves`. Log and rc: `tt-project/state/runs/4972/latb1383.{log,rc}`.
   Expected end about 20:15 PST.
   - `text`: sign-text window extras for own, lz25, lz50 and the device decode (calibration row): N_prev, N_next
     (phases 4,8,12 and 6,10,14 over far), hair and edge detail (lx1321.bands), PSNR / PCC / mean difference against
     own, a still check, the same on serving's export settings (esrv) of the tile-only frames, a 4x pair.
     -> `private/erosmax-pulse-filter/TABLE-LATENT-EXTRA.txt`, `rows-latent-extra.json`, `latent-b/*-text-esrv.mp4`,
     `latent-b/pair-text-4x-own_lz25_lz50.mp4`.
   - `decode`: ONE more decode, the leaves tiles (tile rows 1-2, columns 0-1) of the picked arm: the weakest arm that
     is "worth 3 seeds" in rows-latent.json, else lz50. Writes the valid box only (x 0..384, y 256..576, where these
     tiles alone equal the full decode): `latent-b/<arm>-leaves-crop.{yuv,json}` (384x320 yuv420p, 119 frames).
   - `leaves`: that crop against the DEVICE decode of the unsmoothed latents
     (`/home/smarton/fasth3/data/t1340/device-own-119.yuv`; no CPU decode of these tiles is on disk). Leaves window
     (0,270,192): pulse rows and detail. HEAD box x 256..384, y 320..480 (the hedgehog's head; fixed from the device
     decode's motion map before any arm existed; mean frame change 11.8 grey levels there, 0.63 on the leaves): detail,
     PSNR, and a ghost fit arm[t] = c0 ref[t] + c_prev ref[t-4] + c_next ref[t+4] + offset (share = (c_prev+c_next)/sum).
     -> `private/erosmax-pulse-filter/TABLE-LATENT-B.txt`, `rows-latent-b.json`, `latent-b/crop-head-2x-f*.png` (3),
     `latent-b/crop-leaves-2x-f*.png`, `latent-b/pair-leaves-head-2x-own-device_<arm>.mp4` (left unsmoothed, right arm).

## What is known before the arms (smoke runs of the read, 18:26 PST, reference data only)
- Text window, CPU decode own: L 1.187, plain 0.633, R 1.874, R_far 1.83, N_prev 0.96, N_next 0.96, F 0.825.
- Device decode of the same latents on the text window: L 1.199, plain 0.650, R 1.844, F 0.844; lap 1.012, hair 1.014,
  edge 1.009 of own; PSNR 51.0 dB, mean difference +0.12. So the device decode stands in for the CPU decode as the
  unsmoothed reference within about 1-2 % on these rows (the error bar of TABLE-LATENT-B's ratios).
- own after esrv export of the tile-only frame: L 0.871, plain 0.340, R 2.57, F 0.541.
- Leaves window, device decode: L 1.048, plain 0.459, R 2.28, R_far 2.24, N_prev 1.02, N_next 0.90, F 0.650.
- Read check: a synthetic pixel mix 0.5 f[t] + 0.25 f[t-4] + 0.25 f[t+4] of the reference gives ghost share 0.500 and
  head hair 0.49 / edge 0.52 of the reference, and its 2x head crop shows a double outline. (Smoke files deleted.)
- The venv has no scipy: the gaussian of `bands` is a numpy copy of scipy's (reflect, truncate 4).
- The background-stability tool (`/home/smarton/fasth3/private/background-stability/TOOL`, t990/bgstab.py) needs whole
  clips of dense and arm; tile decodes cannot feed it. The still check and bg_vs_own columns are the stand-in; say so.

## Next step (the reading wake; a new run folder; keep it short)
1. `cat` once each: TABLE-LATENT.txt, TABLE-LATENT-EXTRA.txt, TABLE-LATENT-B.txt (private folder). If latb1383 failed,
   quote the last 20 lines of its log and its first error line; the answer can still be given from TABLE-LATENT.txt.
2. Judge lz25 and lz50 by the rule's LATENT SPACE section: "worth 3 seeds" only when R < 1.3 with plain <= 0.633,
   F <= 0.825 and lap >= 0.9 of own; else a miss. One seed, one window cannot pass by itself. Neighbour frames:
   N_prev, N_next and the phases lines. Detail cost: lap_rel, hair_rel, edge_rel. First pass: PSNR / PCC rows
   (reported, never a drop). Look at the 2x head crops (Read the PNGs) and name the look "an AI look"; no statement that
   a person watched the clips.
3. One `ttp note "ROWS ..."` (at most 900 chars) with the rows and the reading.
4. `/home/smarton/fasth3/private/erosmax-pulse-filter/ANSWER-LATENT.txt`: holds or misses by the rule, with the rows.
   If an arm holds: the device pair it needs (3 seeds; fur detail on BOX=100,330,320,240 MARGIN=16 beside TT Console's
   row 2.39 / 2.45 / 2.31, flicker, pulse ratio on text and leaves, background kept by the background-stability tool,
   a look at moving content) and where the change would sit: ahead of the VAE decode in the H3 pipeline of
   origin/ltx-rt (name the file and lines from a read of the tree; the pixel-side place is `write_clip_part` /
   `_crossfade_uint8` in models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py), with its seconds per clip
   (a 3-tap mix of 61 latent frames on the host: estimate from a numpy timing, say it is an estimate). Build nothing.
5. tp-commit this file; `tp-commit --check` lists none of mine; result.json `done` with `message` = the chat answer
   (PST, task links, spend from `ttp task FastH3 show 1383 --json`), cells lz25 / lz50 / answer, `no_push`.

## Spend
Run 4972: about $5.3 at the hand-off (18:30 PST). Stop at $12 of task spend.

## Run 4979 (19:14 PST 12-05): woken early by a task update, no new order; nothing to read yet
- lat1383 still runs: lz25 decoded 18:54 PST (28 tiles, 2323 s, `/home/smarton/fasth3/data/t1377/lz25-text.yuv`);
  lz50 at 12 of 28 tiles at 19:09 PST, 73 s a tile, so its end and the read (TABLE-LATENT.txt) about 19:33 PST.
- latb1383 still waits on the CPU lock behind it; end about 20:15 PST (conservative 20:30 PST).
- Nothing was started, stopped or changed in this run. The next step above stands as written; same probe:
  `ttp detach --check tt-project/state/runs/4972/lat1383.rc tt-project/state/runs/4972/latb1383.rc`.
- Spend: $4.85 recorded before this run, about $0.9 in it.

## Run 4985 (12-05 19:15-19:40 PST)

- lat1383 ended rc 0: TABLE-LATENT.txt and TABLE-LATENT-EXTRA.txt are written (private folder).
  Verdict by the rule's LATENT SPACE line (R < 1.3, plain <= 0.633, F <= 0.825, lap >= 0.9 own): lz25 MISS
  (R 1.79, plain 1.055, F 1.320, lap 1.021), lz50 MISS (R 1.70, plain 2.089, F 2.616, lap 1.059).
  L at the starts rises 1.19 -> 1.89 -> 3.56; N_next 0.96 -> 1.18 -> 1.47; hair 1.00 / 1.04, edge 0.99 / 0.92.
- latb1383 failed rc 1: `AssertionError: (0, 352, 256, 512)` at leaves1383.py:172: my BOX and HEAD reached past
  the leaves tiles' valid box. Fixed: BOX (0,352,256,512), HEAD (256,352,320,480). Checked on the reference
  only (device decode): head frame change 11.26 grey levels (old box 11.83), leaves 0.63: still a moving region.
- latc1383 (run-c.sh: decode of lz50's leaves tiles, then the leaves/head read) started 19:33 PST, pid 1064079,
  log and rc in state/runs/4985/latc1383.{log,rc}. Expected end 20:10 PST, conservative 20:25 PST.
- ANSWER-LATENT.txt is written for the text window (misses). Milestone note posted. The ROWS note is NOT posted yet.

### Next step (the wake; keep it short, task spend ends at $12, about $8.9 used at this hand-off)
1. `cat state/runs/4985/latc1383.rc; tail -c 1200 state/runs/4985/latc1383.log`. Not 0: quote the last 20 lines
   and the first error line, say the leaves/head add-on did not run, and finish from the text rows.
2. `cat /home/smarton/fasth3/private/erosmax-pulse-filter/TABLE-LATENT-B.txt` (capped), Read the three
   latent-b/crop-head-2x-f*.png and one crop-leaves-2x-f*.png: ghosting on the head or not, as "an AI look".
3. Append a "LEAVES AND HEAD" section to ANSWER-LATENT.txt (say the head box was narrowed to x 256..352 for the
   tiles' valid box, before any arm number of that region) and add its files to FILES.
4. One `ttp note "ROWS ..."` (<= 900 chars): own / lz25 / lz50 text rows, leaves row, head ghost share, both MISS.
5. tp-commit NOTES.md; `ttp obligation receipt o497 "<evidence>"`; result.json `done` with `message`, `cells`
   (lz25, lz50, answer), `no_push`, `tried`, spend from `ttp task FastH3 show 1383 --json`.

## Run 4989 (12-05 20:04-20:20 PST): the read is finished, task done
- The 20:00 PST update (leaves1383.py uncommitted): it was already committed as 36fac8dd87f2; `tp-commit --check`
  at 20:05 PST listed nothing.
- latc1383 ended rc 0 (20:04 PST). TABLE-LATENT-B.txt: leaves lz50 against the device decode R 2.28 -> 1.61,
  plain 0.46 -> 1.64, F 0.65 -> 2.06, N_next 0.90 -> 1.30: MISS. Head (moving) lz50: PSNR 23.0 dB, PCC 0.926,
  edge 0.67, hair 1.69, ghost share 0.307 (c0 0.679, c_prev 0.141, c_next 0.160; rms after fit 14.1 of 17.7).
  2x crops (an AI look, frames 29, 72, 93): doubled spikes and eyebrow, colour faults in the eye; leaves frame
  close to the reference, a little softer.
- ANSWER-LATENT.txt has the LEAVES AND HEAD section and the new files. ROWS note posted 20:15 PST (897 chars).
- Verdict: lz25 MISS, lz50 MISS by the rule's LATENT SPACE section (sha256 9c28fc9a..., unchanged at 20:05 PST).
  No arm holds: no device pair, no place in the tree, nothing built. No follow-up from this task.
- Nothing of this task still runs (lat1383, latb1383, latc1383 all ended). No device job, no ssh, no push.
- Spend: $8.76 recorded before this run, about $1.5 in it: about $10.3 for the task.
