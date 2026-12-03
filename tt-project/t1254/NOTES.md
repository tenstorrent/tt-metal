# Task 1254: notes (state at 15:05 PST 12-03, run 4634: finished)

Rule: /home/smarton/fasth3/private/flicker-17/vae/RULE-VAE17.txt (written 11:45 PST, before any decode; never rewritten).
Result files: /home/smarton/fasth3/private/flicker-17/vae/ (rows-<stage>.txt, look-*.png, diff-*.png, map-*.png).
Table: /home/smarton/fasth3/private/flicker-17/vae/TABLE-VAE17.txt. All four sections, the KEY LINES V/D/F/X and the departures are
written and final (run 4634). The table before run 4634: /home/smarton/fasth3/data/t1254/TABLE-VAE17.before-run4634.txt.
Data: /home/smarton/fasth3/data/t1254/ (S, R7, L, R: saved single decodes, frames, read-<stage>.json and .log).

## Ran

`chain1254` (run 4616, restarted 13:20 PST after the host power cycle) ended rc 0 at 14:34 PST: L and R decoded and read.
Run 4634 added `check3.py` (the arithmetic of the device's 8-bit join on L's saved decodes) and `strip3.py`
(diff-L.join-L.cpu.png), both run through fasth3-cpu.

## Read (lossless frames)
 (lossless frames; 448x256)

S, the start picture x124 through the authors' VAE (input has no change at all):
- R17 1.73 text, 1.65 leaves, 1.54 grid median (27 of 28 boxes show it); controls 0.93-1.00.
- Profile by t mod 17 (text): 1.50 1.96 0.89 0.89 0.90 1.53 0.86 0.89 0.87 1.49 0.89 0.89 0.91 1.40 0.86 0.88 0.89.
  Phases 0, 1, 5, 9, 13 are up; phase 3 is 0.89 (no excess at 17k+3 in the authors' VAE).
- Strip look-S.rt.png shows it: frames 17, 18, 34, 35 brighter (and 13, 22, 30, 39).
- Excess beside R.in (the authors' HyperFlow CPU clip): 0.70x text, 0.57x leaves ('all of it'), 0.495x grid ('part').
- Export (x264 veryfast crf 17): text R17 3.27 (excess +1.063 against +1.491 lossless), leaves 1.95 (+0.107
  against +0.760), grid 2.08 (+0.093 against +0.455). The export takes most of the frame noise and most of the
  step in leaves and grid, but keeps about 71% of the step on the sharp sign text.
- Joins: J1 1.61 / 1.54, J2 1.73 / 1.65, J3 1.70 / 1.63 against J0 1.73 / 1.65: none falls by 0.15.

R7, the authors' HyperFlow CPU clip from its frame 7 on (107 frames):
- Input: Rold (phases 10, 11) 1.83 / 1.84 / 1.80; Rnew (phases 0, 1) 0.81 / 0.76 / 0.79.
- Round trip: Rnew 1.65 / 1.62 / 1.42; Rold 0.86 / 0.84 / 0.88. The round trip removes the step it was given
  and makes a new one at its own chunk starts. Strips look-R7.in.png and look-R7.rt.png show it.
- Joins on R7: J1 worse (1.82 / 2.00 / 1.70), J2 1.61 / 1.55 / 1.38, J3 1.64 / 1.62 / 1.42: none helps.

Why (the authors' code, autoencoder_kl_minimax_h3.py, encode and decode by clip): 17-frame clips; latent 0 of a
clip holds frame 17k alone, latents 1-4 hold 4 frames each (17k+1..4, +5..8, +9..12, +13..16). Phases 0, 1, 5,
9, 13 are the first frames of latent frames; 17k and 17k+1 are two such starts in a row.

Departure to write in the table: read1254.py prints V 'weak' for S because the text window's rest is 2.038,
just over the stillness line 2.0 meant for inputs ('moving'). S's input never changes; the rule's V test is R17
and the controls, met in all three (1.73, 1.65, 1.54). Read as V = yes, with this said under "Departures".

Unpack check for L: CPU tile of job 366's first decode against the device frames, luma PSNR 49.55-50.88 dB.

R, the authors' HyperFlow CPU clip whole, chunks aligned (448x256):
- Input R17 1.89 / 1.94 / 1.85 (excess +2.133 / +1.331 / +0.919); round trip 1.69 / 1.69 / 1.52 (+1.429 / +0.794 /
  +0.543) = 0.67 / 0.60 / 0.59 x: 'does not add'. The round trip returns about S's step, not the clip's larger one.
- Round trip against input: PSNR 33.24-34.50 dB, D 3.03 (text 5.75, leaves 4.20: first-pass miss, the VAE's own loss).

L, job 366's latents on CPU against the device's frames (1344x768, frames 0-68):
- L.dev / L.cpu / L.join R17: text 1.55 / 1.55 / 1.53, leaves 1.70 / 1.73 / 1.69, grid 1.93 / 2.03 / 1.98. Same step.
- Phase 3: text 1.09 / 0.96 / 1.11, leaves 1.26 / 1.00 / 1.29, grid 1.31 / 1.00 / 1.35: the device's 8-bit join
  (`_crossfade_uint8`, temporal_minimax_h3.py on ltx-rt) adds at 17k+3; the device's arithmetic does not.
- check3.py: 8-bit decodes one level apart on 31-32% of luma pixels; there the joined frame = the earlier decode at
  17k+1, +2 and the later at 17k+3, +4; mean change into 17k+3 is 0.124-0.137 above the float join's.
- Level: L.dev - L.cpu PSNR 49.65-50.96 dB, D 0.418, even in time, along edges, no seam; boxes 14-16 0.55-0.71.
- Joins of L.cpu: J1 worse (1.75 / 2.08), J2 1.51 / 1.66, J3 1.55 / 1.73: none helps.

## Next step

None: the task is handed off done from run 4634 (obligation o413 receipt filed). A fix of the 8-bit join is a
follow-up in the hand-off, not part of this task.
