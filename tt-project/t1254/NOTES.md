# Task 1254: notes (state at 13:40 PST 12-03, run 4616)

Rule: /home/smarton/fasth3/private/flicker-17/vae/RULE-VAE17.txt (written 11:45 PST, before any decode; never rewritten).
Result files: /home/smarton/fasth3/private/flicker-17/vae/ (rows-<stage>.txt, look-*.png, diff-*.png, map-*.png).
Table: /home/smarton/fasth3/private/flicker-17/vae/TABLE-VAE17.txt. Sections 1 (S) and 2 (R7), the why and the
departure are written and final (run 4616). Still to write: section 3 (R), section 4 (L), the KEY LINES V/D/F/X
and the STATE line (remove it).
Data: /home/smarton/fasth3/data/t1254/ (S, R7, L, R: saved single decodes, frames, read-<stage>.json and .log).

## Running

`chain1254` (detached from run 4616 at 13:20 PST, after the host power cycle of 13:16 PST killed run 4595's):
`fasth3-cpu bash tt-project/t1254/chain.sh`, decodes L then R and runs `read1254.py` after each.
Log and rc: tt-project/state/runs/4616/chain1254.log and .rc.
Wait: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4616/chain1254.rc`.
L: decodes 00 and 01 were saved before the reboot (20 min each at 1344x768) and are reused; decodes 02 and 03
run from 13:20 PST, then read L, then R (encode, 7 small decodes, read). Expected end 14:20 PST, at the latest 14:45.
The chain is resumable: saved decodes are reused. After another reboot: start it again with the same command
(`ttp detach chain1254 --cores 4 --mem-gb 24 --resumable -- tt-project/harness/bin/fasth3-cpu bash
tt-project/t1254/chain.sh`).
read1254.py's L stage has not run yet (reviewed by eye in run 4616: luma is float32, joins and pair read as the
rule says); its first run is in the chain.

## Read so far (lossless frames; 448x256)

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

## Next step

When the chain's rc exists: read rows-L.txt and rows-R.txt (grep the verdict lines: `against`, `the step:`,
`first-pass`, `stand out`, `Joins`, `->`, `export share`; cut long lines at 300, never print `D per frame`),
look at diff-L.dev-L.cpu.png, look-L.dev.png, look-L.cpu.png, look-R.rt.png and the maps (map-*-x32-half.png);
a `FAILED: read` line in the chain log: fix read1254.py (temp file + mv) and rerun that read through fasth3-cpu.
Then fill sections 3 and 4 and the KEY LINES of TABLE-VAE17.txt (V, D, F, X, export shares, Departures),
`ttp obligation receipt o413`, and the hand-off (message = the answer for the chat, V/D/F/X first).
