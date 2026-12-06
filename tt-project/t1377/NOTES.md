# Task 1377: decode-side test of the pulse at latent-frame starts (CPU only)

Rule (written 2026-12-05 17:21 PST, before any clip or number; never rewrite):
`/home/smarton/fasth3/private/erosmax-pulse-filter/RULE-FILTER.txt`
sha256 9c28fc9ae32d7380384c9828ceb8225b36b02aa28cb6749d139751e5e1a609fe.
No device job, no push, no PR. `models/tt_dit/utils/video.py` unchanged.

## Files
- `filter1377.py` make | rows | table: pixel arms A25, A375, A50 (one frame changed per latent-frame start) and
  C17, C25 (cross-fade over the start, two frames changed) on the lossless clips of task 1360, seeds 42-44.
- `run-pixel.sh`: make, rows, table in one fasth3-cpu process. Detached as `pix1377` in run 4959.
  Outputs: `/home/smarton/fasth3/data/t1377/` (filtered yuvs, esrv and esrvs mp4s; expires 12-12, ledger #7456),
  `/home/smarton/fasth3/private/erosmax-pulse-filter/{make.jsonl,rows.jsonl,TABLE.txt}`.
- `latent1377.py` decode | read, `run-latent.sh`: LZ25 and LZ50 (latent-time kernel before the authors' decoder,
  one pass 6 Euler seed 44, sign-text tiles, 37 latent frames). Detached as `lat1377` in run 4959; about 1 h a decode.
  Outputs: `data/t1377/lz{25,50}-text.yuv`, `private/erosmax-pulse-filter/{rows-latent.json,TABLE-LATENT.txt}`.
- `pairs1377.sh [ARM...]`: same-noise pairs into `private/erosmax-pulse-filter/pairs/` (full at 1280 px, sign text 4x,
  leaves 4x).

## Where a filter would sit (read of origin/ltx-rt 17a93d75a765)
`models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py`, `write_clip_part` / `_crossfade_uint8`: the host-side
join of decoded chunks, on uint8 planar frames, where the output frame index (`start + k`, so t mod 17) is known, for
batch and streamed clips alike. The export (`models/tt_dit/utils/video.py`) only sees frames.

## State
See the end of this file.

## State at 17:52 PST 2026-12-05 (run 4959, after the 17:16 PST power cycle)
- Coordinator update 17:32 PST: the one question left is whether the VAE decode makes the pulse from smooth
  latents (decode-made) or the model's latents carry it (latent-carried). End at $25 of task spend or at the reading.
- Filter test (original spec) is done: RULE-FILTER.txt (sha 9c28fc9a...), TABLE.txt, rows.jsonl in
  /home/smarton/fasth3/private/erosmax-pulse-filter/. None of the five arms passes on 3 seeds (two passes 8+3,
  seeds 42-44). 3-seed mean R text / leaves, lossless: U 1.60 / 1.96, A25 1.34 / 1.64, A375 1.18 / 1.45,
  A50 0.79 / 0.90 (pulse moves to the next frame: N_next 1.09 / 1.34), C17 1.40 / 1.76, C25 1.10 / 1.37.
  As served (esrv): U 1.93 / 2.11, A25 1.23 / 1.34, A375 0.94 / 1.00 (N_next 1.31 / 1.71), A50 0.59 / 0.64
  (N_next 1.57 / 2.02), C17 1.51 / 1.75, C25 1.14 / 1.27 (R_far 1.09 / 1.44; text holds all four lines, leaves miss).
  Cost of any arm: D_chg 0.977-0.997, F 2-8 % lower, host blend 0.19-0.35 s per 10 s clip. 8-bit rounding to nearest
  leaves +-1 grey-level steps alone, so weak arms do less than the arithmetic says; the tree's join fade dithers.
  Not run: VBench, pairs (pairs1377.sh), dithered arms, latent-time smoothing (lat1377 stopped at 17:46 PST with
  4 of 28 tiles of lz25, no row read).
- RULE-DECODE.txt (sha256 15027dd29db0636cc49a32229bc41c6c31bf938d273f1a1c8bb6b700e6c21bc5) written 17:45 PST before any
  number of the new test (its header says 17:47). Bands on S = P(still round trip) / P(own clip): <= 0.40
  latent-carried, >= 0.60 with R >= 1.3 decode-made; overall needs two scenes.
- Job still1377 (ttp detach, started 17:46 PST): encstill1377.py run; about 12 min a window; order ex4-text (from
  task 1340's file, done), ex2-w1 (448,384), ex6-w1 (576,0), ex4-leaves (0,270), ex2-w2 (640,0). Per window
  /home/smarton/fasth3/data/t1377/still/<tag>.json; the table with the rule's words is rewritten after each:
  /home/smarton/fasth3/private/erosmax-pulse-filter/TABLE-DECODE.txt. Resumes (finished windows are skipped).
- Spend (ttp task FastH3 show <id> --json, spent_usd): 1320 $42.76, 1330 $17.75, 1340 $20.19, 1360 $22.18,
  1365 $11.48; this task $2.57 before the reboot plus run 4959 (about $12 at this hand-off).
- Known for the answer (task 1340, scene 1 text): clip P 0.537-0.554, R 1.81-1.87; still round trip P 0.184, R 1.36
  (S 0.33-0.34); repeated latent R 1.20 and straight line R 1.21 with plain 3.1 against 0.63 (no smooth video).
  Card row (task 1342, /home/smarton/fasth3/private/blur-cardref/table-cardpulse.txt): 1.54 / 1.59 / 1.52.
- Where a decode-side filter would sit: write_clip_part / _crossfade_uint8 in
  models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py (uint8 planes, frame index known, _fade_thresholds dither).

## Next step (final wake, keep it under $5)
1. cat TABLE-DECODE.txt (one read). OVERALL line is the rule's word.
2. ttp note "ROWS ..." (at most 900 chars) with the rows and the word.
3. ANSWER.txt in the private folder; tp-commit NOTES; ttp obligation receipt o496 and o497.
4. result.json done: message = the chat answer (PST, task links, no person watched the clips), spends above,
   no_push, followups (background-stability tool /home/smarton/fasth3/private/background-stability/TOOL in any quality spec).

## Final state (run 4969, 2026-12-05 18:10 PST): task ended at the reading
- still1377 finished rc=0 (5 windows of 5). TABLE-DECODE.txt, by RULE-DECODE (sha checked, unchanged):
  OVERALL "cannot be decided": only scene ex4 counts (text S 0.34, leaves S 0.26, both latent-carried); the picked
  windows of ex2 and ex6 move (m 34-42) and the clips show no pulse there (R 1.03-1.25), so they are not counted.
- Lean, beside the rule's word: latent-carried. The VAE alone makes P 0.116-0.184 grey levels (R 1.36-1.51) from an
  exactly still video in all 5 windows; the hedgehog clip carries P 0.537 / 0.577, 3-4 times that. With the VAE's
  share removed, R' = (L - P_still) / plain = 1.53 text / 1.93 leaves.
- No second still-background scene is on disk (every lossless start-picture clip in the task data folders is ex4), so
  the rule cannot be decided from disk. Deciding it: one lossless ErosMax start-picture clip of a second scene with a
  still background (a device render, not this task's), then `encstill1377.py` (add the scene to SCENES; about 12 min CPU).
- ROWS note posted 17:58 PST (877 chars). Pairs made by pairs1377.sh (C25 and A375, seeds 42-44; 18 files) in
  /home/smarton/fasth3/private/erosmax-pulse-filter/pairs/. Answer: /home/smarton/fasth3/private/erosmax-pulse-filter/ANSWER.txt.
- Not done: VBench (no arm passed the first pass), latent-time smoothing LZ25 / LZ50 (stopped, no row read).
- Nothing detached is left running. No device job, no ssh, no push.
