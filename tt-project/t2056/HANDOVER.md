# Task 2056: hand-over notes for the serving project (working file)

Sent: the Flash note only, to sulphur at 01:54 PST 12-17, note id d17e77e39ec8e072 (on the coordinator's 01:53 PST
word that ltx-rt-mac's look at Flash is in). NOT sent: the HyperFlow and LightX2V notes; each waits for the
coordinator's word on ltx-rt-mac's look at that model's seam and hair pictures (message ids 7077, 7080). luma lines are read on raw clips; the serving host corrects them
for users.

Shared facts (all three models)
- Key: `H3_VAE_TILE_OVERLAP=32` in the worker's env at load (unset = 64 as today). Nothing else changes.
- Lowest ltx-rt commit: https://github.com/tenstorrent/tt-metal/commit/91179de6a19a (12-05; from it on
  `policy.vae_tile_overlap` returns the forced key for every job). The key itself is older
  (https://github.com/tenstorrent/tt-metal/commit/86f0e94e2667 of 11-27,
  https://github.com/tenstorrent/tt-metal/commit/a55b182e028f of 11-28). No other fix is needed.
- The served tree has it: `git merge-base --is-ancestor 91179de6a19a 0f426385c2fe` exits 0 (so do 86f0e94e2667,
  a40c38868afc, db64696263a9, a55b182e028f); 0f426385c2fe is the ltx-rt tip. The blx04 jobs here ran that tree; the
  lane pair jobs of HyperFlow and LightX2V ran task 2054's export of d6bd9cd803a3 (same decode code, same key).
- Serving never pinned the key off for these workers (ltx-server head 0bb90e63eec, read only): `h3.py:273`
  `EROS_V1_VAE_ENV = {"H3_VAE_TILE_OVERLAP": "32"}` is applied in `config.py:2488` only where the base weights are
  the ErosMax V1 files; no line sets 64 or unsets the key for `h3-fast`, `h3-hyperflow` or the Flash modes.
  Two places of yours touch the key at a model switch and need the same care: `hotswap.py:437,520-530` sets it on
  the live VAE at a swap, `worker.py:8072-8090` unsets it on a switch away from ErosMax V1. With the key in the
  worker env for these models, a switch away must not leave them at 64.
- Warm: one decode at overlap 32 per clip shape before served clips. The decode is not traced; the first decode at
  32 compiles its programs (Flash: 1.39 s with 44 program cache misses against 1.22 s steady; HyperFlow 1.33 s
  against 1.20 s). No denoise trace is dropped by the change (0 dropped trace lines, 0 cache misses on timed clips).
- Undo: unset the key.

## Flash voice + picture (6 forwards, 10 s 1344x768; blx04)

MISSED LINE, stated first: line 4, hair band at frame 0 against the start picture, seed 42: overlap 32 reads 0.0110
below overlap 64, the bar written before the clips was 0.0077 (64's own seed SD). Seeds 43 and 44 hold. The other
lines hold; under the rule of message id 3135 this went on to the 10 at once job with the miss reported, on three
checks: VBench on the CPU scorer (subject 0.91290 against bar 0.90960, background 0.94084 against 0.94015, motion
smoothness 0.99466 against 0.99451), the seam and worst-frame looks, and the 2x hair crops at frames 0 and 8 on
seeds 42-44 (no visible loss). Pictures and both arms' clips: /home/smarton/fasth3/private/t2056/flash/
ltx-rt-mac's look (01:52 PST 12-17): clean on seeds 42, 43, 44 (no hair or beard loss at frames 0 and 8 or in
sampled motion; no seam on any seed); seed 42's measured miss stands and the look alone does not clear it.

- Single clip (job 325): decode 0.203 s less a clip at 32.
- 10 at once (blx04 broker job 341, 10 timed clips an arm after one untimed): decode 1.418 s at 64 (1.410-1.423),
  1.219 s at 32 (1.205-1.235): 0.199 s less. Device seconds a clip 16.573 at 64, 16.439 at 32 (0.134 s less: the 32
  arm ran second, its denoise read 0.054 s and its encode 0.015 s slower at a higher host load, which is not the
  change). 6 forwards, 0 program cache misses on timed clips, AICLK 1350.
- against Console: not measured in this task (unverified); the matched Console baseline comes from task 2058
- Worker types: the Flash voice + picture form (references; today 64 because jobs with references pass no weights).

## HyperFlow `h3-hyperflow` (8 forwards, start picture, 10 s 1344x768; pair on the yyz2-c21u08 lane, 8 at once on blx04)

- against Console: not measured in this task (unverified); the matched Console baseline comes from task 2058
- Lines: every written line holds on seeds 42-44, no missed line. Luma PSNR of 32 against 64: 44.43 / 44.22 / 44.15 dB. Seam, own luma, widest step at 32's column borders 1.007 / 1.009 / 1.021 x 64 (bar 1.10); seam on the difference 1.224 / 1.339 / 1.481 at the column borders and 1.633 / 1.730 / 1.500 at the row borders (bar 2.48); detail and hair band against the start picture at frames 0, 8, 24, 120: 32 is not below 64 on any seed; background 1.000 / 0.972 / 0.972 x 64 (the window leaves the moving subject out; camera 0.006 px a frame pair); VBench on the CPU scorer: subject 0.96939 against bar 0.96588, background 0.95477 against 0.95068, motion smoothness 0.99220 against 0.99204; sound equal. Looks: no seam at 32 that 64 lacks, hair crops alike. Luma within 0.093 grey level.
- Single clip (yyz2-c21u08, seeds 42-44, 1-minute host load 6-9): decode 1.394 s at 64, 1.201 s at 32: 0.193 s less a clip (per seed 0.206 / 0.181 / 0.192). Whole clip 20.314 against 20.138 s.
- 8 at once (blx04 broker job 352, 8 timed clips an arm after one untimed (not 10: both arms were kept in one 600 s job, which fits 8 timed clips an arm at 8 forwards); host load 37-52 at 64, 30-39 at 32): decode 1.440 s at 64 (1.426-1.448), 1.241 s at 32 (1.238-1.246): 0.198 s less. Device seconds a clip 20.826 at 64, 20.791 at 32 (0.035 s less; denoise 18.536 / 18.577 s and encoder 0.430 / 0.558 s are not the change). 8 forwards, 0 program cache misses on timed clips, AICLK 1350.
- Pictures and both arms' clips: /home/smarton/fasth3/private/t2056/hf/
- Worker type: `h3-hyperflow`.

## LightX2V `h3-fast` (4 forwards, start picture, 10 s 1344x768; pair on the yyz2-c21u08 lane, 10 at once on blx04)

- against Console: not measured in this task (unverified); the matched Console baseline comes from task 2058
- Lines: every written line holds on seeds 42-44, no missed line. Luma PSNR of 32 against 64: 44.10 / 44.08 / 44.13 dB.
  Seam, own luma, widest step at 32's column borders 1.008 / 1.007 / 1.003 x 64 (bar 1.10); seam on the difference
  1.589 / 1.494 / 1.355 at the column borders, 2.042 / 2.172 / 2.071 at the row borders (bar 2.48); detail and hair
  band against the start picture at frames 0, 8, 24, 120: 32 is not below 64 on any seed; background swim 0.996 /
  0.996 / 1.002 x 64 (the window leaves the subject out; camera 0.008 px a frame pair); luma within 0.06 grey level;
  VBench on the CPU scorer: subject 0.96664 against bar 0.96620, background 0.95243 against 0.94958, motion
  smoothness 0.99106 against 0.99092; sound equal. Looks: no seam at 32 that 64 lacks, hair crops alike.
- Single clip (lane, host load 7-10): decode 1.399 s at 64, 1.193 s at 32: 0.206 s less; whole clip 11.145 against
  10.946 s.
- 10 at once (blx04 broker job 349, 10 timed clips an arm after one untimed, host load 41-47 at 64 and 37-44 at 32):
  decode 1.438 s at 64 (1.417-1.447), 1.232 s at 32 (1.218-1.250): 0.206 s less. Device seconds a clip 11.649 at 64,
  11.377 at 32 (0.272 s less; 0.062 s of that is the encoder reading slower in the 64 arm at the higher load, which
  is not the change). 4 forwards, 0 program cache misses on timed clips, AICLK 1350.
- Pictures and both arms' clips: /home/smarton/fasth3/private/t2056/lx/
- Worker type: `h3-fast`.
