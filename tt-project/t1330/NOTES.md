# Task 1330: CPU test of a longer VAE chunk overlap against the chunk-start jump (ErosMax sign-text wobble)

Order o497 (message id 3131, queued on 3193). No tree change, no device job. `no_push`.

## Result (08:05 PST 2026-12-05, run 4866): MISS, the task is done

- Verdict by the rule: MISS for overlap 3 and overlap 4. Dated lines added to
  `/home/smarton/fasth3/private/erosmax-wobble-overlap/RULE-OVERLAP.txt` (sha256 now d22c2a953d3e...).
- Read on frames 0-50 of the one-pass 6 clip (3 of 14 chunks of the sign-text window; the leaves window was not
  decoded), not on the whole clip. Change per frame on the sign-text window from frame 25 on, old flicker scale:

  | arm | lossless | x264 | x264 + sharpen | chunk-start frames 34, 35 (lossless) | PSNR to overlap 2 |
  |---|---|---|---|---|---|
  | device decode (float join) | 0.944 | 0.551 | 0.667 | 1.85, 1.74 | 51.2 dB |
  | CPU, overlap 2 (today) | 0.938 | 0.538 | 0.658 | 1.77, 1.71 | - |
  | CPU, overlap 3 | 3.326 (+255%) | 3.225 | 3.491 | 12.9, 15.5 | 27.8 dB |
  | CPU, overlap 4 | 5.349 (+470%) | 5.386 | 5.831 | 14.9, 15.7 | 26.0 dB |

  Stored Y, lossless: 0.801, 2.856, 4.585. Rows: `early-read.json`, `early-export.json` in the private folder.
- Why: the decoder scales its time positions to the length of the decode (`MiniMaxH3VideoRotaryPosEmbed` in the
  authors' `autoencoder_kl_minimax_h3.py`: `2 * (arange(0.5, size) / size) - 1`), so 8 or 9 latent frames sit at a
  spacing it was not trained at (always 7 latent frames). The frames of the longer tail come out dark and blurred
  (`text-window-f32-36-ov2-ov3-ov4.png`: frames 32-36, rows overlap 2, 3, 4).
- Check that the damage is in the decode, not only in the join (08:07 PST, `early-ov4.sharp.mp4` against
  `early-ov2.sharp.mp4`, sign-text window, stored Y, frames 17-50): the frames outside the 13-frame fade (17k+13 to
  17k+16) differ from today's decode too, 33.5, 28.6, 25.2 and 23.3 dB, and are 4 grey levels brighter; inside each
  group of 4 frames the distance grows frame by frame; frame 17k is 32 levels darker (85.5 against 117.8). The join
  itself is the authors' own `_decode` and `_blend` with `token_drop` 2 and 1 (their formulas give the 9 and 13 frame
  fades). The cause above is read from the code and this pattern; it was not tested apart.
- The ceiling of any overlap or join change, whole device clip, lossless, old scale, sign-text window: chunk-start
  frames (17k, 17k+1) 1.76, other latent-frame starts (17k+5, +9, +13) 1.39, plain frames 0.77, F 0.995. Frames 17k
  and 17k+1 are latent-frame starts in either decode (each chunk's first latent frame holds one picture), so only the
  part above the other latent-frame starts can go: 0.043 of 0.995 = 4.4% (leaves window 3.1%). The rule needs 10%.
- The chain `chain1330b` was stopped at 08:01 PST with `ttp detach --stop` (the remaining 11 chunks, about 6.5 h of
  CPU, could not change the verdict). `early1330.py` made the export rows on the 51 frames.
- Clean-up: `/home/smarton/fasth3/data/t1330` removed, machine change 7388 closed. Kept for a look in the private
  folder: `early-ov2.sharp.mp4`, `early-ov4.sharp.mp4` (51 frames, serving's export with the sharpen), the PNG,
  `time.json`, `tile-seconds.txt`, `SHA256.txt`.
- What is left of the wobble (proposals in the hand-off, none started): the pulse at every latent-frame start
  (5 of 17 frames; 0.226 = 23% of F: 18% at the level of the other latent-frame starts plus the chunk start's own
  4.4%), whose source (model's latents or the VAE's decode) is not known; the plain
  frame-to-frame change (77% of F); the sharpen (0.116).

## State before (07:20 PST 2026-12-05, run 4844)

- stop-check: done, go. Task 1320's jump (frames 17k, 17k+1) on lossless frames is 10.3% of the sign-text F on
  the one-pass 6 and one-pass 4 clips (0.1038 of 1.0089), 6.6% on the two-pass clip. Not under 10%.
- Rule written before any decode: `/home/smarton/fasth3/private/erosmax-wobble-overlap/RULE-OVERLAP.txt`
  (sha256 9ff176cc81c6...; only dated lines may be added). Pass = sign-text F on lossless frames down 10% or more
  against this task's own CPU decode at today's overlap, leaves F not worse by more than 3%. Verdict on the
  one-pass 6 clip (`v1t-ex4s-10-f6-eu-s44` of task 1320).
- The chain `chain1330b` runs detached (started 07:03 PST): log and rc in
  `tt-project/state/runs/4844/chain1330b.log`, `.rc`. Restart it with
  `ttp detach --step none --resumable --idle-ok "..." <name> -- tt-project/t1330/chain1330.sh`; it goes on where it was
  (regions already in `/home/smarton/fasth3/data/t1330/reg/` are skipped).
- Timing (host load average 90-100 from other jobs): one tile took 142.5 s at 7 latent frames, 107.2 s at 8 and
  200.4 s at 9 (`time.json`, `tile-seconds.txt` in the data folder). 168 tile decodes at about 150 s: about 7 h.
  The sign-text window is done first (about 3.5 h, near 10:45 PST): the `interim text` stage posts a `ttp note`
  with F at the three overlaps and the percent change against the rule's 10%. The chain should end near 14:30 PST.
- The `time` stage's check of the unpack passed: the CPU tile at today's overlap against the device's float-join
  frames reads 51.1-51.9 dB.

## What the chunk scheme is

Authors' `AutoencoderKLMiniMaxH3` and the tree's `temporal_minimax_h3.py` agree: chunks of 5 latent frames, each
decode takes 5 + overlap latent frames; today overlap = 2 latent frames (`token_drop` 3), so 14 decodes of 7 latent
frames (28 pixel frames: 3 pad, 17 kept, 5 faded into the next chunk's first 5, 3 unused). Frame 17k is all from the
previous decode's tail; frame 17k+1 is 80% tail.
Longer arms: overlap 3 (`token_drop` 2: decodes of 8 latent frames, fade over 9 frames) and overlap 4 (`token_drop`
1: decodes of 9, fade over 13). Latent frames decoded per 10 s clip: 98 today, 112 (+14.3%), 126 (+28.6%).
The decoder is a ViT with full attention over all tokens of a tile, not causal: each overlap needs its own decodes,
and 8 or 9 latent frames are outside the length the decoder was trained at.

decode-cost (estimate, no device job): on the measured 1.28 s device decode of the 10 s clip, +0.18 s and +0.37 s
if time is linear in latent frames; up to +0.39 s and +0.83 s if attention (square of the tokens) dominates.

## How the CPU test runs (`ovl1330.py`, `chain1330.sh`)

- A full-frame CPU decode is 28 tiles a decode (task 1254: 20-46 min each on 4 threads). Only the two tiles (one
  above the other) that hold each window are decoded: sign-text window (1150,300,192) = tile rows 1-2 x column 6;
  leaves window (0,270,192) = rows 1-2 x column 0. 14 decodes x 4 tiles x 3 overlaps = 168 tile decodes (the first
  plan, the 2 x 2 group of 336 tiles, would have taken about 14 h).
- What the pair leaves out (the self-test measures it on random tiles): the pair's stitch equals the whole frame's
  stitch at x 1152-1344 (text) and x 0-176 (leaves). The sign-text window's first 2 of 192 columns (x 1150, 1151)
  lack the left neighbour tile's share of 3.1% and 1.6%; the leaves window's last 16 columns (x 176-191) lack the
  right neighbour's share of 0 to 18.75% (the tile's own pixels stand in, `stitch_pair`). The same in all three
  arms. Say this beside the table.
- Correction made in this run: the VAE's spatial ratio is 16 (not 8). A 256 px tile is 16 x 16 latents; tile starts
  y 0,160,336,512 (overlaps 96,80,80) and x 0,176,352,528,704,896,1088 (overlaps 80,80,80,80,64,64).
- Stages: `time` (one tile at 7, 8, 9 latent frames: seconds, and PSNR against the device's frames as a check of the
  unpack), `dec text`, `interim text` (window rows from the float join, written to
  `private/erosmax-wobble-overlap/interim-text.json`, a `ttp note` with the three rows), `dec leaves`,
  `interim leaves`, `frames` (the CPU regions pasted into task 1320's device float-join frames, so every arm has
  the same background under the same export), exports (x264 and sharpen), `wobble1320.py read` on both scales,
  `psnr`, `table` (`TABLE.txt`), `sheet` (a PNG of the text window at frames 101-104).
- Data: `/home/smarton/fasth3/data/t1330` (machine change 7388 on blx04, undo `rm -rf` of it).

## Next step as planned in run 4844 (overtaken by the result above)

1. `tail -5 tt-project/state/runs/4844/chain1330b.log`; rc 0 expected. If it stopped, read its last 20 lines and
   start it again (it resumes).
2. Read `private/erosmax-wobble-overlap/TABLE.txt`, `psnr.json`, `interim-*.json`, `/home/smarton/fasth3/data/t1330/time.json`.
3. Judge by RULE-OVERLAP.txt; add a dated verdict line to it (never rewrite).
4. Remove `reg/`, `tiles/`, `ov*.yuv` under the data folder; keep one pair for a look (`ov2.sharp.mp4`,
   `ov4.sharp.mp4`, the sheet PNG, in the private folder). Close change 7388 if the folder is gone.
5. `ttp obligation receipt o497 "<evidence>"`; result.json with `message` (the answer for the chat), cells
   stop-check, ovl-asis, ovl-long-a, ovl-long-b, decode-cost; `no_push`.
   Pass: follow-up proposal for a code task (decode-time `token_drop` in the tree's VAE, with the cost above).
   Miss: what is left of the wobble (the model's own frames 0.160, the sharpen 0.116) as a proposal.
