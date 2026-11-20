# t721: LoFi A/B for the FF up and to_qkv matmuls (10Eros H3), order o80 (user #796)

## Verdict 2026-11-20 12:35 PST (run 2801): both families shelved, nothing lands, no default changed
blx06 broker jobs 924 (ring), 931 (ffup), 938 (qkv), all exit 0, 32 chips before and after, same boot. One arm per
job, sulphur's served env, `MINIMAX_H3_SDPA_MM_FIDELITY=lofi` in every arm, ex1/ex2 x t2v/fl2v x seeds 0-2
(6 clips per mode and arm, warm clip left out), 4 denoise steps per clip, medians.

| arm | t2v ms/step | fl2v ms/step | saved per clip (4 steps) | PSNR vs LoFi-ring | PSNR vs all-HiFi2 |
|---|---|---|---|---|---|
| ring (LoFi ring only) | 1902 | 2261 | - | - | 14.11-23.80 dB (median 19.21) |
| + FF up LoFi | 1856 (-46) | 2216 (-44) | 0.18 s | 15.14-22.52 dB (median 20.04) | 16.15-22.14 dB (median 20.55) |
| + to_qkv LoFi | 1865 (-37) | 2233 (-28) | 0.11-0.15 s | 16.66-21.73 dB (median 19.95) | 14.46-21.63 dB (median 19.40) |

- The ring arm reproduces #702's LoFi clips byte for byte (12 of 12), so the three arms ran the same staged code.
- Stop rule: to_qkv is under 0.15 s per clip (shelved on speed). FF up saves 0.18 s per clip (1.9% of a 9.4 s
  clip), but its PSNR against the LoFi-ring arm is at or below the rejected bf8 range (20-24.5 dB), as is to_qkv's
  (shelved on PSNR). Both shelved: no seeds 3-4, no VBench, no audio judging, no landing.
- PSNR is weak evidence here: the LoFi-ring arm is itself 14-24 dB from all-HiFi2 and passed #707's 5-seed
  judging. So the PSNR does not show FF up is bad; it shows the rule's test cannot clear it, and 0.18 s is too
  little to pay for a 5-seed judging on top of ring LoFi's 0.35 px softening.
- fl2v wall time rose 1.4 s per clip in jobs 931 and 938 against 924, in host stages the flags do not reach
  (image VAE encode 0.22 -> 1.15 s, text encoder 0.49 -> 0.75 s, 0.26 s of denoise outside the steps); t2v did not
  move. The chain's own stop figure (denoise wall time, +0.04 s and -0.01 s) includes that, so the table above
  uses step time. Cause not found; blx06 is shared.
- Results on blx04: /home/smarton/fasth3/data/t720/cmp (table.txt, cmp.json, stills/<arm>_<clip>_side.jpg against
  all-HiFi2 at t=3 s, videos/<arm>/<clip>.mp4), per-clip timings in data/t720/out_<arm>/gen_*.json; job lines in
  tt-project/t721/chain721.results.

## Code
Branch `ttp/t721-10eros-h3-lofi-a-b-for-the-ff-up-and-to-`, one commit ec46c9f81ea on origin/ltx-rt e6de7f07de2:
`MINIMAX_H3_FF_UP_MM_FIDELITY` and `MINIMAX_H3_QKV_MM_FIDELITY`, default HiFi2. Not pushed and not meant to land:
with both families shelved the flags are unused switches. #720 has not landed, so there was nothing to rebase onto
(`git fetch` failed over ssh in run 2801; `ttp landed --task 720` says not on origin/ltx-rt).

## blx06
Ledger #5643 (the staged overlay worktrees/t720, tt-project/t720, data/t720) undone with its recorded undo and
closed 12:27 PST, after checking no process used those paths. The raw frames went with it; the videos, stills and
tables are on blx04.
