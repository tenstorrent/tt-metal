**Flash 10 s text, LoFi attention on more forwards: both new arms hold the picture rule on all three seeds, and both miss the VBench line on two of three. Nothing is turned on; your look at the pairs decides (message id 1701).**

Setup: 1344x768, 6 forwards, seeds 44 / 42 / 43, same noise per seed, tree ltx-rt [d9649bb06011](https://github.com/tenstorrent/tt-metal/commit/d9649bb06011). Arms: stock; C = LoFi on forwards 5,6 (task #1693's arm); E = 4,5,6; F = 3,4,5,6. Judged per seed, only by the rule written before the renders.

| cell | result |
|---|---|
| e-picture | pass: the rule holds on seeds 44, 42, 43 |
| f-picture | pass: the rule holds on seeds 44, 42, 43 (more content differs from stock, see below) |
| e-vbench | miss: holds on seed 44 only |
| f-vbench | miss: holds on seed 44 only |
| seconds | stock 13.86 s; C 13.23 (saves 0.63); E 12.89 (saves 0.97); F 12.55 (saves 1.31) |

**Seconds** (yyz2-d30u08, steady clips, two blocks per arm; 1-minute host load 6.3 to 11.2 over the job, block means 6.4 to 9.5)

| arm | s a clip | saved | gap to 8.0 s |
|---|---|---|---|
| stock | 13.86 | | 5.86 |
| C (5,6) | 13.23 | 0.63 | 5.23 |
| E (4,5,6) | 12.89 | 0.97 | 4.89 |
| F (3,4,5,6) | 12.55 | 1.31 | 4.55 |

- A LoFi forward takes 1.71 s against 2.04 s dense, so each added forward saves about 0.33 s.
- Reconcile for E: 3 x 2.053 + 3 x 1.713 = 11.30 s of forwards, plus 1.59 s for the rest (decode 1.38 s) = 12.89 s.
- Named by the rule: dense forwards inside the LoFi blocks read 17 ms slower than in the stock blocks (over its 10 ms line), so the savings are if anything understated.
- Earlier A/Bs agree: task #1693 measured C at 0.64 s saved, task #1686 forward 6 alone at 0.18 to 0.22 s.
- Open cuts toward 8.0 s after F: LoFi on forwards 2 and 1 would save about 0.33 s each by the same arithmetic (an estimate, not measured, and the picture cost grows toward the first forward). The rest of the gap sits in the forwards themselves (10.9 s of F's 12.55 s) and the decode (1.38 s); nothing else in the clip is over 0.1 s.

**Picture rows against stock** (seeds 44 / 42 / 43)

| row | E (4,5,6) | F (3,4,5,6) |
|---|---|---|
| luma PSNR, worst frame | 38.8 / 38.6 / 37.1 dB | 28.6 / 29.2 / 28.2 dB |
| frame PCC | 0.9982 / 0.9983 / 0.9976 | 0.9803 / 0.9849 / 0.9809 |
| audio cosine | 0.948 / 0.988 / 0.982 | 0.864 / 0.795 / 0.954 |
| flicker, arm against stock | 9.98 vs 10.28, 5.35 vs 5.55, 3.15 vs 3.17 | 9.55 vs 10.28, 5.33 vs 5.55, 3.17 vs 3.17 |
| background ratio (line: at most 1.10) | 1.08 / 1.06 / 1.02 | 0.94 / 1.01 / 0.96 |
| seed reads over the allowance | 0 | 0 |

PSNR, PCC and audio cosine are a first pass only. F's lower values say more content differs from stock (sign text, clothes on a mannequin, a lamp); no line of the rule is broken.

**VBench against stock** (imaging quality; the line is at most 0.004 lower)

| arm | seed 44 | seed 42 | seed 43 |
|---|---|---|---|
| C (task #1693) | -0.0028 holds | -0.0056 miss | -0.0058 miss |
| E | -0.0039 holds | -0.0078 miss | -0.0069 miss |
| F | -0.0032 holds | -0.0136 miss | -0.0078 miss |

Motion smoothness stays within 0.001 of stock on every seed and arm. The imaging-quality loss grows with each added forward (forward 6 alone in task #1686: 0.003 to 0.004).

**By eye** (my blind read of the pairs; yours is the one that counts): E looks the same as stock, down to the sign text. F has the same flicker, sharpness and background steadiness, with small content changes; neither side looks better.

**Audio on its own**: no clipping and no silent stretch in any clip; RMS level within 0.3 dB of stock, peaks within 0.7 dB. No person has listened to it.

**Background by the sheet's stricter word**: on seed 44 the still share drops from 0.18 (stock) to 0.12 (E) and 0.11 (F), which the sheet words "outside"; C did the same in task #1693 (0.11), and the sheet warns the still share is noisy on fast-camera text clips. Seeds 42 and 43 are inside. The word is sensitive to the export: the same E seed-44 pair read from the device job's own mp4 exports keeps 0.77 of the still share (inside) with ratio 0.995, against 0.66 and 1.079 from the exports made from the frames.

**Conclusion**: the largest set of LoFi forwards that holds the picture rule is 3,4,5,6 (F), saving 1.31 s a clip. By the VBench line no set holds on three of three seeds, not even C. So this is a proposal with the pairs, not a landing, and no default changed.

**Look folder**: `/home/smarton/fasth3/private/flash-look-1210b` on blx04: 9 clips, 12 pair files (stock left, arm right, labelled, difference videos under the colour videos), `rows/` with every table above, a README with prompts, seeds, commit and render times, and `clips/scene2/` with the second scene's 8 clips.

**Second scene** (slow sideways tracking shot along a brick wall, seeds 44 / 42; a data read that re-judges nothing)

| arm | background ratio | still share, stock against arm | sheet word |
|---|---|---|---|
| C (5,6) | 0.96 / 0.88 | 0.905 vs 0.896, 0.912 vs 0.896 | inside / inside |
| E (4,5,6) | 0.99 / 0.96 | 0.905 vs 0.898, 0.912 vs 0.903 | inside / inside |
| F (3,4,5,6) | 1.03 / 0.92 | 0.905 vs 0.906, 0.912 vs 0.905 | inside / inside |

The wall is as steady as stock's in every arm; the camera moves 7.8 and 7.6 px a frame on both sides. These rows are read from the device job's own mp4 exports on blx04, not from exports made from the frames as in the first scene: the frame packs (1.7 GB) did not cross the tunnel from yyz2-c21u08, which refuses connections. By the cross-check above the source moves a ratio by about 0.08, so read them to that. No pair files or difference videos were made for this scene.

Not done: the toolkit trim (stagebuild1700.sh, the LightX2V and HyperFlow branches in drive_flash1700.py, task #1634's hedgehog path and words in rows1700.sh and qual1700.sh) is still to do; no verdict here used those branches. Device jobs: 3 of the 4 allowed, each under 600 s.
