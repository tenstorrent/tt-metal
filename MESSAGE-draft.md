**Sulphur 3 at 50 steps: which speed defaults move the hedgehog cut** (task #1187)

conclusion: On seed 44 the cut moves with the accuracy of three matmuls (query/key/value, feed-forward up, attention). It sits at frame 104 when all three run below HiFi4 (tree defaults, and the tree's own off path at HiFi2) and at frame 114, where tt-metal main has it, as soon as any one of them runs at HiFi4. The step cache, the AdaLN precompute and the VAE decoder switch do not act on this request. Seed 42 does not confirm it: no arm has a cut there and the camera moves, so its still windows cannot be read. No change to the default: by the rule written before the clips were opened, the four-off misses (cut at 104 against 114) and the tip's seven-off itself misses against main on one window (0.209 against 0.12; the line is 0.20). The pairs below are a proposal. An AI read the numbers, stills and crops; nobody watched the clips in motion.

**Seed 44** (one start noise for every arm; all new arms on ltx-rt [b6a77fd244e6](https://github.com/tenstorrent/tt-metal/commit/b6a77fd244e658b1e9f53b40cd31b5b95cfa887f))

| arm | build | cut | text | leaves | sharp | PSNR to d before the cut | s a forward |
|---|---|---|---|---|---|---|---|
| main | tt-metal main (job 163) | 114 | 0.131 | 0.120 | 0.912 | 26.2 | |
| d142 | seven off, earlier tree (job 142) | 114 | 0.126 | 0.115 | 0.891 | 29.1 | |
| d | seven off, HiFi4 (job 331) | 114 | 0.131 | 0.209 | 0.919 | reference | 3.54 |
| bh | pins off, all three at HiFi4 (job 355) | 114 | 0.137 | 0.212 | 0.924 | 44.6, d's latent | 3.54 |
| bq | pins off, QKV at HiFi4 (job 359) | 114 | 0.137 | 0.182 | 0.920 | 38.7 | 2.40 |
| bf | pins off, feed-forward up at HiFi4 (job 419) | 114 | 0.129 | 0.173 | 0.920 | 39.1 | 2.45 |
| bx | pins off, attention at HiFi4 (job 424) | 114 | 0.130 | 0.189 | 0.920 | 39.2 | 3.29 |
| b | four off, HiFi2 (job 330) | 104 | 0.133 | 0.148 | 0.913 | 28.2 | 2.30 |
| a | tree defaults (job 332) | 104 | 0.176 | 0.158 | 0.834 | 28.9 | 1.82 |
| a156 | tree defaults, earlier tree (job 156) | 104 | 0.165 | 0.161 | 0.791 | 28.7 | |

text, leaves: change a frame in grey levels on the two still windows, frames 24 to the cut. sharp: lowest sharpness of frames 0-24 as a share of the start picture's. Seconds a forward are copied from each job's own log; no timing run was made.

**Seed 42** (same start frame)

| arm | cut | text | leaves | sharp | PSNR to d | s a forward |
|---|---|---|---|---|---|---|
| d175 seven off, earlier tree (job 175) | none | 3.227 | 2.715 | 0.742 | 25.6 | |
| d seven off (job 331) | none | 3.215 | 2.733 | 0.751 | reference | 3.54 |
| bh pins off, all three at HiFi4 (job 355) | none | 3.228 | 2.738 | 0.753 | 43.7, d's latent | 3.54 |
| b four off, HiFi2 (job 341) | none | 3.340 | 1.728 | 0.768 | 16.4 | 2.30 |
| a tree defaults (job 332) | none | 3.048 | 2.687 | 0.654 | 23.2 | 1.82 |

SCORE_LINES

**What the arms show**
- Each of the three matmuls alone at HiFi4 gives the cut at 114 and holds the rule's lines against the seven-off (numbers and crops). So no single switch is the cause; the smallest set is any one of the three at HiFi4, and query/key/value alone is the cheapest by the logs.
- Pins off with all three at HiFi4 (bh) is the seven-off's denoise bit for bit on both seeds, so the other three switches change only the decode.
- After the cut d, bh, bq, bf and bx show the same second scene; b, a and main each show another. No seams, blocks or boiling in any crop.

**Proposal (needs your yes; nothing of it is landed)**
- My pick for the quality baseline: Sulphur 3 at full steps with pins off and the three matmuls at HiFi4 (3.54 s a forward against 1.82 now).
- Cheaper: pins off with only query/key/value at HiFi4 (2.40 s a forward). It has seed 44 behind it only.
- Either is a per-file fidelity in policy.py with its test and a device run of the default path, after a second start-frame case with a still region.

**Landed**: only this task's follow-up, [51a4e808fa4c](https://github.com/tenstorrent/tt-metal/commit/51a4e808fa4cca47283d69986316456cc35e3467) on ltx-rt (a comment and three duplicate test rows; no behaviour change). No default landed, so no default-path job ran and no note went to sulphur.

**Not checked**: why the tip's seven-off differs from main and from job 142 in the leaves window (candidates: the float32 start-frame encode [07d96d4d2f21](https://github.com/tenstorrent/tt-metal/commit/07d96d4d2f2189817ac2b688cb6b0d71cfe3e80a), the merge of main [0a817e50a13a](https://github.com/tenstorrent/tt-metal/commit/0a817e50a13a9c1b1db55e49d53fb6826273384e)); bq, bf, bx on seed 42; two of the three at HiFi4; one at HiFi4 with pins on; a second start-frame case; no tt-metal main clip exists for seed 42; whether sulphur serves a Sulphur 3 build at full steps.

**Paths** (blx04): `/home/smarton/fasth3/private/sulphur3/full-default/` with `CONCLUSION.txt`, `RULE.txt`, `TABLE-s44.txt`, `TABLE-s42.txt`, `TABLE.txt`, `clips/`, `pairs/` (reference left, arm right; start with `s44-d-vs-b.mp4`, `s44-d-vs-bq.mp4`, `s44-main-vs-d.mp4`), `stills/`, `tcrop/`.

Device use: 8 blx04 jobs, 43.9 box-minutes, all through the broker.
