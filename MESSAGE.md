**Old Eros 10 s first+last-frame clip: nothing tried reaches the blur line, and no cut under 8.0 s passes every quality row yet.**

Nine arms ran against the served clip from the same noise (hedgehog start + last picture, 10 s 1344x768, seeds 42/43/44, blx04 jobs 179, 209 and 227). By the rules written before any clip, none qualifies, so no 10-seed job ran, no recipe went to sulphur and nothing served changed.

- **Blur.** Every arm stays 0.7 to 1.0 under the line (TT Console LightX2V minus 0.30) at frames 8, 24 and 120. Old Eros's own card recipe at 8 steps reads 1.52 / 1.62 / 1.29 (task #1315), also under the line of 2.09 / 2.15 / 2.01. The softness comes with this file, not with our 4-step plan: neither a refine forward, more small steps nor another step grid moves it.
- **Speed.** Three forwards in one pass bring the clip to 7.58 to 8.02 s, and two passes to 6.2 to 7.1 s, but each arm fails at least one quality row. The closest is one pass on nodes 0 14 28 32: 7.64 s, less flicker than served and a steadier background, but on seed 44 the eyes open in a single frame with a head shift (served opens them over three frames). I did not pass it.

**One pass, 3 full-size forwards (job 227, host load about 113)**

| arm | seconds a clip | fur detail raw, frames 8 / 24 / 120 | same, as served | flicker against served: fur / leaves / sign text | pose jump (line 0.40) | what it misses |
|---|---|---|---|---|---|---|
| served: 4 forwards, nodes 0 8 16 24 32 | 10.10 in this job (8.83 on a quiet host) | 1.18 / 1.45 / 1.14 | 1.20 / 1.44 / 1.14 | 1.00 / 1.00 / 1.00 | none (0.38) | |
| nodes 0 10 21 32 (the tree's own 3-forward plan) | 7.58 | 1.13 / 1.31 / 1.38 | 1.15 / 1.31 / 1.38 | 0.96 / 1.06 / 1.07 | seed 44, marginal (0.41), not seen in the frames | pose jump, leaves and sign-text flicker, head travels further on 2 seeds |
| nodes 0 12 24 32 | 8.02 | 1.11 / 1.29 / 1.16 | 1.13 / 1.29 / 1.15 | 0.98 / 0.97 / 0.97 | seed 44 (0.61) | pose jump, head duck 24 px against 12, 8.0 s by 0.02 |
| nodes 0 14 28 32 | 7.64 | 1.26 / 1.34 / 1.06 | 1.26 / 1.35 / 1.06 | 0.88 / 0.82 / 0.76 | seed 44 (0.59), visible | pose jump only |
| TT Console LightX2V | | 2.39 / 2.45 / 2.31 | | | | |
| line to reach | 8.0 or less | 2.09 / 2.15 / 2.01 | | under 1.03 | none | |

Fur detail is perframe.py on the head window (BOX=100,330,320,240, MARGIN=16), 3-seed means. Flicker is read on the raw export (x264 veryfast crf 17 from lossless frames). At frames 6 / 12 / 24 the rows read: served 1.20 / 1.26 / 1.45, the three arms 1.15 / 1.19 / 1.31, 1.10 / 1.25 / 1.29 and 1.18 / 1.37 / 1.34, Console 2.14 / 2.57 / 2.45. Background swim against served: 0.96, 0.89, 0.81 (none swims). Last frame against the last picture: served 31.9 dB, arms 31.8, 32.0, 32.6. Brightness as served at frames 8 / 24 / 120: served +0.4 / -0.1 / -0.3 grey levels, arms +0.2 / -0.6 / -2.0, -0.2 / -0.6 / -1.8 and -0.0 / -0.1 / -0.9.

Where the seconds go (forwards + set-up + text + picture + sound + decode + rest): served 4 x 2.025 = 8.10 + 0.02 + 0.21 + 0.17 + 0.40 + 1.11 + 0.09 = 10.10 s; nodes 0 10 21 32: 3 x 1.889 = 5.67 + 0.02 + 0.02 + 0.17 + 0.38 + 1.28 + 0.06 = 7.58 s; nodes 0 14 28 32: 3 x 1.892 = 5.68 + 0.02 + 0.02 + 0.17 + 0.41 + 1.28 + 0.06 = 7.64 s. The 3-forward request does not get the tree's 32 px decode tile overlap (1.28 against 1.11 s), so 0.17 s more is open: about 7.47 s.

**Two passes (small pass, learned upscale, full-size forward; jobs 179 and 209, served 9.33 s in job 179)**

| arm | seconds a clip | fur detail, frames 8 / 24 / 120 | fur flicker against served | leaves flicker against served | seeds where the head ducks | pose jump |
|---|---|---|---|---|---|---|
| served: one pass, 4 forwards | 9.33 | 1.18 / 1.45 / 1.14 | 1.00 | 1.00 | 1 of 3 | none |
| A: 3 small + 1 full | 6.75 | 1.21 / 1.46 / 1.13 | 1.08 | 1.20 | 2 of 3 | seed 44 |
| B: 4 small + 1 full | 7.09 | 1.11 / 1.38 / 1.07 | 1.07 | 1.14 | 3 of 3 | seed 44 |
| C: one pass, prompt as text alone | 9.12 | 1.34 / 1.41 / 1.33 | 0.76 | 0.99 | 0 of 3 | none |
| D: A + prompt as text alone | 6.34 | 1.08 / 1.53 / 1.15 | 1.05 | 1.16 | 3 of 3 | seed 44 |
| F: 3 small + 1 full from node 24 | 6.49 | 1.14 / 1.33 / 1.11 | 1.09 | 1.15 | 3 of 3 | seed 44 |
| G: F + prompt as text alone | 6.16 | 1.18 / 1.46 / 1.25 | 1.04 | 1.09 | 3 of 3 | seeds 42, 44 |

- **Two passes on this file** add fur and leaves flicker and a pose jump on seed 44 in every arm; moving the full forward up to node 24 also adds sign-text flicker (F 1.33, G 1.12 of served's) and background swim (F up to 1.06, G up to 1.15). The text-only prompt does not remove the jump.
- **C** (text-only prompt, one pass) has less fur flicker and no head duck but saves only 0.21 s; it is closed, with nothing more to do on it.
- **VBench.** <VBENCH>
- **What I would run next.** One more job of 3-forward grids that keep served's small first step and a late last node (0 8 22 32, 0 8 24 32, 0 10 26 32). In these rows the pose jump grows with the first step (first node 8: 0.38; 10: 0.41; 12: 0.61; 14: 0.59), and leaves and sign-text flicker fall as the last node moves later (21: 1.06 / 1.07; 24: 0.97 / 0.97; 28: 0.82 / 0.76). That is a reading of three arms, not a result. Serving has no key for the nodes, so an arm that passes also needs a small tree change. It is in the follow-ups; I started no job for it because this order allowed one.
- **What landed.** The code that lets a file like old Eros run the refine pass is on ltx-rt (https://github.com/tenstorrent/tt-metal/commit/8f7435b421881cebe048b541a5cf432f2ea2b7d3). It is off unless a request asks for it; nothing served changes. HyperFlow 8 still gets no refine pass: files with step endpoints are refused.
- **Limits.** One scene, 3 seeds, 2 timed clips an arm; the look at the frames is an AI's, not a person's. The cut-arm seconds were read at host load about 113.

Tables: /home/smarton/fasth3/private/blur-olderos/twopass/TABLE-h3t.txt (nodes 0 10 21 32), TABLE-h3a.txt (0 12 24 32), TABLE-h3b.txt (0 14 28 32), TABLE-a31.txt (A), TABLE-b41.txt (B), TABLE-tx.txt (C), TABLE-a31t.txt (D), TABLE-f24.txt (F), TABLE-f24t.txt (G), CHEST-*.txt. Frame sheets, 2x crops and side-by-side pairs: first/, crops/ and pairs/ beside them.
