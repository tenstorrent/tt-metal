**LightX2V frame 0: the pin, Console's first frame, adapter v1.2 against v1.3** (task #1321, order o496; state at 06:01 PST 12-05)

Hedgehog start picture ex4, 10 s (243 frames), 1344x768, seeds 44, 42, 43, base H3 + LightX2V (4 forwards) as serving runs it, rendered on blx04. Detail = the chat's measure (fixed perframe.py, true units) as a share of the start picture's.

**Recommendation**
1. The pin stays. By the rule written before any clip, 0 of 3 seeds vote to drop it. Without the pin the clip still sharpens over its first 8 frames (detail at frame 8 over frame 0: 1.25 / 1.43 / 1.35 without the pin, 1.45 / 1.59 / 1.54 with it; seeds 44 / 42 / 43), so dropping the pin would not remove the ramp. The rule's other three parts pass: without the pin frame 0 still is the picture (level -0.38 / +0.18 / +0.47 grey levels, PCC 0.997 / 0.997 / 0.997), is not softer than it, and flickers no more. The level match is not needed for frame 0 by the rule either (raw frame 0 is -1.38 / -1.82 / -1.53 grey levels off, limit 2.0).
2. One thing around the pin to fix, from the look and outside the rule: the pin's 8-frame hand-off leaves a faint outline of the picture (the edge of the mouth) standing still over frames 1-4 while the hedgehog moves, on all three seeds. The export without the pin does not show it. A shorter hand-off is the thing to try; that change is sulphur's and is not measured here.
3. Console sharpens nothing. Its frame 0 is a frame the model rendered; ours is the user's picture. On our stack a rendered frame 0 reads 1.21 / 1.15 / 1.20 times the picture as well, and 1.27 / 1.21 / 1.26 at crf 23, against Console's 1.34 / 1.34 / 1.34. Of Console's figure 0.12 is a line at the right edge of the test picture, which Console's stretch keeps and our crop cuts: with a 16-pixel margin left out Console reads 1.22 / 1.22 / 1.22 and ours 1.27 / 1.21 / 1.26. So: a rendered frame 0, which we replace by the picture.
4. Against the complaint that ours is blurrier than Console: on this scene it is not after the first frames. Mean detail of frames 8, 24, 120: ours as served 1.57 / 1.70 / 1.79, Console 1.44 / 1.43 / 1.40 (whole frame, MARGIN=0); with the 16-pixel border left out (MARGIN=16) ours 1.57 / 1.70 / 1.80, Console 1.32 / 1.30 / 1.27. Console reads higher only at the start, where ours shows the picture and the hand-off: with the margin out at frame 0 only (1.22 / 1.22 / 1.22 against 1.04 / 1.04 / 1.04); whole frame also at frame 1, and up to frame 8 on seed 44. One scene, three seeds.
5. Speed: 11.3-11.5 s on the device per warm clip (blx04 job 733: 4 forwards 9.3-9.5 s, VAE decode 1.3 s, audio 0.4 s; no export or upload in it), 155.6 s for a process's first clip with its set-up, 127.4 s model load. Console: 22 s from submit to done (the figure I was given; a wider span than ours).
6. Adapter v1.2 (Console's file) against v1.3 on our stack: not rendered yet. Its weights must first be converted for the device (blx04 job 739, in line), then one render job follows; the rows and the answer come with it.

**Who looked:** an AI (this task's worker), at the page's 2x fur crops of frames 0, 1, 2, 4, 8 and 0, 8, 24, 120 on all three seeds. No person has looked.

**Rows**
Columns: detail at frames 0 1 4 8 24 120 | frame 8 over frame 0 | frame 0: level offset (grey levels), PCC, PSNR dB | still-area flicker over frames 0-24: text, leaves | whole clip: text, leaves | mean of frames 8, 24, 120: detail, hair-scale detail in the fur window. Rows are whole frame (MARGIN=0) unless marked MARGIN=16 (a 16-pixel border left out, the chat tools' default since 05:09 PST 12-05). Served clip = serving's own clips from the chat's batch.
```
seed 44
pin (as served, my copy)  1.04 1.22 1.30 1.51 1.67 1.98 | 1.45 | +0.02 0.9998 49.47 | 0.45 0.62 | 0.24 0.21 | 1.72 2.48
no pin (level match)      1.21 1.23 1.36 1.51 1.67 1.97 | 1.25 | -0.38 0.9974 37.82 | 0.29 0.48 | 0.22 0.19 | 1.72 2.47
raw (as decoded)          1.21 1.23 1.36 1.51 1.67 1.97 | 1.25 | -1.38 0.9974 37.16 | 0.28 0.48 | 0.22 0.19 | 1.72 2.47
raw, crf 23 ultrafast     1.27 1.34 1.51 1.67 1.87 2.19 | 1.31 | -1.39 0.9973 37.00 | 0.28 0.46 | 0.20 0.16 | 1.91 3.34
raw, Console's recipe     1.27 1.28 1.35 1.46 1.62 1.97 | 1.15 | -1.36 0.9972 36.99 | 0.21 0.44 | 0.13 0.14 | 1.68 2.36
Console, MARGIN=0         1.34 1.31 1.34 1.46 1.46 1.39 | 1.09 | -1.65 0.9360 24.11 | 0.17 0.64 | 0.18 0.21 | 1.44 2.06
Console, MARGIN=16        1.22 1.19 1.22 1.35 1.34 1.28 | 1.11 |
served clip, MARGIN=0     1.05 1.19 1.23 1.38 1.54 1.79 | 1.32 | -0.65 0.9998 47.13 | 0.40 0.54 | 0.23 0.20 | 1.57 1.97
served clip, MARGIN=16    1.04 1.19 1.24 1.38 1.54 1.80 | 1.32 |
seed 42
pin (as served, my copy)  1.04 1.24 1.51 1.66 1.70 1.88 | 1.59 | +0.02 0.9998 49.47 | 1.80 1.14 | 1.98 0.87 | 1.75 2.27
no pin (level match)      1.15 1.19 1.48 1.65 1.70 1.89 | 1.43 | +0.18 0.9973 37.81 | 1.74 1.10 | 1.98 0.87 | 1.75 2.25
raw (as decoded)          1.15 1.19 1.48 1.65 1.70 1.89 | 1.43 | -1.82 0.9973 36.65 | 1.73 1.09 | 1.97 0.87 | 1.75 2.26
raw, crf 23 ultrafast     1.21 1.33 1.68 1.91 2.09 2.48 | 1.57 | -1.84 0.9972 36.49 | 1.85 1.15 | 2.17 0.93 | 2.16 3.40
raw, Console's recipe     1.21 1.19 1.48 1.50 1.66 1.77 | 1.23 | -1.81 0.9972 36.49 | 1.61 1.02 | 1.89 0.80 | 1.64 2.16
Console, MARGIN=0         1.34 1.27 1.20 1.33 1.54 1.43 | 0.99 | -1.57 0.9350 24.03 | 1.27 1.09 | 1.40 0.79 | 1.43 1.94
Console, MARGIN=16        1.22 1.15 1.08 1.21 1.43 1.26 | 0.99 |
served clip, MARGIN=0     1.05 1.32 1.56 1.68 1.70 1.72 | 1.60 | -0.65 0.9998 47.13 | 1.71 1.11 | 1.81 0.81 | 1.70 1.84
served clip, MARGIN=16    1.04 1.32 1.57 1.68 1.71 1.71 | 1.61 |
seed 43
pin (as served, my copy)  1.04 1.22 1.44 1.61 1.94 2.36 | 1.54 | +0.02 0.9998 49.47 | 0.46 0.80 | 0.25 0.24 | 1.97 2.55
no pin (level match)      1.20 1.24 1.49 1.62 1.94 2.36 | 1.35 | +0.47 0.9974 37.80 | 0.32 0.71 | 0.23 0.23 | 1.98 2.53
raw (as decoded)          1.20 1.24 1.49 1.62 1.94 2.36 | 1.35 | -1.53 0.9974 37.01 | 0.31 0.71 | 0.22 0.23 | 1.98 2.54
raw, crf 23 ultrafast     1.26 1.34 1.64 1.79 2.12 2.59 | 1.42 | -1.55 0.9972 36.85 | 0.31 0.69 | 0.20 0.20 | 2.17 3.38
raw, Console's recipe     1.25 1.28 1.48 1.55 1.88 2.29 | 1.24 | -1.52 0.9972 36.87 | 0.23 0.64 | 0.13 0.17 | 1.91 2.33
Console, MARGIN=0         1.34 1.29 1.29 1.32 1.45 1.42 | 0.98 | -1.51 0.9350 24.04 | 0.92 0.91 | 0.89 0.53 | 1.40 1.67
Console, MARGIN=16        1.22 1.16 1.17 1.20 1.34 1.28 | 0.98 |
served clip, MARGIN=0     1.05 1.21 1.38 1.53 1.71 2.13 | 1.46 | -0.65 0.9998 47.13 | 0.47 0.75 | 0.25 0.24 | 1.79 2.04
served clip, MARGIN=16    1.04 1.22 1.38 1.54 1.72 2.15 | 1.47 |
```
Console's recipe = x264 superfast, film tune, crf 23, as its clip header says; the rule's crf 23 ultrafast row counts block edges as detail. Console's PCC and PSNR at frame 0 are low because it stretches the picture where we crop it. Our rows read the same with the margin left out (within 0.02). The served clips read -0.65 grey levels and 47.1 dB at frame 0 where my copy of serving's pin reads +0.02 and 49.5 dB: a difference in the export I did not track down.

**The rule** (RULE-PIN.txt, written 03:30 PST 12-05 before any clip, sha256 87d39df8551d...): a seed votes to drop the pin only if (a) the pin export shows a step, frame 8 over frame 0 at least 1.15; (b) the export without the pin has at most half that step; (c) its frame 0 stays the picture (level within 2.0, PCC at least 0.98, detail and fur detail at least 0.90); (d) its flicker over frames 0-24 is not higher by more than 0.07. Dropping needs 2 of 3 seeds and a look. Result: (a) yes, (b) no, (c) yes, (d) yes on every seed. Console's frame 0: 'a rendered frame 0' if our raw crf 23 frame 0 is within 10% of Console's on 2 of 3 seeds: -5.2% / -9.2% / -6.3%, 3 of 3. v1.2 is 'sharper' if mean detail and fur detail of frames 8, 24, 120 are each 10% above v1.3's on 2 of 3 seeds, and 'the better file to serve' only if flicker, level and VBench hold and a look finds no new artifact.

**Files** (blx04): page `/home/smarton/fasth3/private/lx-frame0-pin/index.html` (per seed: pin, no pin, raw, raw at Console's recipe, Console; the difference video under each colour video; 2x fur crops). Beside it `tables3.txt` (all tables: detail whole frame and margin out, hair and edge scale in the fur window and on the whole frame, level, flicker), `decide3.txt`, `check-perframe3.txt` (my detail column against the fixed perframe.py on seed 44: equal within 0.01), `RULE-PIN.txt`. Rendered 05:14-05:15 PST 12-05 on blx04, tree [1f60777b73a1](https://github.com/tenstorrent/tt-metal/commit/1f60777b73a1718de9c4b0f5ce8f29cd6f610751) (on ltx-rt), adapter v1.3 (sha256 97b775707bb5...). Tools: the chat's perframe.py 918e87ffbc6d..., bands.py e0f68d664f08..., first.py c743bdcf3acc... as they were at 05:29 PST 12-05; every figure here was read after 02:50 PST 12-05. Nothing changed on a serving box.
