**ErosMax colour, [task #1552](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1552): the colour trims now also cover 15 s 1344x768 and square 768x768 at 4, 8, 10 and 15 s. The gain that follows the late rise and the portrait fade are not built: the three seeds differ by more than the band, so no single curve fits them.**

Order: message id 3815, 'try to make sure colors don't change with erosmax.' Model: ErosMax file v1t, two passes (8 small + learned upscaler + 3 full, LCM), hedgehog ex4 start picture, seeds 42, 43, 44.

**Landed** (list entries only; off switch `MINIMAX_H3_CHROMA_RAMP_TRIM=0`; a revert undoes each)
- square-asis: commit [@SQ@](https://github.com/tenstorrent/tt-metal/commit/@SQ@) is on origin/ltx-rt. 768x768 at 4, 8, 10 and 15 s.
- 15s-asis: commit [@L15@](https://github.com/tenstorrent/tt-metal/commit/@L15@) is on origin/ltx-rt. 15 s 1344x768.

Both went in under your standing rule (message id 3135): they miss line 1 on some frames, and I recommend them because on every pair the trimmed clip is nearer the start picture wherever the picture still shows, and nothing but colour changes (luma planes byte-equal on all 15 pairs). A note per commit is queued for sulphur (FastH3's notes to it are limited to 10 an hour); serving only needs a head with them.

**Rows.** Colour of the clip over the start picture's (1.00 = same). on = trims on, off = same-noise twin with the trims off.

Whole frame (line 1, wanted 0.98-1.02), frames 0 / 8 / 24 / 120 / last (4 s: 0 / 8 / 24 / last):
```
15 s 1344x768 s42  on 1.000 1.000 0.999 0.994 0.984 | off 1.050 1.077 1.075 1.070 1.060 | pass
15 s 1344x768 s43  on 1.000 1.000 1.013 1.005 1.008 | off 1.053 1.090 1.104 1.095 1.099 | pass
15 s 1344x768 s44  on 1.000 1.001 0.994 1.003 1.081 | off 1.051 1.077 1.069 1.079 1.164 | miss (last)
 4 s 768x768  s42  on 1.000 1.004 0.977 0.905       | off 1.055 1.058 1.030 0.954       | miss
 4 s 768x768  s43  on 1.000 0.995 0.968 1.043       | off 1.047 1.042 1.013 1.092       | miss
 4 s 768x768  s44  on 1.000 0.998 0.966 0.979       | off 1.055 1.053 1.019 1.033       | miss
 8 s 768x768  s42  on 1.000 1.002 0.972 0.984 1.048 | off 1.046 1.049 1.016 1.029 1.096 | miss
 8 s 768x768  s43  on 1.000 1.000 0.986 0.988 1.061 | off 1.054 1.053 1.039 1.041 1.118 | miss
 8 s 768x768  s44  on 1.000 0.986 0.968 0.929 0.969 | off 1.053 1.037 1.019 0.978 1.020 | miss
10 s 768x768  s42  on 1.000 0.995 0.975 1.089 1.094 | off 1.050 1.044 1.023 1.143 1.148 | miss
10 s 768x768  s43  on 1.000 1.001 0.964 0.945 0.996 | off 1.056 1.057 1.018 0.998 1.052 | miss
10 s 768x768  s44  on 1.000 1.006 0.986 0.983 1.026 | off 1.054 1.060 1.039 1.036 1.081 | miss
15 s 768x768  s42  on 1.000 1.000 0.986 1.078 1.088 | off 1.052 1.064 1.049 1.147 1.158 | miss
15 s 768x768  s43  on 1.001 1.001 0.991 0.972 0.968 | off 1.063 1.076 1.066 1.046 1.041 | miss
15 s 768x768  s44  on 1.000 1.000 0.987 0.938 0.994 | off 1.061 1.080 1.066 1.012 1.073 | miss
```
Only the blocks that still show the start picture (the rule these landings were held to), frames 0 / 8 / 24, and 120 / last for 15 s 1344x768:
```
15 s 1344x768 s42  on 1.000 1.006 1.005 1.036 1.064 | off 1.050 1.083 1.082 1.116 1.145
15 s 1344x768 s43  on 1.000 1.004 1.011 1.019 1.055 | off 1.052 1.094 1.101 1.110 1.150
15 s 1344x768 s44  on 1.000 1.003 0.993 1.009 1.383 | off 1.051 1.079 1.068 1.086 1.489
 4 s 768x768  s42  on 1.001 1.008 1.011 | off 1.055 1.062 1.066
 4 s 768x768  s43  on 1.001 1.002 1.007 | off 1.048 1.049 1.054
 4 s 768x768  s44  on 1.001 1.011 1.013 | off 1.056 1.066 1.069
 8 s 768x768  s42  on 1.001 1.007 1.032 | off 1.047 1.053 1.079
 8 s 768x768  s43  on 1.001 1.004 1.003 | off 1.054 1.058 1.056
 8 s 768x768  s44  on 1.001 1.005 1.006 | off 1.053 1.058 1.059
10 s 768x768  s42  on 1.001 1.012 1.049 | off 1.051 1.062 1.101
10 s 768x768  s43  on 1.001 1.010 0.999 | off 1.057 1.067 1.056
10 s 768x768  s44  on 1.001 1.016 1.010 | off 1.055 1.071 1.065
15 s 768x768  s42  on 1.001 0.999 0.991 | off 1.052 1.063 1.055
15 s 768x768  s43  on 1.000 0.999 0.993 | off 1.063 1.074 1.069
15 s 768x768  s44  on 1.000 0.998 0.995 | off 1.061 1.077 1.074
```
Line 1's misses, plainly:
- 15 s 1344x768: seed 44's last frame, 1.081 (1.164 with the trims off). Only 3% of the blocks still show the picture there; the scene has changed.
- Square: every pair misses at frame 24 or later, on 0.905-1.094, off 0.954-1.158, because the camera leaves the start picture. Where the new scene's own colour is under the picture's, the trim moves the whole-frame number further from 1.00 than its twin: 11 of the 33 cells past frame 8 (worst: 4 s seed 42 last frame, 0.905 against 0.954).
- 15 s 1344x768 on the blocks that still show the picture: the colour keeps rising after frame 8, to 1.01-1.04 by frame 120 and about 1.06 by the last frame on seeds 42 and 43 (1.09-1.12 and 1.15 with the trims off). The trims lower the whole curve by about 0.08; the rise itself stays.

Check on the landing code: one blx04 broker job (job 290, 10 clips, before the 20:12 EST device hold) rendered one pair per listed shape; all ten clips are byte-equal to task 1520's, so [task #1520](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1520)'s rows stand. The contact sheets show the same as the numbers: off is visibly more saturated than the start picture, on is close to it, and the difference is an even colour change.

**Not built: gain-by-frame, 15s-rise, portrait-fade.** The stop check written before any build: if the three seeds differ by more than the band (largest over smallest above 1.041) at a frame of line 1, build nothing for that shape. Blocks that still show the picture, trims on, seeds 42 / 43 / 44, then largest over smallest:
```
15 s 1344x768  frame 120  1.036 1.019 1.009  1.027 ok   | last  1.064 1.055 1.383  1.311 FAIL
15 s 768x768   frame 120  1.021 0.973 1.048  1.078 FAIL | last  1.068 0.970 1.082  1.116 FAIL
 4 s 768x1344  frame 24   within the band     1.025 ok  | last  0.946 0.928 1.820  1.961 FAIL
 5 s 768x1344  frame 24   0.942 0.894 0.955  1.068 FAIL
 6 s 768x1344  frame 120  0.909 0.753 0.937  1.244 FAIL
 8 s 768x1344  frame 24   0.940 1.014 0.955  1.079 FAIL
```
- Where the 15 s rise comes from: it is smooth (no step at the decode chunk joins), absent on 8 s clips (0.996-1.010), and starts at a different frame on each seed (about frame 48 on seed 42, about 160 on seed 43). It follows the clip's content, not the frame number, so a gain set by frame cannot follow it. A late gain of 0.94 would also push the whole frame of seeds 42 and 43 from 0.984 and 1.008 to about 0.93-0.95.
- Portrait: with the trims off the clip starts 4-5% over the picture and is back at the picture's level by about frame 24, at a pace that differs by seed and length. A fade that holds frames 0, 8 and 24 exists only at 4 s. Portrait stays without a trim.
- Proposal, which I do not recommend building now: a hold measured per clip against the start picture on the blocks that still show it, with a floor on how many blocks must remain. It is a new mechanism in the decode path rather than a list entry, for the 1-6% of colour left late in 15 s clips.

Pairs to play (top row off | on, bottom row each one's frame differences x8), in `/home/smarton/fasth3/private/erosmax-colour/t1520/`: `ex4s-15-1344x768-s42.mp4` (also s43, s44), `ex4s-15-768x768-s42.mp4`, `ex4s-4-768x1344-s42.mp4`, and the 5, 6 and 8 s portrait ones with the same naming.

Page with all rows, curves and sheets: `/home/smarton/fasth3/private/erosmax-colour/t1552/README.md`
