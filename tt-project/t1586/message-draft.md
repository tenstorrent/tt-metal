Neither model got slower in the tree. On the ltx-rt tip ([632e733c6260](https://github.com/tenstorrent/tt-metal/commit/632e733c626087492d717b6d6af0542bfe0d98a1)) my as-served rows match sulphur's 12-07 rows, and turning the removed shortcuts back on gives the 12-01 rows back. The seconds were bought with flicker: every Sol-Attn arm fails the 1.05x line; only the low-res first stage on HyperFlow text passes. I changed no default.

All rows: blx04, 10 s 1344x768, warm clips, same start noise per model. Flicker is first.py's still-area number on the hedgehog ex4 seed 44 clip (sign text / leaves), as exported.

**HyperFlow 8-step text** (blx04 jobs 368 and 370, mean of 2 warm clips; sulphur: 20.0 s on 12-07, 14.7 s on 12-01)

| arm | forwards | seconds | against as served | flicker | against as served | 1.05x line |
|---|---|---|---|---|---|---|
| as served | dddddddd | 19.64 | | 0.24 / 0.19 | | |
| low-res first stage alone | LLdddddd | 16.73 | -2.90 | 0.23 / 0.16 | 0.96x / 0.84x | passes |
| Sol-Attn alone | dddsssss | 15.94 | -3.70 | 0.65 / 0.65 | 2.71x / 3.42x | fails |
| both on (the 12-01 default) | LLdddsss | 14.44 | -5.20 | 0.58 / 0.58 | 2.42x / 3.05x | fails |

- The 5 s: both on gives back 5.20 s. In that arm the two low-res forwards carry about 2.8 s (0.70 s each against 2.25 s, less 0.25 s more set-up) and the three sparse forwards about 2.25 s (1.50 s each against 2.25 s). Alone, low-res carries 2.90 s and Sol-Attn 3.70 s (five sparse forwards).
- The flicker comes with Sol-Attn. The low-res first stage alone adds none. Its pass is on flicker only, one scene and seed: it was removed together with Sol-Attn (task #1129), so its detail rows need a look before it goes back on.

**LightX2V first + last** (blx04 job 372, mean of 3 warm clips; sulphur: 12.5-12.7 s on 12-07, 10.0 s on 12-01; TT Console LightX2V: 16-17 s per 10 s start-picture clip)

| arm | forwards | seconds | against as served | flicker | against as served | 1.05x line |
|---|---|---|---|---|---|---|
| as served | dddd | 12.32 | | 0.24 / 0.18 | | |
| Sol-Attn, 1 dense forward (the 12-01 default) | dsss | 9.74 | -2.58 | 0.30 / 0.31 | 1.25x / 1.72x | fails |
| Sol-Attn preset, 2 dense forwards | ddss | 10.52 | -1.80 | 0.31 / 0.29 | 1.29x / 1.61x | fails |

- The 2.5 s: Sol-Attn with 1 dense forward carries all of it alone (2.58 s; a sparse forward is 1.80 s against 2.60 s).
LOFI_ROWS

**Stage split** (encodes + set-up + forwards + denoise other + decode + other = the call; 1-minute host load in brackets)

- HyperFlow as served: 0.16 + 0.12 + 17.94 (8 x 2.24) + 0.01 + 1.32 + 0.08 = 19.64 s [64-65]
- HyperFlow low-res alone: 0.07 + 0.38 + 14.92 (2 x 0.71 + 6 x 2.25) + 0.01 + 1.29 + 0.06 = 16.73 s [56-58]
- HyperFlow Sol-Attn alone: 0.21 + 0.15 + 14.18 (3 x 2.24 + 5 x 1.49) + 0.01 + 1.31 + 0.07 = 15.94 s [34-35]
- HyperFlow both on: 0.06 + 0.37 + 12.64 (2 x 0.70 + 3 x 2.25 + 3 x 1.50) + 0.01 + 1.28 + 0.08 = 14.44 s [39-41]
- LightX2V as served: 0.39 + 0.10 + 10.42 (4 x 2.60) + 0.02 + 1.30 + 0.10 = 12.32 s [51-56]
- LightX2V Sol-Attn 1 dense: 0.26 + 0.00 + 8.09 (first dense forward with its set-up 2.69 + 3 x 1.80) + 0.01 + 1.30 + 0.07 = 9.74 s [46-50]
- LightX2V Sol-Attn 2 dense: 0.25 + 0.09 + 8.81 (2 x 2.61 + 2 x 1.80) + 0.01 + 1.28 + 0.07 = 10.52 s [50-54]
- The decode is the same in every arm: 1.28-1.32 s, of which 0.71-0.73 s on the device. Residue ("other"): 0.06-0.10 s. The host load was over 16 in every row (blx04 serves and builds); the forwards are device time and agree to 0.01 s between jobs.
- Check against earlier A/Bs: task #1122, blx04 job 092, read HyperFlow both on 14.90 s against both off 20.21 s (5.31 s; tonight 5.20 s). The 12-01 LightX2V record read 1 dense 10.12 s against 2 dense 10.90 s (0.78 s; tonight 0.78 s). No profiler ran.

**Why as served reads 0.24 on the sign text when main read 0.13-0.15:** the encode, not the model. The same as-served frames read 0.14 / 0.16 (HyperFlow) and 0.15 / 0.15 (LightX2V) when encoded as the earlier records were (lossless frames, x264 veryfast crf 17), and 0.24 / 0.19 in the tree's default export (x264 ultrafast crf 20), which tonight's clips are. Same scene and seed, same decoder default, same still-area code in first.py (12-07 added `-vsync 0` only). The 0.14-0.18 written first was text clips. The verdicts are the same on both encodes (at crf 17: low-res 1.00x / 0.81x, Sol-Attn alone 3.57x / 3.44x, both on 3.07x / 3.00x, LightX2V 1 dense 1.40x / 1.80x, 2 dense 1.40x / 1.67x).

**Gap:** HyperFlow text: the passing arm (low-res alone) is 16.73 s: 2.0 s over the 12-01 row (14.7 s), 8.7 s over the 8.0 s stream target. LightX2V first + last: no shortcut passes, so 12.32 s stands: 2.3 s over the 12-01 row (10.0 s), 4.3 s over 8.0 s. Open cuts, measured: Sol-Attn 2.25-3.70 s on HyperFlow and 1.80-2.58 s on LightX2V, usable only if its flicker is fixed.

**First clip after a model switch** (from code, no device job; sent to sulphur): a weights switch releases the denoise traces and with them the audio vocoder's trace, marks every clip shape not warm, and drops the old transformer's weights and AdaLN tables. The first clip then runs its whole denoise without a trace (the trace is captured on the next clip of that shape, so the second clip pays too), runs the audio decode eager once and captures its trace again, and writes the new model's AdaLN tables. Denoise traces cannot be kept per model (a trace holds the device addresses of 62 GB of weights). The audio trace could be kept across a switch with a tree change; a warm of the one shape the next job uses, at switch time, would move the rest off the user's clip. I have no seconds per part.

**Order o634 (stop crowding blx04):** the spec's exabox node gave way to blx04 for job 1 (coordinator: the as-served arm must sit beside the 12-01 blx04 records). Jobs 2-4 stayed there because no yyz2 lane was READY at 01:17 EST and none has a runner for this driver; each was submitted only when blx04 had no other FastH3 job and no user job waiting, one model load per job, 600 s at most.

Table: `/home/smarton/fasth3/private/h3-warm-seconds/SPLIT-hyperflow.txt` and `SPLIT-lightx2v.txt`. Clips, each with its difference video under the colour video: `/home/smarton/fasth3/private/h3-warm-seconds/clips/`.
