# Task 1345: serving's pin and fade on task 1315's lossless 2p4 frames

CPU only (through `tt-project/harness/bin/fasth3-cpu`); no device job, no render. Run of 2026-12-05, 07:28-08:15 PST.
Nothing lands on ltx-rt (measurement and notes only). Nothing was changed in sulphur's tree.

## Result in short

- **Cause confirmed.** Our lossless frames put through serving's tone lift, pin and 8-frame fade (export `as8`)
  read within 0.09 of serving's own web clips at frames 1-5 in the fur window, on all 15 cells (3 seeds x 5 frames;
  the rule allowed 0.15). The raw export reads 1.07-1.46 there, as-served and web 1.16-1.81. From frame 8 on raw
  and as-served agree within 0.02.
- **A longer fade does not pass.** The 16-frame fade lifts frames 6-10 on seeds 42 and 43 (over the steady
  level, in fact: 1.87-2.08 against 1.8-1.9), but on seed 44 frames 6-9 still read 1.35 1.28 1.39 1.53 against
  that export's line 1.57, and the 2x and 3x crops show a faint outline of the start picture's open mouth on the
  chin at frames 4-8 on all three seeds (an AI look; no person looked). Whole-frame flicker over frames 0-24 passes
  (1.012 / 1.009 / 1.002 times the 8-frame arm). The 12-frame fade misses the same way on seed 44.
  By the rule written first: mixed, so **no proposal to sulphur**.
- The soft frames 6-10 of seed 44 are in the model's own frames (raw 0.97 0.98 1.16 1.38 1.57, web
  0.98 0.93 1.08 1.29 1.49): a fade can only cover them by laying the still picture over a subject that has moved.
- Side finding: the served 8-frame fade already leaves a faint outline at frames 2-4, in our `as8` exports and in
  serving's own web clips (web42 and web43 at frame 4, web44 at frame 2). It is gone by frame 6.
- Web clips carry the frame-stamp oddity read in step 0; one note went to sulphur, id `f444ff8b87d72e61`
  (text: `note-sulphur-framestamp.txt`).

## Files

| What | Where |
| --- | --- |
| Rule, written 07:36 PST before any export | `/home/smarton/fasth3/private/blur-asserved/RULE-ASSERVED.txt` |
| All tables (per seed and mean) | `/home/smarton/fasth3/private/blur-asserved/TABLES.txt` |
| Row files the tables come from | same folder: `rows-fur.txt`, `rows-fur-web-pass.txt`, `rows-whole.txt`, `rows-whole-web-pass.txt`, `rows-fur-sharp.txt`, `rows-whole-sharp.txt`, `flick-0-24.jsonl`, `perframe-fur.txt`, `first-py.txt`, `stale.txt` |
| Crop sheets, fur window 2x, frames 2 4 6 8 10 | same folder: `sheet-fur-2x-s42.jpg`, `sheet-fur-2x-s43.jpg`, `sheet-fur-2x-s44.jpg` |
| Closer looks (1x overviews, 3x chin zooms, web clips) | same folder, `look/` |
| Exports (12 + 12 sharp-mode mp4) | `/home/smarton/fasth3/data/t1345/` and `/home/smarton/fasth3/data/t1345/sharp/` (blx04 change ledger entry 7401, ends 2026-12-12 07:33 PST, undo `rm -rf /home/smarton/fasth3/data/t1345`) |
| Scripts and logs | this folder: `measure1345.py`, `tables1345.py`, `export.log`, `export-sharp.log` |

Inputs (read only): `/home/smarton/fasth3/data/t1315/out/v1t/v1t-ex4fl-10-2p4-s{42,43,44}.yuv`,
`/home/smarton/fasth3/data/t1315/frames/ex4-first.png` (the pin's picture), `/home/smarton/chat-run/chili/ex4-first.jpg`
(the measure's picture), `/home/smarton/chat-run/cb/b1/em4-s4{2,3,4}.mp4` (serving's clips),
`/home/smarton/chat-run/perframe.py` and `first.py`, ltx-server commit 371c38d2 `ltx_server/h3.py` (the port's source).

## The as-served export mode (step 6)

`measure1345.py` carries serving's first-frames post-processing as an export mode of the blur measure, so every
blur result can show an as-served row beside the raw row:

```
P=/home/smarton/fasth3/tt-metal/python_env/bin/python
tt-project/harness/bin/fasth3-cpu $P -I tt-project/t1345/measure1345.py export \
    <clip.yuv> <start picture as the driver fitted it> <outdir> --arms raw,as8 [--sharp]
BOX=100,330,320,240 MARGIN=16 tt-project/harness/bin/fasth3-cpu $P -I tt-project/t1345/measure1345.py rows \
    <picture for the measure> <outdir>/*.mp4
```

- `raw`: the lossless frames as they are. `asN`: serving's ToneHold on every frame, then frame 0 replaced by the
  start picture and 0.5*(1+cos(pi*i/N))*(picture - lifted frame 0) added to frames 1..N-1. `as8` is what serving
  does (PIN_HANDOFF_FRAMES = 8).
- Encoder for every arm, serving's: libx264, preset veryfast, crf 17, yuv420p, bframes=0, mbtree=0, bt709 tags,
  24 fps. `--sharp` writes each arm a second time with `unsharp=5:5:0.5:5:5:0` (suffix `-sharp`), with the pinned
  picture's Y un-sharpened first as serving does. The two-pass recipe (em4) is served without sharpen, so the
  sharp rows have no web clip to be checked against: they are the port's, unchecked.
- `rows` gives perframe.py's figures (the same numbers on the frames both print) at frames 0-12, 16, 24, 120;
  `PASS=1` reads a clip without ffmpeg repeating a frame (needed for the web clips: ffmpeg 4.4 repeats their
  frame 1). `flick`, `crops` and `stale` are the flicker over frames 0-24, the crop sheets and the check of how
  far the subject has moved from frame 0.
- How to read the two rows: they differ at frames 0-7 only (the fade) and by the tone lift of +4 levels; from
  frame 8 on the detail agrees within 0.02. The pass line of LINE-0625 stays on the raw export from frame 8 on.
- **The dated line was not added to `/home/smarton/fasth3/private/blur-4step/LINE-0625.txt`.** The append was
  refused (08:03 PST): task 1339 set that file read-only (mode 444) and quotes its sha256 (103dc906...2575) in its
  notes and in `REJUDGE-FUR.txt` as the proof that the rule came before the reads. An added line would break that
  proof, so the file and its mode were left as they are (sha256 checked after the refused append: unchanged).
  The line, dated 08:04 PST 12-05, is in `/home/smarton/fasth3/private/blur-asserved/LINE-0625-ADDITION.txt`.
  Whether it goes into LINE-0625.txt (with the hash quoted again by task 1339's files) is the coordinator's call.

## Numbers (fur window, detail as a share of the picture's; mean of seeds 42-44)

Export of every row: libx264 veryfast crf 17, no B-frames, no sharpen; raw = frames as they are; asN = tone lift,
pin, N-frame fade; web = serving's own clips.

| frame | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 24 | 120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw  | 1.11 | 1.12 | 1.19 | 1.25 | 1.31 | 1.32 | 1.39 | 1.44 | 1.54 | 1.64 | 1.72 | 1.76 | 1.99 | 1.67 |
| as8  | 1.06 | 1.64 | 1.73 | 1.68 | 1.58 | 1.43 | 1.44 | 1.46 | 1.55 | 1.66 | 1.73 | 1.78 | 1.99 | 1.67 |
| as12 | 1.06 | 1.68 | 1.83 | 1.87 | 1.82 | 1.69 | 1.65 | 1.59 | 1.63 | 1.70 | 1.76 | 1.77 | 1.99 | 1.66 |
| as16 | 1.06 | 1.68 | 1.87 | 1.95 | 1.95 | 1.85 | 1.82 | 1.78 | 1.79 | 1.81 | 1.84 | 1.81 | 1.99 | 1.67 |
| web  | 1.06 | 1.67 | 1.76 | 1.71 | 1.63 | 1.46 | 1.44 | 1.48 | 1.56 | 1.67 | 1.75 | 1.83 | 1.92 | 1.80 |

TT Console LightX2V, same window, its own export: 2.39 / 2.45 / 2.31 at frames 8 / 24 / 120.
Per-seed rows, the whole-frame view, luma, the sharp rows and the flicker split are in `TABLES.txt`.

Flicker over frames 0-24 on still pixels (seeds 42 / 43 / 44): raw 0.280 / 0.305 / 0.436, as8 0.341 / 0.365 / 0.499,
as16 0.345 / 0.368 / 0.500. The total hides a shift: the 16-frame fade lowers frames 0-8 (0.56 to 0.45, mean) and
raises frames 8-16 (0.24 to 0.36). In the sign-text window seed 43 reads 1.036 times the 8-frame arm.

## Caveats

- One scene (the hedgehog start picture, first+last picture clips), three seeds.
- The look is an AI look at the sheets and zooms named above; no person looked.
- Web frame 0 reads -0.7 grey levels against the picture where our as8 reads 0.0: serving fitted the picture
  slightly differently from the driver's `ex4-first.png`. It does not move the detail rows (1.06 on both).

## Next step

None for this task. Follow-ups named in the hand-off: the seed-44 soft spot at frames 6-10 is a model-side
matter (covered by the blur work of order o496); the faint ghost of the served 8-frame fade at frames 2-4 is a
finding for serving to weigh.
