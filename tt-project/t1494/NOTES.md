# t1494 notes (ErosMax frame 0 against the start picture; CPU read, no build)

Run dir: tt-project/state/runs/5536. Data: /home/smarton/fasth3/data/t1494. Pages and rows:
/home/smarton/fasth3/private/erosmax-colour/t1494. Other tasks' worktrees are read only.

## Done
- 01:27 PST 12-08: rule addendum appended to /home/smarton/fasth3/private/erosmax-colour/RULE.txt
  ("Addendum 2026-12-08 01:27 PST (task 1494)"), before any clip was opened. Form p0c: g_0 = mag(picture)/mag(frame 0),
  0.90 <= g_0 < 0.990, on U,V of all frames, composed with 1487's prc. Hold clips (6): ex4 s44 42 43, ex1 s44, F1, F3.
  Changing clips (5): ex2 s44 42 43 (v1tp), ex2 s44 (v1te), F2.

## Inventory (by name, no clip opened)
- pictures: /home/smarton/fasth3/data/t1487/frames/{ex4,fa,mo}-first.png; data/t1449/frames/{ex1,ex2}-first.png
- HyperFlow 8: data/t1419/post/clips/hfs-ex4s-n243-f8-a-s4{2,3,4}-{raw,srv}.mp4
- LightX2V 4: data/t1419/post/clips/lxs-ex4s-n243-f4-a-s4{2,3,4}-raw.mp4; served data/t1360/x/lxh-ex4s-n243-f4-a-s4x.t1321.esrv.mp4
- Flash: data/t1474/post/flashld1-vs-flashd1/clips/flashd1-ex4s-n243-f6-a-s4x-raw.mp4 (no served export)
- ErosMax 2p: private/erosmax-colour/t1449/clips/v1th-ex4s-10-f8-2p-s4x.mp4 (raw); served data/t1360/x/v1te-ex4s-10-f8-2p-s4{2,4}.t1280.esrv.mp4
- ErosMax fast: private/erosmax-colour/t1449/clips/v1th-ex4fl-10-f3r1-2e-s4x.mp4 (first+last; raw; no served export)
- dumps: data/t1449/out/v1th/v1th-ex4s-10-f8-2p-s4x.{small,up,lat}.npy; data/t1487/out/v1th/{ex4s-s45,fas-s44,mos-s44}.{small,up,lat}.npy + .yuv
  no per-refine dump, no start-picture latent. Probe rows by text: data/t1449/rows/probe-ref.txt (probe1449.py).
- guard clips: see RULE.txt 23:45 addendum; fresh: private/erosmax-colour/t1487/confirm/{ex4s45,fa,mo}

## Next step
Step 2: colour at frames 0 2 4 8 24 120 against ex4-first.png for the five models (script tt-project/t1494/read1494.py).

## Step 2 done (01:35 PST): other models, frame 0 against the hedgehog ex4 start picture
Rows: /home/smarton/fasth3/private/erosmax-colour/t1494/rows-models.txt (+ .json); script read1494.py, list models.list.
Colour of frame 0 over the picture (raw export; 3 seeds each):
- ErosMax two passes 1.046-1.049 (mean 1.048); served export (t1280 esrv) 1.043, 1.052. Rises to 1.09-1.11 by frame 8.
- ErosMax fast recipe (first+last, 3 small + 1 refine) 1.042-1.044, flat to frame 8, 1.07 at 120.
- HyperFlow 8: 1.014-1.016 (served the same). LightX2V 4: 1.007-1.016 (served the same). Flash 6: 1.016-1.018 (no served export at hand).
- End condition 1 (HyperFlow or LightX2V within 0.01 of ErosMax): NOT met (gap 0.033 and 0.036). Step 4 goes ahead.
- Every model sits 1-2 % over the picture at frame 0; ErosMax 3.2-3.6 points more. U and V of ErosMax at frame 0: 1.053-1.059 and 1.037-1.039.
- Luma frame 0 minus picture: HyperFlow -2.0, LightX2V -1.4..-1.8, Flash -0.9..-1.2, ErosMax 2p -3.9..-4.1, fast -6.3..-6.4.
Slip to report in the hand-off: six task 1402 `lxf` clips were read once (inventory called them LightX2V); run1402.sh line 8
says they are full ErosMax + Mystic 0.25 + LightX2V adapter (mode h3-10eros-max-mystic). Rows dropped; nothing rests on them.

## Next
Step 3 stage split: text rows /home/smarton/fasth3/data/t1449/rows/probe-ref.txt, t1449 notes job 676; lossless .yuv frame 0 of
F3/F1/F2 (/home/smarton/fasth3/data/t1487/out/v1th/*.yuv) against picture vs raw export. Then step 4 (p0c on 11 clips), step 5.

## Step 3 done (02:00 PST): stage split
Rows: /home/smarton/fasth3/private/erosmax-colour/t1494/rows-stage.txt (+ rows-stage.json from stage1494.py).
picture 1.000 -> VAE round trip (CPU, task 1271) 1.035 -> bicubic hand-off decoded 1.010 -> learned upscaler output
1.050 -> 3 refines 1.054 -> raw export 0.000..-0.004 -> served export pins frame 0 to the picture (0.996), fade frames 1-3.
Not known: small latent at own size, device round trip of the picture, each refine's x0, device vs CPU decode. Job named,
not submitted.
Key for step 5: serving pins frame 0, so the user sees 0.996 -> 1.09 by frame 8; 1487's own-frame-0 trim leaves ~1.048
flat after frame 3, i.e. a 5 % step over frames 0-4 remains; only a picture-referenced gain removes it.

## Next: step 4
Write tt-project/t1494/p0c1494.py (import ramp1487/confirm1487 from worktrees/t1487/tt-project/t1487, read only):
p0c on the 11 clips of RULE.txt's addendum, rows against P-1..P-6 / Q-0, C-1..C-4, played pairs for three clips.

## Step 4 (01:50 PST 12-08): form p0c on 11 ErosMax two-pass start-picture clips, machine rows done

Script `tt-project/t1494/p0c1494.py` (rows | pair | table). Rows: `/home/smarton/fasth3/data/t1494/rows/<label>.json`;
table body `/home/smarton/fasth3/private/erosmax-colour/t1494/rows-p0c.txt.body`; crop sheets `.../t1494/crops/`;
played pairs (H44, F1, G1-44) `.../t1494/pairs/<label>-p0c-played-pair.mp4` + sheets. All machine lines pass on all 11.

label  g_0   g_8   total | colour over picture at 0 2 4 8 24 48 120, as served | p0c | frame 8 after serving's pin (emulated): as served, prc, p0c
H44   0.954 0.962 0.917 | 1.048 1.078 1.084 1.089 1.091 1.093 1.110 | 0.998 1.006 1.004 1.003 1.002 1.004 1.019 | 1.091 1.049 1.001
H42   0.954 0.954 0.911 | 1.047 1.074 1.082 1.096 1.097 1.103 1.107 | 0.998 1.005 1.002 1.002 1.000 1.005 1.008 | 1.099 1.049 1.001
H43   0.956 0.952 0.911 | 1.045 1.080 1.087 1.097 1.100 1.101 1.101 | 0.998 1.006 1.004 1.003 1.002 1.004 1.002 | 1.099 1.046 1.001
F3    0.953 0.951 0.906 | 1.047 1.081 1.088 1.096 1.094 1.103 1.104 | 0.997 0.996 0.998 0.998 0.993 1.000 1.002 | 1.103 1.049 1.001
F1    0.959 0.988 0.948 | 1.042 1.053 1.051 1.050 1.051 1.047 1.049 | 1.001 1.003 1.001 0.998 0.998 0.993 0.996 | 1.052 1.039 0.997
G3    0.961 0.985 0.947 | 1.039 1.047 1.051 1.055 1.060 1.060 1.067 | 1.002 1.006 1.006 1.005 1.006 1.007 1.013 | 1.056 1.041 1.001
G1-44 0.975 0.997 0.975 | 1.025 1.020 1.019 1.028 0.999 1.006 1.035 | 1.000 0.996 0.994 1.003 0.975 0.982 1.010 | 1.030 1.030 1.005
G1-42 0.977 1.004 0.977 | 1.023 1.019 1.015 1.006 0.974 1.014 1.037 | 1.000 0.995 0.991 0.983 0.951 0.990 1.012 | 1.008 1.008 0.985
G1-43 0.975 1.003 0.975 | 1.025 1.021 1.014 1.006 0.999 1.010 1.031 | 1.000 0.996 0.989 0.981 0.975 0.985 1.006 | 1.009 1.009 0.984
G2    0.973 0.991 0.973 | 1.028 1.028 1.030 1.034 1.063 1.023 1.014 | 1.000 1.001 1.002 1.006 1.034 0.995 0.986 | 1.036 1.036 1.008
F2    0.931 0.973 0.906 | 1.070 1.093 1.090 1.038 1.100 1.528 2.425 | 0.998 0.993 0.988 0.938 0.995 1.382 2.194 | 1.048 1.021 0.950

First pass (trimmed against as served, raw export): PSNR luma 46.3-48.7 dB, PCC chroma 0.9978-0.9991. Flicker ratio
1.000-1.005. Luma max diff 0.002-0.013. U and V apart at frame 0 after p0c 0.001-0.017 (< 0.03). Fur window detail
p0c / as served at 8 24 120: H44 1.000 1.000 0.996, H42 1.007 1.000 1.006, H43 1.000 1.005 1.000, F3 1.000 1.005 1.000.
The pin rows are my emulation of serving's pin step alone (cosine over 4 frames); on H44 it reads 1.025 1.057 at
frames 1 2 where the web downloads read 0.999 1.018.

Next: look at the crop sheets and one pair sheet per clip (P-6, C-1, pan background), write rows-p0c.txt (header +
body), step-4 note, step 5 recommendation, ROWS note, obligation receipt, result.json.

## State 2026-12-08 01:58 PST (steps 4 and 5 done)
- By eye: crop sheets H44, G1-44, F1 and pair sheets H44 sheet0, G1-44 sheet1, F1 sheet0 read before the numbers:
  no new artifact, the 8x difference is smooth and follows the saturated areas, pan background the same in both arms.
  The pair videos were not played by anyone.
- Rows written: /home/smarton/fasth3/private/erosmax-colour/t1494/rows-p0c.txt (summary, per-clip body and the
  recommendation section at its end). Every machine line of the addendum passes on all 11 clips.
- VBench not scored: `fasth3-score-bean up` says both Beanfield hosts do not answer (01:51 and 01:55 PST), the exabox
  connection is down, and nothing is scored on blx04. List ready: tt-project/t1494/score.list. Goes to the build task.
- Step-4 note sent 01:53 PST (it says 02:02 PST for the route check; the right time is 01:51 PST).
- Recommendation: build p0c as a second small commit after task 1487's landing (cell: task 1487's; bound
  0.90 <= g_0 < 0.990; proposed off key MINIMAX_H3_CHROMA_PICTURE_REF=0; cost on change clips and the pan cost in
  the rows file).
- Next: ROWS note, obligation receipt o569, tp-commit --check, result.json.
