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
