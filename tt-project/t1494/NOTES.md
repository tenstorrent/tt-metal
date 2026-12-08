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
