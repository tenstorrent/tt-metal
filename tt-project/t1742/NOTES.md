# t1742 notes
- Step 1 (no device) done; its read is in RULE.txt (t1713) addendum 00:25 PST 12-13.
- Changed arm H1: patch handover.patch (MINIMAX_H3_LOWRES_HANDOVER, tree-ba296b215de6h1 on yyz2-c21u08 = hardlink copy of the staged tree + the patch), driver drive_flash1713.py (4th field of T1713_ARM = hand-over sigma index), env t1742ab-h1.env. CPU test test_handover.py: OK (window sigmas 0.825217, 0.471725, 0.147401, 0.049626 -> 0).
- Chain: chain1742.sh (ttp detach --idle-ok ... -- bash tt-project/t1742/chain1742.sh); data /home/smarton/fasth3/data/t1742.
- Next: collect rows (rows1713k.* adapted), measures, VBench via fasth3-score, pairs to /home/smarton/fasth3/private/flash-lowres-1212, note 'ROWS flash-lowres hand-over:'.

## 00:4x PST 12-13 rows builder
- t1742/rows1742.sh and rows1742.py: sed of rows1713k.* for arm h1 (data dir data/t1742, clips t1742-h1-ex4s-n243-f6-e-s<seed>[-h1]); form check compares only lowres steps and scale. Helpers stay in t1713/.
- Render chain1742 running detached (log state/runs/6845/chain1742.log, rc chain1742.rc), holds `ttp lock yyz2-c21u08`.
- Next: when chain ends -> check FIRST_TWIN_EQUAL/ARM_END, run `t1742/rows1742.sh h1`, fasth3-score for VBench (Beanfield, never blx04), pairs in private/flash-lowres-1212, note 'ROWS flash-lowres hand-over:'.
- Update o705 (Console LightX2V scoring) does not touch this task; nothing changed in the plan.

## 00:5x PST 12-13 run 6868 (rows read)
- ROWS-h1.md written (data/t1742/arms/h1): S held (11.97 vs 15.03 s, +3.97 s to 8.0), B MISSED (0.957/1.443/1.029; seed 42 = arm's own mask grows, swim 0.0906 vs 0.0628), P MISSED (flicker, pulse, frame 0 on seeds 42,43), A held, V pending.
- Against l2 (same 2+4 but hand-over sigma 0.47): static text flicker better (1.08/1.11/1.05x vs 1.22/1.23/1.15x), detail at frame 24 2.54 vs 4.11 (stock 2.11), but pulse worse (0.058 vs 0.024; stock 0.022) and frame-0 PSNR worse (-1.07 dB vs +0.2). Suspect the changed tail (last forward at sigma 0.0496 to clean; stock ends 0.0155->0). Next arm H2: hand-over sigma[1], full forwards on grid steps 1,2,3,5 (skip 4), count stays 6.
- Running: vb1742 (fasth3-score list, Beanfield yyz2-c21u08 CPU), pairs1742 (fasth3-cpu, pairs to private/flash-lowres-1212/pairs). Next: wait rc files, rerun `rows1742.sh h1` (judges V), copy ROWS-h1.md to private/.../rows, write note 'ROWS flash-lowres hand-over:', result.json.

## 01:1x PST 12-13 final
- V held; ROWS-h1 final: S held, B MISSED, P MISSED, V held, A held. Verdict MISS. Rows copied to private/flash-lowres-1212/rows with ROWS-flash-lowres-handover.md. Next arm if asked: H2 (hand-over sigma[1], full forwards on grid steps 1,2,3,5).
