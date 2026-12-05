# Task 1328: two passes 3 small + 1 full on ErosMax stream clips (order o497)

Result folder: /home/smarton/fasth3/private/stream-2pass (R). Data: /home/smarton/fasth3/data/t1328 (ledger entry 7378).
Run 4826 (first run), started 05:38 PST 12-05.

## What exists
- R/RULE-SHARP2P.txt: written 05:46 PST before any export was read; dated lines D1-D4 added after the coordinator's
  update of 05:40 PST (the line 1.20 / 1.32 / 1.22 with MARGIN=16, the Euler set, the web two-pass reads).
  Never rewrite it: only add dated lines.
- R/TABLE-SHARP2P.txt: built by `python3 tt-project/t1328/table1328.py R > R/TABLE-SHARP2P.txt` (rebuild when a
  detached job below ends). Section A = step A verdict per set, B = every export, C = the line and Console, D = web shapes.
- Step A, LCM set (task 1316's frames: served Euler, two-pass arms LCM), deciding export st.sharp: PASS for 3+1 and
  for overlap 32 + 3+1 on seeds 44 and 42. ROWS note sent 06:12 PST.

## Detached jobs of run 4826 (logs and rc in tt-project/state/runs/4826/)
- post1328 (post1328.sh): LCM set, modes st.sharp st me.sharp me. Ends "all done".
- web1328 (post1328x.sh web): task 1315's 4 small + 3 full frames (W43, served WSV; seeds 44, 42, 43) and task 1317's
  8 small + 3 full frames (W83-s44 LCM, W83e-s42 Euler). Marker R/log/done.web.
- copy1328 (copy1328.sh): rc 0, four Euler dumps of task 1324's job 738 (seeds 44, 42) in data/t1328/eu, crc-checked.
- eu1328 (post1328x.sh eu): the Euler set SRVe / 2Pe, modes st.sharp st me.sharp me. Markers R/log/done.eu.<mode>.
- vb1328: rc 0, VBench of the six LCM st.sharp clips (exabox job 258274 on bh-glx-110-a08u14, 452 s).
All CPU steps go through fasth3-cpu, so the three post jobs take turns step by step.

## Next steps
1. When R/log/done.eu.st.sharp exists: VBench of SRVe-s44/42 and 2Pe-s44/42 st.sharp through
   `fasth3-score --list R/vb/list-eu.txt` (detached), rebuild the table, read lines (i)-(iv) of 2Pe against SRVe.
2. When R/log/done.web exists: rebuild the table, send the second ROWS note (web flicker cost and background rows).
3. Step B: task 1324's stream-pair verdict (RULE-RATE.txt part 4) in
   /home/smarton/fasth3/private/head-dip-rate/table.txt and table.json, and its HEAD10 note.
   Clears + step A passes for the Euler arm: one note to sulphur (keys, Euler, upscaler, overlap 32, sharpen kept).
   Otherwise: the proposal with pairs and the per-seed table.
4. Step C only after B clears: one blx04 job, second first+last-frame scene with camera motion, seeds 44 and 42,
   served 4 against 3+1 with overlap 32, no old Eros arm.
5. When the Euler exports are checked: remove data/t1328/eu/*.yuv and close ledger entry 7378's undo.
