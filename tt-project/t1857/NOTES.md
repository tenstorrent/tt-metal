# Task 1857 notes (LightX2V + reference sheet: arm s7 with first + last and on a second scene)

Measure and notes only. no_push. Rule: RULE-fl.txt (committed before any clip).

## State (run 7250, 23:40 PST 12-13)
- Box: yyz2-d30u08, through its broker with the kit (templates/broker-box/send.sh, job.sh).
  Reason: yyz2-c21u08 has 48 G free on /mnt/raid (floor 150 GB) and neither reference device weights, ref2v adapter
  files nor tree b5fe2096ada7; yyz2-d35u02 cannot build a device-weight entry in 600 s and its serving worker is busy;
  yyz2-d30u08 has both arms' device weights (4-step x1.0, 8-step x0.7), both adapter files, the tree and the inputs.
  Picker at 23:34 PST: c21u08 0 s, d35u02 660 s, d30u08 878 s. d30u08 at 23:36 PST: load 68, 18840 G free, READY, no HOLD.
- Scene A inputs: /home/smarton/fasth3/data/ref-cells-base/in-novel/ (first.png, last.png, prompt.txt, sheet.png);
  the same four files are on the box at /mnt/raid/smarton/fasth3-d30u08/t1789/in and t1810/in.
- Design: one broker job per cell (A-fl, B-start, B-fl), both arms in the job (tw first, then s7), each arm one pytest
  process: load, warm clip seed 41 (not kept), seeds 42-44. Budget 570 s. Resumes from per-clip done files.
- Nothing submitted yet. No files on the box yet.

## Next step
1. drive1857.py (from t1831/drive1831.py) + box1857.sh (from t1831/jobb1831.sh, under kit job.sh); ttp killscan.
2. Stage /mnt/raid/smarton/fasth3-d30u08/t1857 (job.env, scripts, in-A).
3. Send cell A-fl: ttp detach a1857 --idle-ok "waits on the yyz2-d30u08 broker" -- send.sh run yyz2-d30u08 1857 afl 570 ...
4. Read cell A, apply the stop rule, then cell B.
