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

## State at 23:45 PST 12-13 (after the reads; nothing sent yet)
- Box: yyz2-d30u08 (lane T=/mnt/raid/smarton/fasth3-d30u08). Both arms' device weights are there (4-step x1.0, 8-step x0.7),
  both adapter files in $T/models/lightx2v-h3-turbo, scene A inputs in $T/t1810/in (first.png last.png prompt.txt sheet.png).
- Driver plan: tt-project/t1857/drive1857.py = drive1831.py patched (env T1857_*, T1857_CELL = A-fl / B-start / B-fl,
  arms tw and s7, last picture anchored 'last' with N_ANCHOR 2 on -fl cells, event times, chip clock from
  /sys/class/tenstorrent/*/tt_aiclk, per-frame d(n), look frames 218/226/234/240 added).
- Box script plan: tt-project/t1857/box1857.sh <cell> = jobb1831.sh's env block run twice (tw, then s7) in one broker job
  under the kit's job.sh (templates/broker-box/send.sh run yyz2-d30u08 1857 <tag> 570 ...), no lock of its own.
- Clips stay on the box (raw copies run 1 MB/s): a CPU post step on the box encodes colour + difference videos with PyAV
  (venv has av 17.1.0) and computes still-area flicker (h3_clip_measures.still_flicker in the tree there); only small
  files come back.
- Scene B candidate: old-town street, /home/smarton/fasth3/data/t1070/fixture/{first,last}.png, prompt = video_prompt of
  case.json there. No sheet of its own exists: build one in sheet1789.py's form (ginger cat panels + street panels).
- Next: write the two scripts, killscan, `ttp machines change list yyz2-d30u08`, stage $T/t1857 (job.env, scripts, in-A),
  send cell A-fl (tag afl) detached, then hand off waiting on `send.sh probe yyz2-d30u08 1857 afl`.

## State at 23:52 PST 12-13 (5th compaction of run 7250)

- Update of 23:45 PST taken (owner's agent message id 5688): besides cells A-fl / B-start / B-fl this task adds (1) a
  clean time (both arms in one job, 1-minute host load and chip clock beside each row; over load 20 = "not clean"),
  (2) still-area flicker beside the TT Console LightX2V clip of the scene on equal encodes + one 2x crop pair in motion
  (s7 beside the twin, real speed), (3) only if s7 passes A-fl: arm `s6` (same file, strength 0.7, 6 forwards,
  shifts 12 / 3), read by the same rule (s6 is not named in RULE-fl.txt; the rule file is not rewritten).
  Order 5689 (Flash work to ltx-rt-mac) changes nothing here.
- Scripts written: `mk1857.py` (patches t1831/drive1831.py into `drive1857.py`: arms tw / s7 / s6, cell by T1857_CELL,
  last picture anchored 'last' on -fl cells, chip clock, event times `ev`, per-frame d(n)), `box1857.sh <cell> [arms]`
  (the broker job's body on yyz2-d30u08; exit 7 = stopped on time, send again; resumable per clip).
- The picker is tt-buddy's `/home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick` (read-only). 23:49 PST it
  printed yyz2-c21u08. Box reason line: yyz2-c21u08's broker hold has ended, but the box has 52 G free on /mnt/raid
  (floor 150 GB) and neither the reference device weights, the adapter files nor tree b5fe2096ada7, and a device-weight
  build (503 s) does not fit a 600 s job beside the clips; yyz2-d35u02 takes no FastH3 job while the serving worker
  runs there; yyz2-d30u08 has both arms' device weights -> every job of this task goes to yyz2-d30u08.
- Next: stage `/mnt/raid/smarton/fasth3-d30u08/t1857` (job.env, drive1857.py, box1857.sh, in-A/), ledger entry, then
  `ttp detach a1857 --idle-ok "waits on the yyz2-d30u08 broker" -- tt-project/harness/templates/broker-box/send.sh run
  yyz2-d30u08 1857 afl 570 "t1857 cell A-fl tw + s7" -- bash /mnt/raid/smarton/fasth3-d30u08/t1857/box1857.sh A-fl`;
  probe: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1857 afl`.
