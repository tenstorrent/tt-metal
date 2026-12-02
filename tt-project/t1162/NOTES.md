# Task 1162: the ErosMax low-step file on the text scene, the device fed ComfyUI's input at every forward

Question: is every one of the 8 forwards of the ErosMax low-step file (v1t) on the device within PCC 0.99 of ComfyUI's
on the same input (text scene c4, seed 42, 448x256, 107 frames, LCM/simple, the four speed settings off)?

## What is here
- `drive_t1162.py`: task 1125's twin driver with two new arms. Arm x: after each forward the next forward's input is
  ComfyUI's saved `x-in-<n>` (video patchified to rows; audio times our audio sigma over the video sigma, the same
  mapping cmp1125.py reads it with), so each forward is a check of the model on the reference's own input. Arm y: the
  same with ComfyUI's RoPE frequencies (the file's rope.inv_freq). The clean estimate of each forward is
  `sample + sigma * model_output`, saved in `<name>.fwd.pt`.
- `run1162.sh`: the broker job (task 1125's run1125.sh; tree, build, caches, reference of task 1125 read; output under
  /home/smarton/fasth3/data/t1162/out/v1t.rb). Label v1t.rb = the four switched back by env before the load, on tree
  3159993419c8 (the tree of job 168, where forward 1 read 0.9940).
- `blx04-submit.sh`: copy of task 1125's. `chain1162.sh <name>`: the one job, then cmp1125.py over the twins.
- Checked on CPU before the submit (run 4243, 11:50 PST 12-02): the tree copy equals git at 3159993419c8; each saved
  x-in-(n+1) is (1-s)·x0-n + s·stepnoise-n to 1e-6 for video and audio, so x-in-<n> is the reference's input of forward
  n+1 (zero-indexed n); the driver collects.

## State
- Chain `a` launched with `ttp detach t1162-a` (see `a.log`, `a.results`, `a.state`, `a.ran`; `a.done` holds its exit code).
- blx04 job 250 submitted 11:51 PST 12-02 by run 4243 (10th in the broker's line then; 600 s, preemptable). The chain
  (pid file and log: tt-project/state/runs/4243/t1162-a.{log,rc}) waits on it and then writes `cmp-a.txt`.
  After a host reboot: relaunch `ttp detach t1162-a --idle-ok "waits on the blx04 broker" -- bash chain1162.sh a`
  (it adopts job 250 from `a.state`, no duplicate).
- `table1162.py cmp-a.txt` prints the per-forward table (video and audio, input and clean, '<' under 0.99).
- blx04 change ledger entry #6984: the data folder /home/smarton/fasth3/data/t1162.

## Next step, once `a.done` exists
1. `cat a.results a.ran`; job log `/home/smarton/fasth3/data/t1162/out/v1t.rb/run.log`, records `setup.jsonl` (the
   load record's `switches` proves the four off) and `v1t.rb-c4r-r-f8-<x|y>-s42.json` (`fed_inputs` 14 entries, `checks`).
2. Read `cmp-a.txt`: for arms x and y the input PCC of forwards 2-8 must be 1.0000 (the feed worked); the clean rows
   are the answer: PCC per forward against x0-<n>, video and audio, bar 0.99.
3. Append the rows to DIFF.txt and TABLE.txt in /home/smarton/fasth3/private/turbo-sampler/, update cell 4 of CELLS.txt,
   copy cmp-a.txt to its reference/ folder. A forward under 0.99 is reported with its number and a proposed next
   split; nothing further starts.
4. Known beforehand: audio forward 1 on the same input read 0.958 in job 168 (under the bar).

## Result (run 4255, 12:55 PST 12-02): done, nothing further runs
The "Next step" list above is done. blx04 job 250 ended 12:47 PST, exit 0, both arms, 14 fed inputs each, 0 sparse
forwards; the four off by env in the load record (`setup.jsonl`; block 0 reads HiFi2 for sdpa_mm and ff1_mm, '?' for
qkv_mm and agmm, which the driver cannot read). `cmp-a.txt` holds every row; `table1162.py cmp-a.txt` prints the table.
- Video: 8 of 8 forwards at 0.99 or more against ComfyUI's on the same input, in both arms
  (x: 0.99403 0.99227 0.99440 0.99285 0.99478 0.99663 0.99819 0.99943; y: 0.99374 0.99043 0.99465 0.99399 0.99558
  0.99596 0.99795 0.99942). So the free run's drift (job 168 arm c, 0.9940 to 0.897) is each forward's small gap
  growing, not a difference at a later forward.
- Audio: under 0.99 at forwards 1, 2, 4 in arm x (0.95771 0.98249 0.99113 0.98280, then 0.995+) and at forwards 1-4 in
  arm y (0.98676 0.98707 0.98443 0.98561, then 0.995+). A first-pass miss, reported.
- `xy1162.py` -> `xy-a.txt`: arm x against arm y (device against device, only the RoPE frequencies differ, at most
  0.37%): video 0.9962 0.9884 0.9952 0.9946 0.9956 0.9966 0.9986 0.9995; audio 0.9299 0.9865 0.9837 0.9922 0.9953
  0.9968 0.9983 0.9993. A change that small moves the clean estimate as much as the device differs from ComfyUI.
- Written: /home/smarton/fasth3/private/turbo-sampler/ DIFF.txt (new last section, two pointers in the TEXT SCENE
  section), TABLE.txt (last block), CELLS.txt (cell 4, its NOT RUN line, header), reference/cmp-each-forward-c4.txt and
  cmp-each-forward-c4-x-against-y.txt.
- Proposed and NOT started (needs the coordinator's word): CPU only, ComfyUI's forwards 1-4 of the text scene on its
  saved inputs with our RoPE frequencies, each against its own x0-<n>, audio and video. If ComfyUI's audio moves as
  much (0.93-0.99), the audio rows under the bar are the measure's spread at high sigma and the line closes; if it
  stays at 0.99 or more, compare the audio stream block by block at forward 1 on the device against ComfyUI's.
- The coordinator's 12:10 PST update (blx04 submits held 12:15-14:00 PST): no relaunch needed, job 250 had ended.
- blx04 change ledger entry #6984 (the data folder /home/smarton/fasth3/data/t1162, 85 MB) stays open until 12-16.
