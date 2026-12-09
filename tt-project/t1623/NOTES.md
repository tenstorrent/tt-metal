# Task 1623 notes (Flash: does fp32 accumulation hold the camera?)

## State at 03:30 EST 12-09 (run 6123)
- Pass line written before any clip: `PASSLINE-1623.md`.
- Step A job files (copies of task 1577's, patched): `run1623.sh`, `arm1623.sh`, `chain1623.sh`, `blx04-submit.sh`
  (current template), `drive_clips1623.py` (fp32 arming on the attention op: T1623_SDPA_FP32=1, pairs 128x512 then
  128x256, record `t1623` in setup.jsonl and each clip json), `sway.py`.
- Arms: `flasho10` (arm O) and `flashofp10` (arm O with fp32 accumulation on the attention op), one job, one box.
- Plan: `wex4s-n243-f6-a-s42,ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s45` (first clip is a warm-up).
- Clips land in `/home/smarton/fasth3/data/t1623/clips/<arm>/`.
- Launch: `FASTH3_BLX04_REASON="..." ttp detach chain1623 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1623/chain1623.sh camA "<plan>"`.

## Next step
1. Check mode: `bash tt-project/t1623/run1623.sh 632e733c626087492d717b6d6af0542bfe0d98a1 check "<plan>"`.
2. Launch the chain (blx04 was free at 03:28 EST; lanes d30u08, c21u08, d26u08 busy with 2-3 waiting).
3. After the job: sway.py + xc/crops per seed, noise hashes equal, seconds per clip, pairs into
   `/home/smarton/fasth3/private/flash/camera-fp32/`, `FIRST:` note.
4. Step B: forward-0 read with a matmul census and forced fp32 on the feed-forward matmuls (copies of task 1608's files).
