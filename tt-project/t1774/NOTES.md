# Task 1774: fasth3-score --device (device backend of the VBench scorer on yyz2-c21u08)

State (run 7016, 12-13 10:17 PST): built and committed in the harness repo (b4fbcf48: bin/fasth3-score-device, `--device` in bin/fasth3-score).
Check job started detached 10:14 PST (`ttp detach score-device`, log and rc in state/runs/7016/score-device.{log,rc});
list tt-project/t1774/t1774-check.list, logs tt-project/t1774/check/{a,b}.log, state in
state/fasth3-score/device/t1774-check.list-e6ec8315/ (send-N.log, tt-run1.json), ledger entry 9968 (the helper closes it).
On the box since 10:16:06 PST under the lock.

## Design
- `bin/fasth3-score --device` calls the new `bin/fasth3-score-device --list FILE`.
- Helper: rows as in fasth3-score (`<clip> <tag> <dims or -> <log>`); tags `[A-Za-z0-9._-]+`, no duplicates.
  name = list basename + 8 hex over the rows; state in `state/fasth3-score/device/<name>/`.
  Clips go as `<tag>.mp4` to `/mnt/raid/smarton/fasth3-c21u08/t1758/in-<name>/` with `ttp copy -- rsync`.
  Ledger entry per folder (`ttp machines change add yyz2-c21u08 ... --expires 2d`), closed after both folders are removed.
  Send: `ttp lock --timeout 900 yyz2-c21u08 -- ssh -n yyz2-c21u08 "bash $M/drv/box1758.sh folder 1 $M/in-<name>"`.
  rc 0 done, 7 send again, 75/255 wait 60 s and retry (12 waits, then exit 75), 76 exit 75 (Quad soak), else fail with log tail.
  Result: `$M/out/in-<name>/tt-run1.json` (dims per tag, `flow_magnitudes`). VB line with `"backend": "device"`.
  CPU-RESCORE: pairs over `6.0*min(h,w)/256` within 2 of `round(4*(pairs+1)/16)`.
- Check clips: a and b of tt-project/t1758/picks.tsv; CPU rows in /home/smarton/fasth3/data/scorer-wide/out/cpu-run1.json.
  Tolerance: subject 0.003, background 0.004, imaging 0.002, motion 0.002, dynamic 0.

## Next step
1. When score-device.rc exists: read check/{a,b}.log, device minus CPU per dimension against
   /home/smarton/fasth3/data/scorer-wide/out/cpu-run1.json; note `ROWS score-device:` with the seconds a clip (send log).
2. Holds: `ttp machines change edit 9949 --expires 2027-01-10T12:00:00-08:00`; check the box has no in-t1774-check* folder and 9968 is closed.
   Does not hold: take the rule out of the usage text of bin/fasth3-score (a second harness commit) and say what differs.
3. tp-commit tt-project/t1774 (list, logs, notes); result.json with `message`, cells route and first-job-check, no_push.
