# Task 1774: fasth3-score --device (device backend of the VBench scorer on yyz2-c21u08)

State (run 7016, 12-13 about 10:25 PST): design settled, nothing built yet.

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
1. Write bin/fasth3-score-device, hook `--device` and the usage text into bin/fasth3-score.
2. Detached first job on clips a and b; notes `FIRST: score-device`, `ROWS score-device:`.
3. If it holds: `ttp machines change edit 9949 --expires 2027-01-10T12:00:00-08:00`; commit in the harness repo; hand-off.
