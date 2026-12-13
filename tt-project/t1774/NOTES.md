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

## Result (12-13 10:20 PST): the device route holds
Check job on yyz2-c21u08: 10:16:06-10:17:44 PST, 100 s, rc 0, one job (box1758.sh folder mode, its first device run).
Device minus CPU (CPU rows: /home/smarton/fasth3/data/scorer-wide/out/cpu-run1.json), tolerance in brackets:
| clip | subject (0.003) | background (0.004) | imaging (0.002) | motion (0.002) | dynamic (0) |
| a (camera motion) | -0.000021 | -0.000412 | +0.000513 | -0.000008 | 0 (1 both) |
| b (start picture) | -0.000051 | -0.000021 | +0.000011 | +0.000012 | 0 (0 both) |
Scorer seconds: 53 s clip a (first of the process), 25 s clip b. Pairs over 18.0: a 80, b 11 of 80 (flips at 20): no CPU-RESCORE line.
Files: check/{a,b}.log (the VB lines), check/tt-run1.json (the result file), check/send-1.log (the job's output).
After the job: folder in-t1774-check.list-e6ec8315 and its results are gone from the box (ls 10:19 PST), ledger entry 9968
closed by the helper 10:17 PST, 100 s in box hours, ledger entry 9949 now ends 2027-01-10 12:00 PST.
The rule stays in the usage text (harness commit b4fbcf48). Nothing is left to do but the hand-off.

From now on: `ttp detach <name> --idle-ok "waits on the yyz2-c21u08 lock" -- tt-project/harness/bin/fasth3-score --device --list FILE`
(one clip: `tt-project/harness/bin/fasth3-score --device <clip.mp4> <tag> [dims]`).
