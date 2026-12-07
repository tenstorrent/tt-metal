# Task 1436: old Eros CPU reference, part 2 (seed 43 and the reference-picture clip)

Order o569 (urgent). No tree change (`no_push`). Times are PST (the host clock is UTC: PST = UTC - 8).

## State at 06:40 PST 2026-12-07 (run 5200)

Both renders run. 4 s clips: 107 frames, 1344x768, hedgehog ex4 start picture, the authors' code (ComfyUI) on host CPUs,
float32, 26 threads on cpus 6-31 (weka keeps cpus 1, 2; cpus 0, 3, 4, 5 stay free), one forward per piece, state saved after each.

| cell | box | key on the box | post name | recipe | first forward started |
| --- | --- | --- | --- | --- | --- |
| A-s43 | yyz2-d35u08 | ex4-s43-f107-served4-olderos | cpu-served4-s43 | served: one pass, 4 full-size forwards, Euler, seed 43, file q7a (10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors) | 06:29:12 |
| B-q7r | yyz2-b20u20 | ex4-s44-f107-r2v4-olderos | cpu-q7r-s44 | reference-picture clip: model h3-10eros-r2v, one pass, 4 forwards, Euler, seed 44, the published file 10Eros_Max_h3_ref2va_beta2_pruned.safetensors (sha256 f2b985d2...e455) | 06:29:19 |

- Weights were checked by sha256 on each box (`push.done`). Start noise is the device twin's:
  A 8507da4331f361f4 / 95aa470226dcbd33 (twin S-ex4-4-srv-s43), B 291b63a011ae4d3c / 52374fc7a3026b0c (twin R-ex4-4-ref-s44).
- Estimates from task 1417's rates on the same box type (about 70 min a piece): first RATE rows about 07:40, forward 4 about 11:10,
  clips about 11:20-11:40. B may be slower per forward. Not known until B's first piece ends: whether ComfyUI loads the published
  q7r file cleanly.
- Files on each box only under `/home/smarton/fasth3-ref1436`. Change ledger entries: 7798 (yyz2-d35u08), 7799 (yyz2-b20u20),
  undo `ssh <alias> rm -rf /home/smarton/fasth3-ref1436`, ending 2026-12-10 06:22. Quad was told first (note 5ae9a6fb2442e4e0).
- Boxes of task 1417 and of task 1437 are not ours: left alone.

## What runs without a model

- On each box: `bf1436.sh` (driver, one forward per piece) and `guard1436.sh` (leaves at the next saved forward when `job/stop`
  is set). Rows in `/home/smarton/fasth3-ref1436/results.txt` (NOISE, RATE, DONE, FAILED, YIELD) and `rows.txt` (one per piece).
- On blx04: `bfpost1436.sh`, detached as `post1436w` (log and rc: `tt-project/state/runs/5200/post1436w.log`, `.rc`).
  Every 3 minutes it reads each box's rows into `/home/smarton/fasth3/data/t1436/watch/<BOX>.txt`. At a clip's RATE row it posts
  the `RATE:` note with the finish time marked as an estimate (`watch/<NAME>.rate`, `.eta`; `.rate.fail` if the note failed).
  At each new piece row, and after 100 minutes without one, it records progress on o569 (`watch/progress.last`). At a DONE row
  it encodes on the box (`bfenc1436.sh`: raw x264 veryfast crf 17 mbtree=0), copies the clip to
  `/home/smarton/fasth3/data/t1436/bf/<KEY>/` and runs `post1436.sh`, which leaves the rows' inputs in
  `/home/smarton/fasth3/data/t1436/post/<NAME>/` (DONE there) and the clips, crops, stack and difference videos in
  `/home/smarton/fasth3/private/blur-olderos/ref2/<NAME>/`.
- Wake probe: `bash tt-project/t1436/probe1436.sh` (read-only, no ssh). It passes when a clip's rows' inputs are ready or given
  up, a box reports FAILED or YIELD, a RATE note or a progress record was missed, the watcher ended early, or a render is late.

## Next step, by the probe's line

- `<NAME>: rows' inputs ready`: read `post/<NAME>/` (perframe.txt, first.txt, dark.txt, bgkept.txt, swim.txt, pub.txt), look at
  `crops-*.png`, `crops-sign-*.png`, `stack-*.mp4` and `diff-*.mp4`, then post `ROWS olderos-ref2 A` (or `B`) beside the device
  twin measured by the same tools, with the verdict by `RULE-REF4S.txt` as it stands, the kept_min and cam_px_s rows, the model
  card differences (task 1417's NOTES.md), the reconcile line (seconds per forward x 4 + decode = clip time, residue named, from
  results.txt, rows.txt, run.log, done.json) and what is not known. Then `touch /home/smarton/fasth3/data/t1436/probe/<NAME>.rows`,
  clean the box (`bfrun1436.sh <alias> <script that removes /home/smarton/fasth3-ref1436>`), `ttp machines change close 7798`
  (or 7799) and tell Quad the box is free.
- `<NAME>: rows' inputs given up`: read `post/<NAME>/enc.log`, `copy.log`, `post.log`; fix; remove `GIVEUP` and `tries`; restart
  the watcher if it ended.
- `<BOX> reports N FAILED or YIELD rows`: `bash tt-project/t1436/bfstat1436.sh <BOX>`; fix and restart (`bfgo1436.sh`), or post
  the row's text (if the published q7r file does not load in ComfyUI: B cannot be rendered from it, say so); then
  `echo N > /home/smarton/fasth3/data/t1436/probe/<BOX>.bad`.
- `the RATE note of <NAME> was not sent`: post it by hand from `watch/<NAME>.rate.fail`, write `watch/<NAME>.rate`, remove the
  `.rate.fail`.
- `no progress record taken in 115 minutes`: `ttp obligation progress o569 "<state>" --task 1436` (the option after the text),
  then `date +%s > watch/progress.last`.
- `the post watcher ended with clips left`: read its log, restart it detached under a new name and set that rc file in the probe.
- `<NAME> is 45 minutes past its estimated end` or `no RATE row by 08:45`: `bfstat1436.sh`; post the new estimate; then
  `touch probe/<NAME>.late`.

## Rows of the device twin A from the same tools (test run of post1436.sh, 06:15)

S-ex4-4-srv-s43: still 23%, flicker 4.03, fur detail f8 1.24 / f24 1.28 / f96 2.79, luma +1.1 / +0.8 / -6.5; static text 3.52,
leaves 1.21; frame 0 against the start picture Y0 = 0.862*pic + 11.8; kept_min 0.63; cam_px_s 3.34. Served old Eros pushes the
camera in (seed 43 until the hedgehog leaves the frame): judge softness on frames 8 and 24 and name the push-in apart.
TT Console LightX2V row: 2.39 / 2.45 / 2.31.

Twin B (R-ex4-4-ref-s44, from the regress record): detail 0.99 / 1.79 / 1.45, kept_min 0.679, render 100.8 s. Its record names
neither its weights nor whether the picture was the cutout. Serving's q7r.safetensors (sha256 5aa6145e...) differs in bytes from
the published file of the same size; serving cuts a non-sheet picture onto a plain backdrop, the authors' code has no such step.

## What differs from task 1417's set-up beyond names

Driver stop flag (exit 4) and a guard started with the driver on every box; imageio-ffmpeg added in the venv step; the ComfyUI
tree fetched from GitHub and checked against blx04's sha256 list (`comfyui.sha256`); q7r fetched in place of q7a on the
reference-picture box; a small-files push script and the `bfgo1436.sh` wrapper; post additions (kept_min and cam_px_s rows, sign
crops, the ref2 folder); the watcher posts the RATE note and the progress records without a model.

## Seen in this run

- `ttp detach` takes no `--step` before the command.
- `ttp obligation progress o569 --task 1436 "<text>"` fails (rc 2); the option goes after the text. The first watcher
  (`post1436`) had it the wrong way and was stopped and replaced by `post1436w` at 06:35.
- `ttp occupancy <yyz2 box> --step test` prints "no source registered for this box".
