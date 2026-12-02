# t1147: second clean-up of blx04's data folder (2026-12-02, times PST)

Folder: `/home/smarton/fasth3/data`. Measure: the disk check's own, `timeout 120 du -sxBG` of the folder.
The check refuses submits above 1150 G. The check and its line were not touched.

## Result

| | G | time |
|---|---|---|
| before | 1122 | 05:22 (`du-before.txt`) |
| after | 1003 | 05:43 (`du-after.txt`, per folder in `du-after.raw`) |
| deleted after that count | 1.7 | 05:44 (t792 wpc npy) |

- Goal was under 1000 G: missed by about 1 to 3 G. The spec allows one whole-folder count at each end, so
  there is no later reading; running tasks (1140, 1125, 1123) write to the folder all the time.
- This task deleted 85.5 G in 592 items, no failed delete (`deleted.log`). The folder fell 119 G between the
  two counts; the other 35 G or so went through other tasks' own clean-ups.
- Room under the line at 05:43: about 147 G. Task 1123's 140 G row fits alone (about 7 G to spare), its 77 G
  row fits alone; both at once (217 G) do not.
- `/home` had 626 G free at 05:44 (limit 300 G).

## Deleted (85.5 G)

| row | what | items | G |
|---|---|---|---|
| 1 | t1048/out yuv | 76 | 19.4 |
| 1 | t1065/out yuv, and `t1065/lossless` | 27 + folder | 7.1 + 1.9 |
| 1 | t1059/out yuv | 14 | 4.9 |
| 1 | t1062/out yuv | 6 | 2.1 |
| 2 | t914/out npy | 56 | 16.2 |
| 2 | t767 csv | 3 | 2.1 |
| 2 | t871 pt | 10 | 1.8 |
| 3 | build trees of 56 finished tasks (each a plain export with its commit in git) | 111 | 24.7 |
| same kind | t913/out npy | 2 | 0.6 |
| same kind | t792/out/wpc1, wpc2, wpc4 npy | 6 | 1.7 |
| 5 | exported mp4 of t1048 (192), t1066 (48), t1072 (40), each with a copy of the same name, size and first and last 64 KiB under `private/` | 280 | 3.0 |

Rows 1 to 3 freed 80.2 G, under 90 G, so the clips row ran. Trees deleted: t809 t864 t875 t884 t893 t897
t900 (2) t903 (2) t908 t913 t914 (2) t916 (4) t927 (6) t933 (4) t941 (3) t946 t955 t958 (3) t959 (2) t960 (3)
t962 (7) t970 t971 t972 t974 (3) t977 (2) t979 (8) t985 t990 t1001 t1003 (3) t1006 (2) t1007 (9) t1018 t1020
t1030 t1036 t1037 t1039 (3) t1045 t1048 t1049 t1059 t1062 t1065 t1066 t1070 (3) t1072 t1079 t1081 t1082 t1086
t1092 t1098 t1102 t1115 (4).

Checks before each delete (`plan1147.py`): the task is finished and numbered under 1122; the folder is not on
the keep list and not LTX work; no file in an open task's tt-project folder names it; the broker's job list
does not name it; no symlink from outside resolves into it; hard-linked files are left; no process has a file
open in it (`lsof`). Every `rm` in the `del-*.sh` scripts carries a literal absolute path.

## JIT row: waits for its times

The list allows each JIT cache 24 h after its last write, and never t925's copy.

| folders | G it frees | may go from |
|---|---|---|
| t789 group without t875: t789 t811 t856 t864 t865 t884 t893 t897 t903 t906 t913 t955 | 7.0 | 17:16 12-02 |
| t1115/jit | 11.9 | 20:57 12-02 |
| t875/jit | 16.8 beyond t925's copy (11.4) | only once task 925 closes: its `prep925.sh` copies from it |

`jit1147.sh` does this row without a model run at 21:00 12-02 (the hand-off's `on_pass_cmd`). It reads the
task list, the broker's job list and the symlinks again, leaves a folder that was written to after the list's
time or that an open task names, deletes the rest and writes the closing hand-off. Each run writes to its own
`jitrun-<time>/`. The list's "about 28 G" for the two rows is not reachable while task 925 is open: 18.9 G is.

Dry run at 05:52 with the clock set to 21:00 (`JIT1147_DRY=1`, nothing deleted; `jitrun-1202-055213-dry/`):
65 open tasks and 10394 symlinks read in 45 s, no folder written to after its list time, 13 folders pass the
checks (18.9 G counted once, t925's copy and t875/jit first), t875/jit is left. The whole run should take about
6.5 minutes of the 10 the daemon gives it: an open-file check costs about 10 s per copy of 200,000 files. If it
is cut off or any check fails it exits non-zero and a model run wakes; running it again is safe.
A folder's size in the JIT delete log counts the files other copies share; `ok-sizes.txt` has the room freed.
In the dry run's folder `run.log` has the full first pass; `plan-jit.out` is the re-check of four folders after
logs were left out of the open-task check (task 901's chain log names t884 and t893 only as queue neighbours).

## What else could go, and what each item needs

| item | G | needs |
|---|---|---|
| clips of the clips row with no same-name copy under `private/`: t1081 11.2, t1082 4.0, t1066 3.7, t979 3.4, t1098 3.3, t1072 2.7, t1064/arms 2.5, t1020/out 2.0, t1048 0.7 | 31 | the user's word, or a copy to `private/` first. About 1.8 G of them have a same-size copy there under another name (t979 102 files, t1020 29, t1082 20, t1048 20, t1098 4) |
| t875/jit | 16.8 | task 925 closed, or its prep script pointed elsewhere |
| t1104/jit | about 6.5 | a place on the approved list (finished task; t1104/ref is read by task 1125, t1104/port is on the keep list) |
| JIT caches in keep-list folders (t1029 12.2, t1101 6.2, t1094 6.0, t940 4.4, t1060 2.3) | 31 | the keep list lifted for them |
| JIT caches of open tasks or named by them (t1100, t1106 and the tasks from 1122 up) | about 94 | those tasks closed |
| t792/out/seam npy | 3.5 | task 915 closed (its chain reads them) |
| latents beside kept clips (pt, lat.npy): t1081/out 0.9, t1082/out 0.5, t1098/out 0.4, t1072/out 0.3, t808/lat 0.2, t1066/out 0.2, t979 0.2 | 2.7 | a decision that device runs may make them again |
| build trees of t1100, t1104 (3), t1106 | 1.1 | open tasks read those folders; and t1131's 3 trees once the folders from 1122 up are allowed |
| t1048/dit_cache | 4.4 | a place on the approved list |

Not approved, left as they are: t498 text encoder 24.5 G and t503/cache 2.6 G (LTX, stopped), the linked
stores t772 70 G, t807 39.6 G and t648 39 G, t764/masks 8.4 G (task 901 names it), t828/dit_cache (linked by
task 925).

Largest folders at 05:43: t1060 118 G (keep list), shared 77, t1140 71 (running), t772 70, ltx25 66, t1125 64
(running), t1123 48 (running), t940 45, t807 40, t1135 39 (queued), t648 39, t789 28, t498 24.5,
gemma-3-12b-it 22.7, t1029 16, t1124 14, t1136 13, t1081 12, t1115 12, t1104 10.6. Open tasks' folders hold
269.8 G in all: the next relief comes when tasks 1140, 1125 and 1135 finish and clean up.

## Files here

`scan1147.sh` (the one read-only pass), `sum1147.py`, `plan1147.py` (checks, writes `del-<row>.sh`),
`clipsize1147.py`, `del-*.sh` (what ran), `deleted.log` (every delete, size, time), `plan-*.out`,
`jit-sizes.txt` (all 47 JIT folders by class), `jit1147.sh` and `jit_result1147.py` (the JIT row).
The raw scan lists (`files.raw`, `links.raw`) are not committed: 4 MB, and stale by now.
