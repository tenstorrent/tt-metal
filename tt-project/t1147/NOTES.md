# t1147: second clean-up of blx04's data folder (2026-12-02, times PST)

Folder: `/home/smarton/fasth3/data`. Measure: the disk check's own, `timeout 120 du -sxBG` of the folder.
The check refused submits above 1150 G at the time of the clean-up; its line is 1300 G since later on 12-02.
The check and its line were not touched.

## Disk read at 12:37-12:50 PST 12-02 (the spec's Update; read only, nothing deleted)

**For the coordinator: nothing to raise, one task to steer.** Both lines pass now with room: the data folder
holds 1152.5 G (148 G under the 1300 G line) and /home has 478 G free at 12:50 PST (178 G over its 300 G line).
The drop since 11:57 PST was ours, and it was two one-off writes, not a steady rate: task #1140 and task #1123
each wrote a 62.1 G device weight cache (a Sulphur 3 base with LightX2V). The five tasks started at 11:40-11:57
PST wrote only JIT kernel caches, 36 G together. Raising the 1300 G line would not help: /home's own line is as
near. Steer task #1123: its script counts a weight cache at 39 G, the ones it writes now are 62.1 G, and its next
row (m025hf) writes a second one after the 14:00 PST restart. About 225 G comes back when task #1140's chain
(100.7 G, deleted at its last step) and task #1123's current base (123.8 G) finish; running task #1140's
remaining job early after 14:00 PST is the quickest relief.

### Free room on /home

| time PST | G free | drop a minute | who read |
|---|---|---|---|
| 11:57 | 662 | | coordinator |
| 12:10 | 548.6 | 8.7 | coordinator |
| 12:24 | 525.3 | 1.7 | coordinator |
| 12:37 | 486 | 3.0 | this read |
| 12:43 | 484 | 0.3 | this read |
| 12:50 | 478 | 0.9 | this read |

Of the 176 G that went between 11:57 and 12:37 PST, 160 G is in files of our data folder written in that time.
Between 12:43 and 12:49 PST our open tasks' folders took 1.7 G (t1125/jit 0.9, t1143/jit-tip 0.7, t1162/out 0.1)
of the 6 G that went: the rest was written elsewhere on /home, which other projects share.

Written in the data folder per 10 minutes (files that still exist): 11:50 28.7 G, 12:00 95.0 G, 12:10 24.8 G,
12:20 11.6 G, 12:30 4.7 G.

### What grew

| folder | G now | since 05:43 PST | task | what it holds |
|---|---|---|---|---|
| t1123 | 131.5 | +83.5 | task #1123 (open) | weight copy 61.7: the merged base Sulphur 3 + Mystic 0.25 in H3 layout (`h3-layout/s3m025`, 10:21 PST); device weight cache of it with LightX2V 62.1 (`dit_cache-s3m025`, written 12:08-12:10 PST); JIT kernel cache 7.2 |
| t1140 | 115.6 | +44.4 | task #1140 (open) | two device weight caches: Sulphur 3 in H3 layout + LightX2V 62.1 (written 11:59-12:01 PST by its `s3th` chain), Sulphur 3 file + LightX2V merged 38.6 (11:23 PST); JIT kernel caches 14.0 |
| t1165 | 16.3 | new | task #1165 (open) | JIT kernel cache 15.8, build tree 0.2 |
| t1166 | 11.5 | new | task #1166 (open) | JIT kernel cache 11.0, build tree 0.2 |
| t1160 | 8.1 | new | task #1160 (open) | JIT kernel caches 7.7 (our head and tt-metal main) |
| t1151 | 17.1 | new | task #1151 | raw frames 6.5 (19 yuv) and npy 0.5 in `out`, JIT kernel caches 8.4; 2.0 written after 11:40 PST |
| t1150 | 4.4 | new | task #1150 | JIT kernel cache; 1.1 written after 11:40 PST |
| t1143 | 9.6 | +5.4 | task #1143 (open) | JIT kernel caches 8.2, the same one in two of its folders |
| t1125 | 70.0 | +6.1 | task #1125 (open) | ComfyUI weight files 53.4 (single copies), JIT kernel cache 10.4 |
| t1124 | 15.1 | +0.9 | task #1124 | JIT kernel caches 10.8, tensor dumps 1.9 |
| t1161, t1162, t1157 | 0.0 | new | task #1161, task #1162, task #1157 | nothing yet (no CPU dumps there) |
| t1135 | 0.0 | -39.1 | task #1135 | its weight cache is gone |
| t1136 | 6.8 | -6.6 | task #1136 | raw frames 4.2 (12 yuv), npy 1.6 |

Outside the data folder: `tt-project/worktrees` holds 91.1 G; only t1165's tree (0.5 G) was written after
11:40 PST. `fasth3/private` holds 47.4 G, nothing written after 11:40 PST. The open tasks' folders under
`tt-project/` are under 10 MB each. Not in the data folder but on /home: task #1140's Sulphur 3 source in
`/home/smarton/models/sulphur-3` (the 37.5 G file from 10:14 PST and its H3 layout from 11:32 PST).

### The data folder against the 1300 G line

1152.5 G at 12:43 PST, about 1154 G at 12:50 PST. Two ways gave the same figure: the 05:43 PST whole-folder
count (1002.2 G) plus each folder's change since, and the sum of the 176 per-folder counts (1511.5 G) with files
that several folders hard-link counted once (422.1 G of such files are 63.1 G on disk). No folder's count timed
out. I am sure of it to a few G: the check's own whole-folder `du` was not run (the Update forbids it), and open
tasks wrote during the 3 minutes of the read.

### Will a line refuse within 4 hours?

Not at the rate seen since 12:37 PST. /home loses about 0.7 G a minute, a third of it ours: it would reach
300 G at about 17:15 PST, 4.4 hours on. The data folder gains about 0.3 G a minute: about 1225 G at 16:50 PST.
At the 11:57-12:10 PST rate both lines would go in about 20 minutes, but that was the two weight caches.
What is due after the 14:00 PST restart:
- writes: task #1123's row m025hf writes a second 62 G weight cache on the same base; the JIT kernel caches of
  tasks 1160, 1161, 1162, 1166 and 1143 can grow by about 45 G more (a full one is about 16 G);
- deletes: task #1140's chain deletes both its weight caches (100.7 G) at its last step, after one more
  render job (`s3th.2`, held by the submit hold until 14:00 PST); task #1123 removes a weight cache when its
  clips are exported and the base folder when the base's rows end (123.8 G).
If every write came before any delete, the data folder would reach about 1260 G and /home about 370 G less what
other projects write: both still pass, the data line with 40 G to spare. Task #1123 starts no new base by
itself until /home has 577-653 G free (its own floor of 513 G, set for the old 1150 G line; `chains/seq.log`:
base v1n has waited since 10:22 PST), so it adds no third base in this time.

### What the approved list still allows

Only the JIT row: 7.0 G from 17:16 PST (the t789 group) and 11.9 G from 20:57 PST (t1115/jit), 18.9 G in all,
by the model-free run at 21:00 PST (`jit1147.sh`, unchanged). Everything else on the list was deleted this
morning (85.5 G). The table "What else could go" below needs a word for each item; the quickest with only the
coordinator's word are t1104/jit 6.5 G and t1048/dit_cache 4.4 G (finished tasks).

### What open tasks could keep smaller

- JIT kernel caches: tasks compile the same tree head into folders of their own. Our head's cache is in t1165
  (13.1 G), t1166 (8.3), t1160 (4.9), t1143 (1.2 and 1.1, twice in one task) and t1150 (1.1); tt-metal main's is
  in t1165, t1166, t1160 and t1151 (8.3 G together). One shared folder per head, or a hard-linked start copy as
  the t789 group has, would hold this at about 16 G instead of up to 16 G a task: about 25 G now, up to 60 G
  once all are full.
- task #1123: its script plans a weight cache at 39 G (`LEAF_G=39`); the one from an H3-layout base is 62.1 G.
  Its floor (`FLOOR=513`) was set for the 1150 G line. Its base folder (61.7 G of weight files; the other parts
  already link to the read-only model) stays beside the cache made from it until the base's rows end; once both
  caches of a base are written it is needed only to convert again.
- task #1140: its two weight caches (100.7 G) stay until its last step. Its cache has the same name as
  t1060's 62.1 G one but another base (Sulphur 3, not base H3), so a link to t1060's would be wrong.
- No second copy of a weight file was found where a link would do: task #1125's 48.0 G text encoder file has no
  other copy under `~/models` or the data folder.
- Raw frames kept in `out` folders are small beside this: t1151 6.5 G, t1136 4.2 G, t1124 0.3 G.

Files: `read1147.sh`, `links1147.sh`, `readsum1147.py` and, in `read-1202-1237/`, `du.tsv` (per-folder counts),
`du-d1.raw` (second level), `leaves.tsv` (weight caches), `detail.sh`, `rate.sh`. The file lists `new.raw`
and `links.raw` (100 MB) are not committed.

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
