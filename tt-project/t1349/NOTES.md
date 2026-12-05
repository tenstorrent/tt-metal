# Task 1349: room in /home/smarton/fasth3/data on blx04 (12-05, times PST)

Check tool: `tt-project/harness/bin/fasth3-blx04-disk` (limit 1300 G on `du -sxBG` of the data folder;
not edited, not bypassed). Method and kept list reused from task 1326 (`tt-project/t1326/NOTES.md`).

## Readings

| PST | reading | check | note |
|---|---|---|---|
| 07:25 | 1304 G | refuses | as task 1324 read it |
| 07:41 | 1337 G | refuses | as task 1324 read it |
| 08:02 | 1275 G | passes (exit 0) | before any removal of mine; `FREED` note sent 08:03 |
| 08:11 | 1276 G | passes | still nothing removed by this task |

Later readings: see "After the removal" at the end.

## What was read (no deletion)

- `sizes-0803.raw`: first-level sizes at 08:03 (M). `growth-0538-0803.txt`: growth against task 1326's
  05:38 list. `table-0803.tsv`: size, folder, owner status, keep reason or CANDIDATE.
- `tasks-all.txt`, `open-ids.txt` (90 tasks not done or cancelled), `changes-blx04.txt` (ledger, 168
  lines name the data folder).
- Keep set (ii): `named.json` (absolute paths named in the task folders of open tasks and harness/bin,
  42 folders), plus a loose token search (`$D/tN`, `for t in tN`) that added t1318 (prep1327.sh seeds
  its kernel cache from it) and showed how t1302, t1253, t1280, t1267, t1200 are used.
- `links.tsv` (12,561 symlinks in the data folder), `links-private.tsv` (247 links from
  fasth3/private), `links-into.json`.
- `proc-paths.json`, `named-running.json`: data paths in our own running processes (cmdline, environ,
  cwd, open files) and in the scripts they run: only t1327, t1342, t1124, t1125, t1037, t707, t1205,
  t1254, t1299, t1320, t1340.
- `cands-d2.raw`: second-level sizes of the 50 candidates over 1 G. `kept-d1.txt`: second level of the
  kept done-task folders. `verify-0815.tsv`: per target type, file count, hard links, newest file, size.

## Removal list (written before any deletion)

Only kernel caches (`jit*` folders: compiled kernels a rerun rebuilds in minutes). No render, lossless
frame, latent or weights file is on the list. Each target: a real directory, 0 files with link count
over 1, 0 symlinks inside, no symlink from the data folder or fasth3/private points into it, no process
of ours has it open or names it, newest file older than 17 h, not named by any file of an open task or
harness/bin. Sizes from `verify-0815.tsv`.

Correction (found 08:22, after the removal): that name search read only open tasks' folders and harness/bin.
Target 5, t1275/jit, was used in place by run scripts of done tasks; see "The miss on t1275/jit" below.

Class (a) part: folder of a done task that is not in the keep set (the rest of each folder, its clips
and frames, stays, so its ledger entry stays open).

| # | path | G | owner task, status | ledger | why safe |
|---|---|---|---|---|---|
| 1 | /home/smarton/fasth3/data/t1029/jit | 12.2 | 1029 done | (none found) | kernel cache; named only by scripts of done tasks 1110, 1113 |
| 2 | /home/smarton/fasth3/data/t1297/jit | 10.2 | 1297 done | 7258 | kernel cache |
| 3 | /home/smarton/fasth3/data/t1275/jit-main | 8.1 | 1275 done | 7235 | kernel cache of the main-tree leg |
| 4 | /home/smarton/fasth3/data/t1257/jit-main | 7.9 | 1257 done | 7217 | "7 G kernel cache copy" |
| 5 | /home/smarton/fasth3/data/t1275/jit | 7.9 | 1275 done | 7235 | kernel cache |
| 6 | /home/smarton/fasth3/data/t1227/jit | 7.6 | 1227 done | 7171 | reflinked cache |
| 7 | /home/smarton/fasth3/data/t1230/jit | 7.2 | 1230 done | 7176 | kernel-cache copy |
| 8 | /home/smarton/fasth3/data/t1101/jit | 6.2 | 1101 done | 6836 | reflink copy of task 1094's kernel cache |
| 9 | /home/smarton/fasth3/data/t1094/jit | 6.0 | 1094 done | 6822 | kernel cache; named only by scripts of done tasks 1100-1106 |
| 10 | /home/smarton/fasth3/data/t1194/jit-tip | 4.8 | 1194 done | 7110 | "4.7 G kernel-cache copy" |
| 11 | /home/smarton/fasth3/data/t1187/jit-tip | 4.7 | 1187 done | 7072 | kernel-cache copy |
| 12 | /home/smarton/fasth3/data/t1277/jit-tip | 4.3 | 1277 done | 7237 | reflink copy of data/t1140/jit-tip |
| 13 | /home/smarton/fasth3/data/t1140/jit-tip | 4.3 | 1140 done | 6973 | kernel cache; open tasks use the build worktree t1140-land, not this folder |
| 14 | /home/smarton/fasth3/data/t1177/jit-main | 3.3 | 1177 done | 7043 | main's kernel cache |
| 15 | /home/smarton/fasth3/data/t1060/jit | 2.3 | 1060 done | 6767 | main's kernel cache (t1060/dit_cache is NOT touched) |

Class (b): inside a kept folder of a done task (kept because open tasks read its frames, tree or
dit_cache); the kernel cache itself is named by no open task.

| # | path | G | owner task, status | ledger | why safe |
|---|---|---|---|---|---|
| 16 | /home/smarton/fasth3/data/t1280/jit | 7.5 | 1280 done | 7241 | reflink copy of task 1230's cache; prep1321.sh and prep1324.sh read only t1280/frames/ex4-first.png |
| 17 | /home/smarton/fasth3/data/t1267/jit | 7.3 | 1267 done | 7218 | prep1321.sh reads only t1267/dit_cache |

Sum 111.8 G: 1276 G - 112 = about 1164 G, under 1190 with 20 G to spare. Stopped adding there.

## Not removed

Fixed list and open tasks: as in the spec (t1306 87 G, t807, t1315, t1320, t498, t1307, t1321, t707,
t1236, t1123, t1122, t1022, t1296, t1313, t808, t1106, ltx25 and LTX, t1327, t1342, t1332, t1329,
t1334, t1328, t1324, t1330, t1340, t1345, shared, gemma-3-12b-it).

Kept by the mechanical set or by links:
- t979 (4.7 G): the caches of every current driver link into t979/dit_cache.
- t772 (70 G, failed task): named by t890, t923, t924; about 28 folders link into its dit_cache.
- t1205 (41.5 G, failed task): named by task 1340; 162 links from fasth3/private.
- t875/jit (29 G): named by open task 925.
- t1316/jit, t1317/jit (10.4 and 10.1 G): task 1324's cache holds hard links to their files
  (prep1324.sh `cp -al`), so removal frees nothing, and prep1321/prep1327 seed from t1316.
- t1318 (20.4 G; jit 10.1, out 9.7): prep1327.sh seeds from t1318/jit (running task 1327).
- t1253/jit (10.1 G), t1302/jit (10.1 G): same-build seed caches (prep1327.sh and prep1342.sh merge from them).
- t1200/jit-ours (4.6 G): run1321.sh line 115.
- t1020 (2.5 G): 20 links from t1022 (fixed list). t1108: linked from 7 folders.

Not removed, unsure (the coordinator can decide):
- t1060/dit_cache, 114 G: the weights a tt-metal main build converted (LightX2V v1.3 4-step transformer
  63.6 G, text encoder 48 G, VAE decoder 4.7 G, audio decoder 0.5 G). No file of an open task names it,
  but the `dit_cache-main` folders of t1122 (fixed list), t1124, t1108, t1140, t1177, t1186, t1200,
  t1257, t1275 link into it. Rebuild: one main-tree conversion run (CPU, about an hour for the
  transformer and text encoder, as a guess from task 1060's own records; not measured here).
- t1226 (13.4 G; out 12.8): 66 links from fasth3/private (a page for a person's look).
- t940 (6.6 G; jit 4.4): ledger entry 6613 keeps it for the Mystic Full 10 s text option.
- t764/masks (8.5 G): specs of open tasks 904 and 905 name it (task 1326's note).
- Clips, exports and frames of done tasks (about 110 G in `out`, `exports`, `arms` folders, largest
  t1226/out 12.8, t1318/out 9.7, t1081/exports 9.4, t1136/out 5.8, t1161/out 5.3, t1190/keep 4.1):
  may be the only copy of a render, so left.

Next-cheapest if more room is needed: t1200/jit-main 7.0 G (kernel cache of a done task, named by
nobody; verified like the others), the `tree-*` copies of done tasks (0.25 G each, about 8 G; rebuilt
from git by commit), then t1060/dit_cache.

## After the removal

All 17 targets removed between 08:14 and 08:18, one `rm -rf -- <literal path>` each after an `ls -ld`,
every one rc 0. Nothing else was removed, no whole task folder went.

| PST | reading | note |
|---|---|---|
| 08:16 | 1202 G, then 1179 G | part-way |
| 08:18 | 1164 G | all 17 gone; check exit 0 (1300 G limit still in it) |
| 08:19 | 1163.5 G | sum of the first level (`sizes-0819.raw`) |
| 08:28 | 1185 G | +10.4 G my reflink re-seed of t1275/jit, +10.9 G task 1342's new kernel cache (prep1342.sh) |
| 08:32 | 1175 G | re-seed swapped for hard links (counted once by du); /home 1750 G free |

The check changed under me at 08:21: a separate harness task took the folder-size line out;
`fasth3-blx04-disk` now refuses only when /home has under 300 G free. It prints nothing and exits 0
(1750 G free). I did not edit it or any submit script.

Ledger: #7405 records the removals and the re-seed (undo none, self-closing). No entry of a removed
folder was closed, because no whole folder went: 7258, 7235, 7217, 7171, 7176, 6836, 6822, 7110, 7072,
7237, 6973, 7043, 6767, 7241, 7218 stay open, each folder still holds its clips and frames.

## Coordinator update of 08:17 and how it was met

- Goal 1 was met at 07:51 without me (task 1324's job 795 went in); no second FREED note.
- "Keep the data folder of every task that ended in the last 24 hours": t1328, t1334, t1321, t1339,
  t1341, t1336, t1343 were not touched. Owners of the 17 targets by the last commit of their task folder
  (PST): 1297 01:32 12-04; 1267 21:05, 1280 20:32, 1275 19:25, 1277 17:36, 1257 14:07, 1194 12:21,
  1227 11:26, 1230 07:21, 1187 06:19 12-03; 1177 18:15, 1140 15:20 12-02; 1101 10:33, 1094 07:13 12-01;
  1060 15:20, 1029 13:42 11-30. All ended more than 24 h before 08:14 12-05 (task 1297 by 31 h).
- Order o497 (user msg #3236, "fix everything ... pass everything without my word"): changes nothing
  in this clean-up beyond finishing it.

## The miss on t1275/jit

`run1288.sh`, `run1292.sh`, `run1305.sh` and `run1306.sh` (all done tasks) set
`R=/home/smarton/fasth3/data/t1275; JIT=$R/jit; TT_METAL_CACHE=$JIT` and stop at their input check
when that folder is missing ("T1306_INPUT missing ...", exit 3). Tasks 1305 and 1306 ended in the last
24 hours and task 1306 is on the fixed keep list (its own folder t1306 was not touched). My search for
names missed it: it read only open tasks' folders, and these scripts build the path from a variable.
The folder was gone from 08:16 to 08:25. No job ran these scripts then (ps at 08:30: none), and no clip,
frame, latent, block output or weights file went, only compiled kernels.

Repair: 08:25 `reseed.sh` put a reflink copy of task 1316's cache there (same build, t1140-land,
sub-folder tt-metal-cache13535927564808533182); 08:31 `reseed-hl.sh` swapped it for a hard-link copy
(`cp -al`, as prep1324.sh does) so du does not count 10.4 G twice, and the reflink copy was removed.
A rerun of those scripts finds a warm cache; kernels only the old folder had are compiled again on
first use. `runm1288.sh` used t1275/jit-main (target 3, main-build kernels, no same-build seed left):
its rerun compiles that cache cold (tt-metal makes the folder); task 1288's last commit is 19:25 12-03,
more than 24 h before, and nothing queued names it. Not re-created.

Lesson for the next clean-up: search every task folder's scripts (done tasks too) for `data/tN` with
the path split over variables (`R=.../tN` then `$R/jit`), not only the open tasks'.

## What grew (goal 3)

From `window.raw` (files newer than 05:38 in the open tasks' folders, by modification time) and the
first-level sizes.

- 07:25 to 07:41 (1304 G to 1337 G, +33 G): task 1342's download of ComfyUI's text encoder,
  `t1342/comfy-models/qwen3vl_32b_minimax_h3_bf16.safetensors`, 48.0 G, written by `fetch1342.sh`
  (curl), finished 07:31:31 (part of it was on disk before 07:25); its VAE (4.9 G) and audio VAE (0.6 G)
  finished 07:20 and 07:19. Beside it about 11 G of renders and kernels of the device jobs then running:
  t1328/out/srv 3.2 G, t1332/out/q7a 3.2 G and q7ah 1.1 G, t1321/out/lxh12 1.2 G, kernel caches of
  t1332 and t1321 1.1 G each, t1340 yuv 0.8 G.
- Before that, 05:38 to 07:25 (82.8 G still present): t1327/dit_cache/minimax-h3 38.6 G (the old-Eros
  weights leaf task 1327 built), t1320/out/v1t 16.4 G, t1342/comfy-models 5.4 G, t1334/out/v1tm025
  5.1 G, t1306/cpu/blocks 3.1 G, t1327 outs about 6.5 G, t1324/out/v1t 1.7 G.
- The fall after 07:41 (1337 G to 1275 G) was not mine: task 1321 removed its own
  `t1321/merged-v12` (62 G of merged weights, ledger 7382 closed) at about 07:51, and task 1334 its
  hard-linked kernel cache at 07:50 (ledger 7403). That is why the check passed at 07:51.
- Does it keep growing: not by tens of G. The download is complete (all three files there, the script
  fetches nothing more) and the weights leaf is built. 07:41 to 08:03: 3.6 G written. 08:03 to 08:19:
  1.0 G (t1327 only). 08:19 to 08:31: 0.8 G of new files (t1327's kernel cache and a new tree copy,
  `recent-0819-0830.txt`) plus task 1342's one-time kernel-cache copy, 10.9 G on du's count (reflink,
  shares blocks with its sources). Writers now (ps, our own): `chain1327.sh` (task 1327) and
  `refchain1342.sh` / `ref1342.py` (task 1342's CPU reference run, small files). Expect 3 to 4 G of
  lossless frames per device job, about 10 G an hour while jobs run back to back, and one 10 G
  kernel-cache copy per new task's prep. No `LINE:` note owed.
