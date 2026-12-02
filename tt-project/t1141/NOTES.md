# t1141: room in blx04's data folder (2026-12-02, times PST)

Folder: `/home/smarton/fasth3/data`. The disk check (`tt-project/harness/bin/fasth3-blx04-disk`) refuses
device submits over 1150 G.

## Figures

| when | data folder (`du -sxBG`, the check's measure) | room under 1150 G | /home free |
| --- | --- | --- | --- |
| 02:23, before | 1065 G | 85 G | 708 G |
| 02:31, after batch 1 | 1008 G | 142 G | 717 G |
| 02:38, after batch 2 | 964 G | 186 G | 742 G |

Freed: 101 G by the check's measure (re-read at 02:41: 964 G; the check itself then passed, rc 0). /home's free
space rose by only 34 G: the volume is btrfs, where copies can share data on disk, and other tasks wrote during
the run. The check's second condition (300 G free on /home) has 742 G.

The check's own 120 s scan timed out twice on a cold cache at the start and passed as "unknown" (rc 0):
with a cold cache the check does not see the folder size at all. See the follow-up in the hand-off.

## What was deleted

33 cache folders of finished tasks, all rebuilt by the pipeline at load: `deleted.log` (path, size, time, rm
exit code), with the output of the five checks before each delete in `checks-at-delete.log`.

- JIT kernel caches (`jit`, `jit_*`): t1003, t1006, t1065, t1007, t1013, t927, t900 (jit_base, jit_c1), t857,
  t974, t916, t1001, t985, t977, t962, t960, t990, t932, t979, t946, t959, t889, t791, t871 (jit_c1, jit_c2, jit_rt).
- Converted-weight caches (`dit_cache`, real files only, 2-6 G each): t1059, t1045, t1039, t1037, t1036, t1030, t962.

The sizes in `deleted.log` are each folder measured alone and sum to 248 G. Most `jit` folders were hard-linked
copies of one another (`cp -al`), so a copy frees its data only when the last copy goes: the 101 G is the real gain.

Checks before each delete (`check1141.sh`): (a) ls, size, newest file time; (b) no open task's own folder names
it (`grep-dirs.txt`); (c) no symlink under the data folder resolves into it (`symlinks-all.txt.gz`, 11330 links);
(d) newest write over 24 h old; (e) `timeout 60 lsof +D` shows no open file.
Check (d) reads mtime, and ctime only before 02:30:10 (the start of these deletes): removing one hard-linked
copy bumps the ctime of the shared files in the other copies.

## Left alone on purpose

- Keep list and open tasks' folders: not touched.
- `t503/cache` (2.2 G) and `t900/jit_ltx`: LTX, stopped work, not touched.
- JIT group around `t789/jit` (t789 28 G, t811, t856, t864, t865, t875, t884, t893, t897, t903, t906, t913, t955,
  and open task t925): files changed on 12-01 17:16, inside 24 h.
- `t1115/jit` (12 G): written 12-01 20:57, inside 24 h.
- Stores other tasks link into: `t772/dit_cache` (68 G; 63.6 G of it is the Turbo 4-step 768p transformer linked
  by open tasks 1122, 1123, 1124, 1125, 1131 and keep-list t1109, t1117), `t807/dit_cache` (38.6 G, 542 links),
  `t648/dit_cache` (39.5 G, linked by open tasks 890 and 901), `t828`, `t979`, `t1048/dit_cache` (5.1 G).
  t940, t807 and t648 hold three different models with the same layout (530 files, 38.6 G each), not duplicates.

## Proposal (nothing here was deleted; each needs a yes)

| item | size | reason |
| --- | --- | --- |
| `t789/jit` and its hard-linked copies in t811, t856, t864, t865, t875, t884, t893, t897, t903, t906, t913, t955 | about 28 G | JIT caches of finished tasks, rebuilt at load; wait until 24 h after 12-01 17:16, leave t925's copy (open task) |
| `t1115/jit` | 12 G | same; wait until 24 h after 12-01 20:57 |
| `t1048/out/*.yuv` (76 files) | 19.5 G | lossless frame dumps beside the exported mp4s |
| `t914/out/*.npy` (58 files) | 16.2 G | tensor dumps of a finished task |
| `t1065/out/*.yuv` (27) and `t1065/lossless` | 7.1 G + 1.9 G | lossless frame dumps beside the exported mp4s |
| `t1059/out/*.yuv` (14), `t1062/out/*.yuv` (6) | 4.9 G + 2.1 G | same |
| build trees `t*/tree-<sha>` of finished tasks (116 folders in all, 229 M each) | up to 26 G | checkouts, regenerable from git; the open tasks' ones stay |
| exported clips: t1081 (11.2 G), t1066 mp4s outside `frames` (4.1 G), t1082 (4.0 G), t979 (3.4 G), t1098 (3.3 G), t1072 (3.1 G), t1048 (3.0 G), t1064/arms (2.5 G), t1020/out (2.0 G) | about 37 G | clips of finished tasks already in their reports; a later look may want them, so the user's call |
| `t767/*.csv` | 2.1 G | profiler tables of a failed task |
| `t871/*.pt` | 1.8 G | tensors of a finished task |
| `t498/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | 24.5 G | LTX 2.5 encoder of a finished task; LTX is stopped, so it waits for the LTX decision (the like-named file in `ltx25` differs in size) |
| `t503/cache` | 2.2 G | LTX 2.5 converted weights; waits for the LTX decision |
| move the linked parts of `t772`, `t807`, `t648` under `shared`, then delete the unlinked rest | a few G | tidies three finished tasks' stores; frees little, since most of each is linked |

Sure and quick: the two JIT rows, the yuv and npy dumps and the finished tasks' build trees, about 115 G.

Open tasks' large items, for information only (not candidates): t1125/comfy-models 54.7 G, t1135/ours-hyperflow
38.2 G (326 .pt), t915/sol-h3-vae 6.0 G, t924/ref 4.2 G. `t764/masks` (8.4 G) is named by open task 901.

File types by folder: `types-by-folder.txt`. First-level sizes before: `size-before.log`.
