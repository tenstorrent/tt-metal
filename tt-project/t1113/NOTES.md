# t1113: free space in the FastH3 data folder on blx04

All times PST, 2026-12-01. Data folder: `/home/smarton/fasth3/data` (what
`tt-project/harness/bin/fasth3-blx04-disk` measures with `du -sxBG`).

## Result

| when | data folder | /home free |
| --- | --- | --- |
| 16:51 (the spec's reading) | 1091 G | |
| 17:07, before the first delete | 1101 G | 822 G |
| 17:17, after deletes 1-3 | 1039 G | |
| 17:29, after delete 9 | **939 G** | 909 G |

939 G is under the 950 G goal and 211 G under the 1150 G submit line.
`fasth3-blx04-disk` exits 0 (17:30).

## Deletes (in order)

Each one: both checks (`precheck.sh`, output in `checks.log`), then `ls`, `du -sh`
and `rm -rf` of the same literal path, rm rc 0. All nine: check (a) `required=0 extra=0`
(no hit for the folder's name in the records and tN folders of #1108, #1109, #1110, #1112,
nor in `harness/bin`); check (b) 0 symlinks from outside resolve into the path
(8039 links at `-maxdepth 6`, 10621 at all depths, under `data` and `private`, find rc 0);
no process had its working directory or an open file there. The owning tasks are all done.

| # | time | path under `/home/smarton/fasth3/data/` | du -sh | lowered the total by | why it is re-creatable |
| --- | --- | --- | --- | --- | --- |
| 1 | 17:14 | `t990/dit_cache/minimax-h3/transformer_ref_resident_adaln` | 63 G | 62 G | device-weights cache of the base ref2va transformer, a one-time cache write (t990 notes); sulphur's served cache holds the same leaf |
| 2 | 17:15 | `t932/dit_cache/minimax-h3/comfy_pruned_v1n_40222982192_resident_adaln` | 39 G | 0 G (see below) | converted Non-Turbo weights, rebuilt from `/home/sulphur/models/v1/v1n.safetensors`; in sulphur's served cache too |
| 3 | 17:16 | `t773/jit` | 28 G | 0 G (see below) | kernel compile caches (build scratch) |
| 4 | 17:22 | `t1013/dit_cache/minimax-h3/comfy_pruned_v1n_40222982192_resident_adaln` | 39 G | 39 G | the last hard link of the files of delete 2; same source |
| 5 | 17:23 | `t1030/jit` | 13 G | 13 G | kernel compile cache (reflink copy, ledger #6715) |
| 6 | 17:24 | `t1059/jit` | 13 G | 13 G | kernel compile cache (reflink copy of t1030's, ledger #6765) |
| 7 | 17:26 | `t1022/jit` | 13 G | 12 G | kernel compile cache (copy of t1020's, ledger #6695) |
| 8 | 17:27 | `t1018/jit` | 13 G | 12 G | kernel compile cache (reflink copy of t1006's, ledger #6657) |
| 9 | 17:28 | `t1020/jit` | 13 G | 12 G | kernel compile cache (reflink copy of t1006's, ledger #6661); the 20 outside links into t1020 all point at `t1020/out/1bdbeebd963c-cause/*.mp4`, none at `jit` |

Total: 1101 G to 939 G, 162 G lower.

### Hard links: why deletes 2 and 3 did not lower the total

`du` counts a file with several hard links once, in the first folder it walks.
- Delete 2: t1013 held hard links to the same files (ledger #6637: "hard links to task 932's
  kernel cache and converted Non-Turbo weights"). After delete 2 the 39 G showed up under
  t1013; delete 4 removed the last link.
- Delete 3: t773's kernel cache files have 12 to 14 hard links each, in the `jit` folders of
  t789, t811, t856, t864, t865, t875, t884, t893, t897, t903, t906, t913, t925 and t955.
  The 28 G now shows under t789. Nothing was lost and nothing was gained.

From delete 4 on, every candidate was first checked for hard links (0 files with a link
count over 1), so each delete lowered the total by its own size.

Map of the hard-linked files left (99.7 G counted once): 24.5 G `t498/text_encoders` with
`te0817/text_encoders` (downloaded weights, not a candidate); about 27 G in the t789 group
above; about 22 G in the `jit` folders of t916, t1003, t974, t977, t960, t962, t985, t990,
t1001, t946, t889, t959; 7.4 G `t1013/jit` with `t932/jit`; 7.2 G `t1007/jit` with
`t979/jit`; 4.5 G `t772/dit_cache` with `t828/dit_cache`. A group only leaves the total when
every holder's copy goes.

## Skipped, and why

- `t1060` (118 G, 116.8 G of it `dit_cache`): open task #1108 links into
  `t1060/dit_cache/minimax-h3` (4 links) and `tt-project/t1108/run1108.sh:11` names it.
- `t772` (70 G): symlinks from the open tasks' folders t1109 (5) and t1112 (2) and from 13
  other folders into `t772/dit_cache/all/minimax-h3`.
- `t940/dit_cache` (39.5 G, `comfy_pruned_v1nm_40222982264_resident_adaln`): check (b) clean,
  check (a) 4 hits in `harness/bin` (comments about the t940 scripts), but ledger #6613 keeps
  the folder "for the Mystic Full 10 s text option put to the user". Unclear, so skipped
  (rule 7). Re-creatable from `v1nm.safetensors` once that option is settled.
- `t807` (40 G): links from t1109 (open), t990 (530) and 6 others into its converted v1t weights.
- `t648` (40 G): links from t772, t774, t863, t880, t890, t901, t959, t962, t828, t875
  (#890 and #901 are not finished).
- `t1029/jit` (12.5 G): check (a) refused: open task #1110 names `data/t1029`
  (`src/diffusers-pr14355`) in `time1110.sh`, `refrun1110.sh`, `post1110.sh`, `devfwd1110.sh`.
- `t1048` (29 G): links from t1079 and t1092 into its `dit_cache`; its `out/*/frames`
  (20 G of frame dumps) were not needed and not checked.
- `t979` (15 G): links from the open tasks t1109 and t1110, 13 other folders and `private`.
- `t789/jit` (28.5 G) and the other hard-linked kernel caches: see above; t925's copy belongs
  to a task that is not finished.
- `t498/text_encoders` (25 G): downloaded weights.
- `t914/out/*/planes` (16.6 G), `t1065/out/.../frames` (5.4 G): frame dumps; the goal was
  reached before them, so their exported clips were not checked.
- `t1006/jit` (12.5 G), `t1065/jit` (8.4 G), `t916/jit`, `t1003/jit`: not needed after 939 G.
- The never-touch list (ltx25, shared, gemma-3-12b-it, t1094, t1101, t1105, t1111,
  t1037/dl-weights, t1066/frames, t707/vbench_env, t1104/port, t1108, t1109, t1110, t1112):
  untouched.

No folder was removed whole, so no ledger entry was closed.

## The watcher's text against the check

- `harness/bin/fasth3-blx04-disk` line 12 enforces **1150 G**:
  `[ "${gb:-0}" -le 1150 ] || { echo "blx04: $D holds $gb G (limit 1150); ..."; exit 75; }`
- Schedule `fasth3-data-warn` in `harness/schedules.json` still says 1000 G twice: its
  description ("1000 G data-folder line, harness commit 2d44ef7c") and its message ("the
  submit check refuses FastH3 jobs over 1000 G", key `fasth3-data-near-1000`). Its own
  warning line is 950 G. The text is stale; the code enforces 1150 G. Neither was edited.

## Files

- `precheck.sh <path> <dir>`: both checks for one path, appended to `checks.log`.
- `namecheck.sh`: check (a). `linkcheck.py`: check (b) over the resolved symlink list.
- `gate.sh <path>`: runs `precheck.sh`, exits 0 only on `required=0 extra=0` and `(b) clean`.
- `checks.log`: the output of every check and one line per delete or skip.
- Raw symlink lists and the hard-link map: run folder `state/runs/4048/lists/` and
  `state/runs/4048/hardlinks.tsv` (not in git).
