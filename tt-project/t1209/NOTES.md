# t1209: blx04 data folder, fifth pass

Read this first on a wake. Times are PST, 2026-12-03.

## Where it stands

- Step 1 (share the two Sulphur 3 copies): finished, nothing to share (below). No file was changed.
- Steps 2 and 4 (the wait): `tt-project/t1209/wake1209.sh` is the probe. It passes when
  `/home/smarton/fasth3/private/urgent-2698-answered` exists, when it is 06:00 PST 12-03 or later, or when
  /home has under 372 G free.
- `tt-project/t1209/end1209.sh` is the ending the daemon runs once the probe passes. It ends the task
  (final reads, End section below, commit, one note, the done hand-off) only when the marker exists or 06:00 PST
  has come AND /home has 372 G free or more. In every other case it exits 3 and a model run wakes.
- A wake therefore means one of:
  1. /home is under 372 G free, no marker, before 06:00 PST: do step 3 (below), then hand off waiting again
     with the same probe and ending.
  2. The marker exists or 06:00 PST has come, and /home is under 372 G free: do not delete (the task has
     ended); write the done hand-off by hand, saying the 372 G line is broken, with a follow-up for the next pass.
  3. end1209.sh failed (exit 4, its last line says why): fix it or write the hand-off by hand.
- Step 3 deletes so far: none.

## Step 1: the two Sulphur 3 copies already share their bytes

Read at 00:11-00:12 PST, before anything else:

| leaf | du | btrfs Total | Exclusive | Set shared |
| --- | --- | --- | --- | --- |
| data/t1187/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln | 39543 M | 38.6 G | 0 | 38.6 G |
| data/t1188/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln | 39543 M | 38.6 G | 0 | 38.6 G |

The spec: "if one is near 0 they already share their bytes; then skip". Exclusive 0 alone does not say with
whom they share, so `extents1209.sh` (read only) compared the two folders' extent lists (`filefrag -v`):
530 of 530 files with extents (38.6 G, 580 extents) sit on the same physical extents in both, and the one file
kept inline (cache_dict.json, 17 bytes) is byte-equal. Record: `s1/extents-t1187-t1188.tsv`.
Only these two Sulphur 3 leaves exist under the data folder. Nothing was copied, re-linked or removed;
Exclusive after = before = 0 on both; /home 393.9 G free (403335 M) at 00:11:22 PST, unchanged by this step.

What it means for later passes: deleting one copy frees 0 G; both together hold at most 38.6 G.

Who could run on them at 00:11 PST: broker running job 368 (another project), queued 369 (sulphur's server) and
370 (task #1205's `tt-project/t1205/runm1205.sh`); no job of task #1187, #1188 or #1197 running or queued (their
last ones: 359 completed 23:02 PST, 364 killed 23:08 PST, 363 killed, 357 failed). Task #1187 is queued, held on
the urgent-order marker; task #1188 is queued on its own probe. `ttp detach --list` lists only the calling
task's jobs (none for this task), so it cannot show theirs.

## Before readings

- /home: 393.9 G free at 00:11:22 PST (403335 M), 391.7 G at 00:18 PST, 391.3 G at 00:20 PST. It fell about
  2.6 G in 9 minutes with no delete of ours: tonight's jobs are writing.
- Data folder: 1173.6 G, 194 entries, no timeout, read 00:13:41 to 00:14:33 PST (`s1/du.tsv`). Line: 1300 G.
- Largest (G): t1123 193.8, t1060 118.0, shared 77.2, t772 70.0, ltx25 66.2, t1125 59.6, t940 45.2,
  t1187 44.5, t1188 43.9, t807 39.6, t875 29.0, t1189 24.9, te0817 24.5, t498 24.5, t1196 23.2,
  gemma-3-12b-it 22.7, t1029 16.3, t1124 15.1, t1205 13.9, t1081 12.1, t925 11.9, t1104 10.6.

## Step 3 list (a), read at about 00:15 PST (`s1/jit-four.tsv`)

| path | du | btrfs Total / Exclusive / shared (G) |
| --- | --- | --- |
| /home/smarton/fasth3/data/t1196/jit | 5970 M | 5.8 / 5.8 / 0.0 |
| /home/smarton/fasth3/data/t1122/jit-main | 2612 M | 2.5 / 2.5 / 0.0 |
| /home/smarton/fasth3/data/t1104/jit | 6556 M | 6.3 / 1.2 / 5.2 |
| /home/smarton/fasth3/data/t1168/jit | 4259 M | 4.1 / 0.0 / 4.1 |

Together about 9.5 G of real room (18.9 G by du): list (a) alone does not take /home from under 372 G to
400 G. Tasks #1196, #1122, #1104, #1168 are done. No file of tasks #1203, #1204, #1205, #1197, #1200, #1194,
#1187, #1188 names these four folders (grep of their t<id> folders at 00:15 PST).
Never: t1189/jit, t1189/jit-tip, t1029/jit, t1101/jit, t1094/jit, t940/jit, t1140/jit-tip.

List (b) at 00:15 PST: not free. Tasks #1187 and #1188 are queued (Sulphur 3 copies stay); task #1203 is
running and tasks #925 and #926 are queued and link t807 through t828 (t807's v1t cache stays).

## Step 3 procedure for a wake under 372 G (one item at a time, until 400 G free)

1. Out dir: `O=tt-project/t1209/p<n>` (new each wake). Open tasks into `$O/open-ids.txt` ("<id> <state>" a
   line): `ttp task FastH3 list --all`, every task that is queued, running, changes_needed, waiting, blocked or
   needs_review (#1206 counted 73 at 23:19 PST).
2. `tt-project/t1206/names1206.sh $O t1196 t1122 t1104 t1168` (adds the tokens of list (b) or (c) only when they
   are candidates). It writes links-all.tsv, names-*.txt and names.done.
3. For each path, in the order of list (a): `tt-project/t1206/check1206.sh $O <path> > $O/check-<name>.txt`;
   it must end `CHECK ok: <path>` (it treats task 1206 as its own task: read the printed lines of open tasks
   by eye). Read `df --output=avail -BM /home/smarton/fasth3/data` and the time, `rm -rf` the literal absolute
   path (typed out, no variable), read df and the time again, then
   `tt-project/t1206/log1206.sh $O/check-<name>.txt <path> "<date time PST>" <free M before> <time before>
   <free M after> <time after> "task #1209 step 3a: <why>"` and
   `tt-project/harness/bin/tp-commit "tt-project: t1209 delete log, <name>" tt-project/t1147/deleted.log`.
   The why field must hold the words `task #1209`: end1209.sh finds this task's deletes by them.
4. (b) only for caches whose tasks ended (`ttp task FastH3 show <id>`): the Sulphur 3 copies once tasks #1187
   and #1188 are both done (both leaves, since one alone frees nothing); t807's v1t cache once task #1203 has
   ended and tasks #925 and #926 no longer link it through t828.
5. (c) emergency, only while one of tasks #1203, #1204, #1205 is open and (a) and (b) left /home under 372 G:
   under /home/smarton/fasth3/data/t1123 the two leaves of dit_cache-v1nm025 (124.2 G together), one leaf at a
   time, then h3-layout (61.7 G); only as much as reaches 372 G. First: no job of task #1197 running or queued
   at the broker (`tt-device-mcp status`), and no detached job of it alive (its run folders from
   `ttp task FastH3 show 1197`: a job log with no `.rc` beside it is alive; `ps -eo pid,args` read for t1123
   and t1197). Then log, and one `ttp notify` (normal): what was removed and what task #1197 must rebuild.
6. Write each cell's row to `tt-project/t1209/cells/<cell>.txt` (jit-list, ended-caches, emergency): end1209.sh
   uses these rows in the final hand-off. Add the deletes to this file under "Step 3 deletes". One `ttp note`.
7. Hand off waiting again (same `retry_when` and `on_pass_cmd`). If nothing more can be freed and /home is
   still under 372 G, the same probe would pass at once: then wait on the marker and 06:00 PST only
   (`wake1209.sh` without its last test) and say so in the hand-off.

Keep, whatever the room: data/t772, data/t1060 (the two LightX2V copies: not touched, shared or re-timed),
t1186, t1125, t940, shared, ltx25, gemma-3-12b-it, t1094, t1037/dl-weights, t1066/frames, t707/vbench_env, t1101,
t1104/port, t1022, t1105, t1108, t1109, t1110, t1117, t1029, t1039/comfy-src, t1124/venv-ref, t1161, t875/jit,
t1202, open tasks' data folders, all that tasks #1203, #1204, #1205 wrote, and everything outside the data folder.

## Step 3 deletes

None so far.
