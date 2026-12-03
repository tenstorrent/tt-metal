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
- Step 3 deletes so far: run 4432 (01:06-01:12 PST): the four JIT caches of list (a) and, by the emergency rule,
  the HyperFlow leaf of task #1197 under data/t1123; /home 337.6 G -> 408.4 G free. Run 4454 (03:00-03:07 PST):
  by the emergency rule again, the LightX2V leaf of task #1197; /home 364.8 G -> 426.9 G free. Details under
  "Step 3 deletes" and "Step 3 deletes, run 4454". List (a) is used up; list (b) is not free yet.
- A next wake under 372 G before 06:00 PST (likely about 05:25 PST: /home loses about 23 G an hour): out dir `p3`.
  First list (b): the Sulphur 3 leaf under data/t1187 (38.6 G, all Exclusive now) once task #1187 is done (task
  #1188 is done and removed its own copy); t807 (39.6 G) once tasks #925 and #926 no longer link it through t828.
  Else the emergency rule has one item left, `/home/smarton/fasth3/data/t1123/h3-layout` (61.7 G), only while
  task #1205 (or #1203, #1204) is open and no job of task #1197 is alive; one more `ttp notify` (normal), and tell
  `tt-project/t1197/NOTES.md` (its 12-03 block). If neither is allowed, nothing more can be freed: step 7's
  last sentence applies.
- Coordinator's update (01:41 PST digest): keep data/t1188/ref, data/t1188/out and data/t1125, whatever the room.
- `check1209.sh` ends `CHECK STOP` on a t1123 item because `tt-project/t1197/NOTES.md` names it. That one finding
  is allowed for the emergency rule (procedure step 3): say so in a REVIEW line appended to the check file, and
  write the deleted.log line by hand in log1206.sh's format (log1206.sh refuses without `CHECK ok`).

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
3. For each path, in the order of list (a): `tt-project/t1209/check1209.sh $O <path> > $O/check-<name>.txt`
   (a copy of check1206.sh that leaves out task 1209's own files instead of task 1206's; check1206.sh itself
   ends `CHECK STOP` here because this task's notes name the paths); it must end `CHECK ok: <path>`. Read the
   printed lines of open tasks by eye: for a t1123 item only files of task #1197 may name t1123. Read `df --output=avail -BM /home/smarton/fasth3/data` and the time, `rm -rf` the literal absolute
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

Run 4432 woke at 01:04 PST with /home at 339 G free. Why the room fell with no delete of ours: data/t1203 grew
from 0.5 G (00:14 PST) to 45.7 G (01:06 PST) and data/t1205 from 13.9 G to 18.6 G. Tasks #1203, #1204 and
#1205 were open the whole time; no marker file. Records: `p1/` (open-ids.txt with 92 open tasks, names-*.txt,
links-*.txt with 0 symlinks, one check-*.txt a delete, each ending `CHECK ok`), `tt-project/t1147/deleted.log`.

| time PST | path | G by du | btrfs Exclusive G | /home free G before | after | commit |
|---|---|---|---|---|---|---|
| 01:07:06 | /home/smarton/fasth3/data/t1196/jit | 5.8 | 5.8 | 337.6 | 343.3 | f9b9be7a158d |
| 01:07:30 | /home/smarton/fasth3/data/t1122/jit-main | 2.6 | 2.5 | 343.2 | 345.4 | 93013117e348 |
| 01:07:54 | /home/smarton/fasth3/data/t1104/jit (t1104/port kept) | 6.4 | 1.2 | 345.4 | 346.5 | d22fd19fb323 |
| 01:08:12 | /home/smarton/fasth3/data/t1168/jit | 4.2 | 0.3 | 346.5 | 346.8 | 234ac1bb3c04 |
| 01:11:52 | /home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 | 62.1 | 62.1 | 346.2 | 408.4 | e54585fe78cb, bf14acbf7c8b |

- List (a): 19.0 G by du, 9.8 G btrfs Exclusive, 9.2 G by df. It is used up.
- List (b), read at 01:05 and 01:12 PST: nothing free. Task #1187 is queued and task #1188 running (the Sulphur 3
  copies stay; both together hold at most 38.6 G). Task #1203 is open and tasks #925, #926 are queued (t807 stays).
- Emergency (c), one item: /home was at 346.2 G after (a) and (b), under 372 G, with tasks #1203 (queued),
  #1204 and #1205 (running) open. Before the delete: `ttp detach --list` and the run folders of task #1197
  (4380, 4389, 4411, 4415) show no live detached job (seq1197, look1197, chain1197lx, look1197lx ended 137,
  wait1197lx 0), `ps` shows no process naming t1123 or t1197, the broker had job 375 (another project) running
  and jobs 377 (task #1203) and 378 (task #1205) queued, none of task #1197, and neither job names t1123. The 22
  lines of open tasks' files that name t1123 are all in task #1197's own files (wait1197.sh, NOTES.md).
  One leaf reaches 372 G, so only one was removed. The two leaves cost task #1197 the same; the HyperFlow one
  went because tonight's urgent orders are LightX2V.
- What task #1197 must rebuild: the HyperFlow (8 forwards) leaf of row v1nm025hf. Its notes plan for it (R2: "A
  leaf gone: that row needs 2 jobs again (the first writes the leaf and ends exit 7)"), so the row takes 2 blx04
  jobs instead of 1. Kept: the LightX2V leaf (62.1 G), the base h3-layout/v1nm025 (61.7 G), the small folders in
  dit_cache-v1nm025/minimax-h3 (audio decoder, text encoder, VAE, vision tower), clips, results.
- One `ttp notify` (normal) sent for the emergency delete (queued at 01:12 PST, goes out when run 4432 ends).
- No entry in blx04's change ledger: like the earlier passes, deletes in the project's data folder are recorded
  in deleted.log (the t1123 data is covered by ledger entries #6925 and #6951; no undo was run).
- After: /home 408.4 G free at 01:12:46 PST (floor 300 G, new-leaf line 372 G, step 3 target 400 G reached).


## Step 3 deletes, run 4454 (03:00-03:07 PST)

The probe passed at 03:00 PST with /home at 370 G free (368.4 G by `df -BM` at 03:01:36 PST, 364.8 G at 03:05:01
PST). No marker file. Why the room fell: from 408.4 G (01:12 PST) to 364.8 G (03:05 PST) is 43.6 G in 113
minutes, about 23 G an hour. In the data folder: data/t1205 18.6 G -> 32.9 G (clips 13.8 G, three JIT caches
17.2 G, 13 raw frame files in tmp), data/t1216 new 5.5 G, data/t1203 45.7 G -> 47.3 G. The rest is outside the
data folder: the worktrees t1203-main 5.8 G and t1205-main 7.0 G, and other projects' files on /home (not read).
Records: `p2/` (open-ids.txt with 73 open tasks, du.tsv: the data folder at 03:02 PST, names-*.txt, links-*.txt,
check-t1123-leaf-lightx2v.txt, broker-before-lightx2v.txt, show1197.txt), `tt-project/t1147/deleted.log`.

| time PST | path | G by du | btrfs Exclusive G | /home free G before | after | commit |
|---|---|---|---|---|---|---|
| 03:05:04 | /home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 | 62.1 | 62.1 | 364.8 | 426.9 | 0365f9c0ed24 |

- Coordinator's update: task #1188 has ended. No weight leaf was left under data/t1188 at 03:01 PST: its
  `dit_cache/minimax-h3` holds only the small folders, changed at 01:19 PST (task #1188 removed its own leaf at
  its hand-off, as its spec says; no line of deleted.log names t1188). data/t1188/ref, data/t1188/out and
  data/t1125 were not touched. The copy under data/t1187 now holds its bytes alone: btrfs Total 38.6 G,
  Exclusive 38.6 G, shared 0.0 G.
- List (a): used up. List (b), read at 03:02 PST: nothing free. Task #1187 is queued (its Sulphur 3 leaf stays).
  Task #1203 has ended, but tasks #925 and #926 are queued and data/t925 links through t828, which links into
  t807 (links-t807.txt), so t807's v1t cache (39.6 G) stays.
- Emergency (c), second use: /home 364.8 G free, under 372 G, with task #1205 running (tasks #1203 and #1204
  have ended). Task #1197 is queued, asleep on the marker. No detached job of it is alive (run folders 4380 and
  4389: seq1197, look1197, chain1197lx, look1197lx ended 137, wait1197lx 0; run 4368 has only harness logs), `ps`
  shows no process naming t1123 or t1197, and the broker had job 401 (another project) running and job 403 (task
  #1216) queued, none of task #1197. check1209.sh ended `CHECK STOP` for one finding only,
  `tt-project/t1197/NOTES.md:47` (task #1197's own note that the leaf is on disk); all 22 lines of open tasks
  that name t1123 are in task #1197's own files, with 0 symlinks, no open file and no job naming the leaf. The
  spec's emergency rule names this leaf, so it was removed; the REVIEW line at the end of the check file says so,
  and the deleted.log line was written by hand in log1206.sh's format. One leaf reached 372 G and the 400 G
  target, so h3-layout (61.7 G) was kept.
- What task #1197 must rebuild: both leaves now (HyperFlow, removed 01:11 PST, and LightX2V, removed 03:05
  PST). Each of its two rows takes 2 blx04 jobs instead of 1 (the first writes the leaf and ends exit 7), and
  each leaf needs 62 G. `tt-project/t1197/NOTES.md` has a 12-03 block saying so (commit e557f27bb90b).
- One `ttp notify` (normal) sent for this delete (queued at 03:06 PST, goes out when run 4454 ends).
- Data folder: 1173.6 G at 00:14 PST, 1120.0 G at 03:02 PST (196 entries, none timed out), about 1057.9 G after
  the 03:05 PST delete (line 1300 G). Largest at 03:02 PST (G): t1123 131.7 (69.6 after the delete), t1060
  118.0, shared 77.2, t772 70.0, ltx25 66.2, t1125 59.6, t1203 47.3, t940 45.2, t1187 44.5, t807 39.6, t1205
  32.1, t875 29.0.
- After: /home 426.9 G free at 03:07 PST (floor 300 G, new-leaf line 372 G, step 3 target 400 G reached). At
  23 G an hour the 372 G line could be reached again about 05:25 PST; the 300 G floor not before 08:30 PST.

## End (written by end1209.sh)

Task #1209 ended: the urgent order is answered (marker file exists). /home had 393.9 G free at 00:11 PST 12-03 and 388.6 G at 04:38:06 PST; the data folder held 1173.6 G at 00:14 PST and 1081.1 G at the end (sum of its entries). Sharing: nothing to do. The two Sulphur 3 cache copies (data/t1187 and data/t1188, 38.6 G each) already shared every byte with each other at 00:11 PST: btrfs Exclusive 0 G on both before, and 530 of 530 files sit on the same disk extents (the one 17-byte file is equal), so no file was changed; at the end: t1187 Exclusive 38.6 G of 38.6 G; t1188 gone. Deletes: 6 deletes, 143.2 G by du, 134.0 G btrfs Exclusive: /home/smarton/fasth3/data/t1196/jit (5.8 G by du, Exclusive 5.8 G, 2026-12-03 01:07:06 PST); /home/smarton/fasth3/data/t1122/jit-main (2.6 G by du, Exclusive 2.5 G, 2026-12-03 01:07:30 PST); /home/smarton/fasth3/data/t1104/jit (6.4 G by du, Exclusive 1.2 G, 2026-12-03 01:07:54 PST); /home/smarton/fasth3/data/t1168/jit (4.2 G by du, Exclusive 0.3 G, 2026-12-03 01:08:12 PST); /home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 (62.1 G by du, Exclusive 62.1 G, 2026-12-03 01:11:52 PST); /home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 (62.1 G by du, Exclusive 62.1 G, 2026-12-03 03:05:04 PST). Largest holders now (G): t1060 118.0, shared 77.2, t772 70.0, t1123 69.6, ltx25 66.2, t1125 59.6, t1205 51.8, t1203 47.3, t940 45.2, t1187 44.5, t807 39.6, t875 29.0. Neither line is at risk now: /home has 388.6 G free against the 372 G a new leaf needs and the 300 G floor, and the data folder holds 1081.1 G against its 1300 G line. One Sulphur 3 copy is gone (task #1188 removed its own at about 01:19 PST 12-03, at its hand-off; not this task), so the other holds its 38.6 G alone and can go once task #1187 is done.
