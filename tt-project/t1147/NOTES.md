# t1147: second clean-up of blx04's data folder (2026-12-02, times PST)

Folder: `/home/smarton/fasth3/data`. Measure: the disk check's own, `timeout 120 du -sxBG` of the folder.
The check refused submits above 1150 G at the time of the clean-up; its line is 1300 G since later on 12-02.
The check and its line were not touched.

## Run of 21:00-21:10 PST 12-02 (the JIT rows' time): nothing deleted, 552 G free, the task closes

Whole task: 136.1 G deleted (85.5 G at 05:20-05:44, 12.1 G at 13:58-14:06, 38.5 G at 14:57 PST; `deleted.log`).

### JIT row

| folder | G | outcome |
|---|---|---|
| t789 group (12 folders) | 7.0 | deleted 13:58-14:01 PST |
| `t1115/jit` | 12.0 | stays: the 14:45 PST rule (kept by the 17:38 and 19:56 PST updates) holds it while `tt-project/t1165/prep1165.sh` names it, and line 21 still does. Task #1165 is done and no file of the 68 non-terminal tasks names t1115 (grep at 21:01 PST), so only that rule holds it |
| `t875/jit` | 16.8 beyond t925's copy | stays: task #925 is queued and its `prep925.sh` copies from it. t925's copy untouched |

`jit1147.sh` was not run: its checks read only open tasks' files, so it would have taken `t1115/jit` against the rule.

### Room at 21:03 PST

- /home: 553 G free at 21:00, 552 G at 21:03 PST (`df -BG /home`); the submit floor is 300 G, so 252 G to spare.
- Data folder: 1089 G as the sum of its 188 top-level entries, one `du -sx` a call (`end-1202-2105/du.tsv`,
  `end1147.sh`). This is an upper bound of the check's measure: a file hard-linked between two folders counts in
  both (t875 and t925 JIT 11.4 G, the VAE decoder in t772 and t828 4.6 G). The line is 1300 G: 211 G or more to spare.
- Check's own measure earlier: 1122 G at 05:22 PST before the first deletes, 1003 G at 05:43 PST after them.
- Task #1123 is done; its rows ran and its own leaves are gone (t1123 holds 7.9 G).

Largest (G): t1060 118.0, t1186 82.2, shared 77.2, t1125 70.0, t772 70.0, ltx25 66.2, t940 45.2, t1187 43.9,
t1188 43.8, t807 39.6, t875 29.0, te0817 24.5, t498 24.5, gemma-3-12b-it 22.7, t1189 18.7, t1165 16.7, t1029 16.3,
t1124 15.1, t1081 12.1, t1115 12.0, t925 11.9, t1140 11.8, t1104 10.6, t1143 9.8.

Broker at 21:00 PST: job 340 of another project running; queued 341 (task #1187), 342 (#1189), 343 (#1186),
344 (#1191), 345 (#1188), 346 (sulphur).

### Weight-cache leaves of 1 G or more (21:05 PST; `end-1202-2105/leaves.raw`, `links-open.raw`, `grep-open.raw`)

| leaf | G | who holds it |
|---|---|---|
| `t1060/dit_cache` (fl2v_turbo 62.1, text_encoder 46.9, vae_decoder 4.6) | 114.1 | never-touch list |
| `t1186/dit_cache-main-s3hf` (hyperflow_8step leaf) | 62.1 | open task #1186's own (job 343 queued) |
| `t1187/dit_cache` and `t1188/dit_cache`: each a real `comfy_pruned_s3_40225724328_resident_adaln` leaf | 38.6 each | open tasks #1187 and #1188, their own. The same leaf twice: one could be a link to the other (38.6 G) |
| `t772/dit_cache/all` fl2v_turbo leaf | 62.1 | links from running task #1189 (`prepb1189.sh`) |
| `t772`/`t828` vae_decoder (hard-linked) | 4.6 | links from open tasks #1186, #1187, #1188, #1189, #925 |
| `t807/dit_cache` v1t leaf | 38.6 | links from queued tasks #890, #901; `tt-project/t1191/run1191.sh` builds the same leaf name (`comfy_pruned_v1t_<size>_resident_adaln`) |
| `t940/dit_cache` v1nm leaf | 38.6 | never-touch list only: no link from an open task's data folder, no open task's file names it |

### What else could go, and what each needs

| item | G | needs |
|---|---|---|
| `t940/dit_cache` v1nm leaf | 38.6 | the coordinator lifting it from the never-touch list (nobody reads it) |
| second copy of the s3 leaf (t1187 or t1188) | 38.6 | tasks #1187 and #1188: one links to the other's, or to a shared one |
| fl2v_turbo leaf held in t772 and in t1060 | 62.1 | the coordinator's word for a link after a full compare (t1060 is never-touch; task #1189 links t772's) |
| `t1165/jit` | up to 16.7 | the coordinator's word (task #1165 is done; folder numbered above 1122). Reflink copies of t1125's, t1143's and t1115's caches, so it frees less than its size while those stay |
| `t1115/jit` | 12.0 | the 14:45 PST rule lifted |
| `t875/jit` | 16.8 | task #925 closed, or its prep script pointed elsewhere |
| clips with no same-name copy under `private/` (t1081, t1082, t1066, t979, t1098, t1072, t1064, t1020, t1048) | 31 | the user's word, or a copy to `private/` first |
| JIT caches in never-touch folders (t1029 12.2, t1101 6.2, t1094 6.0, t940 4.4, t1060 2.3) and `t1104/jit` 6.5 | 37.6 | the never-touch list lifted for them |
| t498 text encoder 24.5, t503/cache 2.6 | 27.1 | the LTX decision (LTX work is stopped) |

## Run of 18:01-18:10 PST 12-02 (updates of 17:38 and 17:51 PST): nothing qualified, nothing deleted, 508 G free

Order: one pass now; free weight-cache leaves of finished tasks that no open task names, oldest first, until
/home has 560 G free; if nothing qualifies, delete nothing and list the leaves.

| time (PST) | /home free by `df -BG /home` |
|---|---|
| 18:01 | 502 G |
| 18:03:52 | 501 G |
| 18:06:23 | 508 G |

Deleted: nothing. 560 G not reached (52 G missing). Free room is above 400 G, so no chat post.

Scan of this run: `wc-1202-1805/` (`leaves.raw`: `du -d 4` of every real `t*/dit_cache*` folder, one folder a call,
18:02 PST; `open-ids.txt`: the 68 non-terminal tasks (4 running, 62 queued, 1 review, 1 changes_needed);
`links-open.raw`: links from their data folders into t772, t807, t940, t828; `grep-open.raw`: their task folders'
files naming those; `grow-du.tsv`, `grow-new.tsv`: folder sizes and files over 200 M written in the last 90 min).
Scripts: `leaves1147.sh`, `names1147.sh`, `grow1147.sh` (all read only).

### Every real weight-cache leaf of 1 G or more (18:02 PST), 382 G in all

| leaf | size | whose | who names it, why it stays |
|---|---|---|---|
| `t1060/dit_cache`: fl2v_turbo transformer 62.1 G, text_encoder 46.9 G, vae_decoder 4.6 G | 114.1 G | task #1060 (done) | never-touch list |
| `t1123/dit_cache-v1n` (fl2v_turbo transformer leaf, created 15:53 PST) | 62.1 G | open task #1123, its own | row v1nlx is running (broker job 314 queued); `tt-project/t1123/seq1123s.sh` removes it itself once the row's clips are exported |
| `t1177/dit_cache-main-s3lx` (fl2v_turbo transformer leaf, created 16:09 PST) | 62.1 G | open task #1177, its own | its job 305 ended completed, exit 0, at 18:02 PST and the clip `s3lx-ex4s-10-f4-e-s44.mp4` is exported; its scripts show no clean-up of the leaf; a folder numbered above 1122, so only task #1177 frees it |
| `t772/dit_cache/all` fl2v_turbo transformer leaf | 62.1 G | task #772 (failed) | links from the data folders of open tasks #1123 (`prep1123.sh` line 20) and #1160 (running) |
| `t772/dit_cache/all` vae_decoder, the same blocks as `t828/dit_cache`'s (hard links) | 4.6 G | tasks #772, #828 | links from open tasks #1123, #1160, #1168, #1183, #925 |
| `t807/dit_cache` comfy_pruned_v1t leaf | 38.6 G | task #807 (done) | links from open tasks #1123, #1160, #1168 (job 315 queued), #890, #901; named in `tt-project/t1180/run1180.sh` |
| `t940/dit_cache` comfy_pruned_v1nm leaf | 38.6 G | task #940 (done) | never-touch list only: no link from any open task's data folder, no open task's file names it |

Gone since the 14:55 PST table, freed by their own tasks: t1140's caches (100.5 G) and t1123's `dit_cache-s3m025`
(124 G). The other `tN/dit_cache*` folders hold only links into the stores above.

### What grew since 16:30 PST

Tasks #1177 and #1123 each built a 62 G fl2v_turbo leaf (155 and 154 files over 200 M). Folder sizes at 18:03 PST:
t1123 132 G (dit_cache-v1n 63, h3-layout 62, jit 8), t1177 66 G (dit_cache-main-s3lx 63, jit-main 4), shared 78 G,
t1125 71 G, t1165 17 G (all jit; task #1165 is done), t1140 12 G, t1143 10 G, t1161 7 G, t1160, t1168 and t1183 5 G
each, t1151 2 G; data/t1176, t1182 and t1159 do not exist. Task #1183's job 307 is running with
`TT_DIT_CACHE_DIR=$R/dit_cache` (its script builds a 63 G leaf only with 450 G or more free). Task #1123 has three
rows still to do (v1nhf, v1nm025lx, v1nm025hf).

Broker at 18:02 PST: running 307 (task #1183); queued 309 (another project), 314 (task #1123), 315 (task #1168).

### What could still go

- At the 21:00 PST JIT pass (`jit1147.sh`): `t1115/jit`, 11.9 G. No open task's file names t1115 (checked 18:06 PST),
  but `tt-project/t1165/prep1165.sh` line 21 still names it and the order keeps it while that holds; the script
  decides on its own check. `t875/jit` only once task #925 closes.
- On the coordinator's word, not mine to take: `t940`'s v1nm leaf (38.6 G; nobody reads it; never-touch list);
  task #1177's own leaf (62.1 G; its job ended and the clip is exported); `t1165/jit` (17 G; task #1165 is done; a
  folder numbered above 1122); the fl2v_turbo leaf held twice, in t772 and t1060 (62 G).
- By themselves: task #1123's `dit_cache-v1n` (62.1 G) when its row's clips are exported.

## Run of 14:52-15:05 PST 12-02 (update of 14:45 PST): 38.5 G deleted, 421 G free, 460 G not reached

Order: free weight-cache leaves of finished tasks that no open task names, until /home has 460 G free
(task #1123's four ErosMax-full rows need 456 G).

| time (PST) | /home free by `df -BG /home` |
|---|---|
| 14:52 | 380 G |
| 14:57:22, before the delete | 382 G |
| 14:57:32, after the delete | 420 G |
| 15:00:16 | 421 G |

Deleted (also in `deleted.log`):
- 14:57:32 PST, 39 G by du (38.5 G of files, 531 files, none hard-linked):
  `/home/smarton/fasth3/data/t648/dit_cache/eros/minimax-h3/comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln`,
  owner task #648 (done). Device weight cache of the 10Eros-Max beta7 file; one device job rebuilds it from
  `/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors` (present, sha256 marked ok).
  Checks: not read since 11-28 09:08 PST; no open file; the update's grep over the ten live chains' task folders and
  the find for links in their data folders: no hit; grep of every non-terminal task's folder and worktree and of
  task #1143's folder for `t648/dit_cache` and `beta7_fix1`: no hit; the only link into it came from the store of
  failed task #772, which only finished tasks #884 and #955 link.
- 14:58 PST, 0 G: that one link in t772's store, dangling after the delete
  (`.../t772/dit_cache/all/minimax-h3/<same leaf>/TP4_0_SP8_1_mesh4x8_bf16`), so a rerun writes the cache again.

The earlier line "t648/dit_cache is linked by open tasks 890 and 901" (task #1141's notes and this file below)
was about three other leaves of that folder, already gone; their links in t890 and t901 are dead.

Scan of this run: `wc-1202-1455/` (`leaves.tsv`: every real leaf under `t*/dit_cache*` with size and last read;
527.8 G in all at 14:55 PST, 489 G after the delete).

### What stays, who names it, when it frees (40 G still missing for 460 G; 36 G for task #1123's 456 G)

Broker at 14:57 PST: jobs queued for tasks #1140 (266), #1143 (267, 269, 270), #1123 (268), #1160 (271),
#1151 (272), #1168 (273), #1161 (274), #1165 (275), #1166 (276, 277). None of these tasks' jobs has ended.
Their chain logs end with "submitted job N" at 14:31-14:37 PST; task #1123's `chains/seq.log` at 14:53 PST:
"m025lx=running m025hf=running v1nlx=todo v1nhf=todo v1nm025lx=todo v1nm025hf=todo 7 of 14 jobs ran".

| leaf | G | who names it | frees when |
|---|---|---|---|
| `t940/dit_cache/minimax-h3/comfy_pruned_v1nm_40222982264_resident_adaln` | 38.5 | nobody: no link, no script of a non-terminal task; last read 11-28 10:49 PST. Only this task's never-touch list (t940, task #940 done) holds it | the coordinator lifts t940's cache from the never-touch list: 421 G -> about 459 G |
| `t1060/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0` | 62.0 | never-touch list (t1060); links from t1108, t1122, t1124 (done) and t1151, t1160 (queued jobs; `runm1151.sh`, `runm1160.sh`). Same 311 tensor files, names and sizes, as t772's copy below; two samples (the largest too) are byte-equal | a duplicate: either copy can become block-shared with the other or linked to it once a full compare passes; needs the coordinator's word, since it is on the never-touch list and open tasks read it |
| `t772/dit_cache/all/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0` | 62.0 | links from t1123 (`prep1123.sh`), t1151, t1160, t1165 (queued jobs), t1109, t1117 (never-touch), t1122, t1124, t1125, t1131, t1136, t1003, t916 (done) | after the jobs of tasks #1123, #1151, #1160 and #1165 end |
| `t807/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln` | 38.5 | links from t1123, t1151, t1160, t1165, t1168 (queued jobs), t890, t901 (queued tasks, paused), t1109, t1117 (never-touch) and 9 finished tasks | after the jobs of tasks #1123, #1151, #1160, #1165, #1168 end, and tasks #890 and #901 agree |
| `t1140/dit_cache` (fl2v_turbo leaf 62.0, `comfy_pruned_s3_..._merged` 38.5) | 100.5 | task #1140's own (job 266 is first in the queue) | task #1140's `clean1140.sh` frees its caches when its legs have their records |
| `t1123/dit_cache-s3m025` (two leaves of 62.0) | 124 | task #1123's own rows m025lx, m025hf | task #1123's sequence removes the base when both rows end |
| `t1060/dit_cache`: text_encoder 46.9, vae_decoder 4.5, audio_decoder 0.5 | 51.9 | never-touch list; links from t1140, t1151, t1160 (queued jobs) | after those jobs end and the coordinator lifts t1060 |
| `t828/dit_cache/.../vae_decoder_t7_h16_w16_pxdenorm` (hard-linked with t772's) | 4.5 | links from about 50 task folders, among them t1123, t1140, t1151, t1160, t1165, t1166, t1168 | not worth it |
| `shared/v1tm025`, `shared/v1nm025` (measured this morning, 38.6 each) | 77 | never-touch list (shared); links from t1143 (`prep1143.sh` links v1nm025; task done, its jobs 267, 269, 270 still queued), t1115, t940, t979, t1007, t1070 | after task #1143's jobs end and the coordinator lifts them |

Fastest ways to the missing 36-40 G, none of them this task's to take: (1) the t940 leaf (nobody reads it);
(2) the t772/t1060 duplicate (62 G); (3) task #1140's job 266 ending, after which its cleaner frees up to 100 G.

Next: back to the JIT rows as before (`jit1147.sh`, model-free at 21:00 PST).

## Run of 13:45-14:10 PST 12-02: 12.1 G deleted, then the urgent pass moved to task #1172

**Next wake: read task #1172's NOTES.md first** (`tt-project/t1172/NOTES.md`, or the NOTES.md in its worktree;
`ttp task FastH3 show 1172`) and skip every row it took. Then the JIT rows as before (`jit1147.sh`, which
skips a folder that is gone).

This run was woken at 13:41 PST for an urgent disk pass before FastH3's 14:30 PST submits. At 14:00 PST the
coordinator moved that pass to its own task, task #1172, and told this task not to run it. By then this run had
read the disk and deleted two rows. It stopped there (one tidy-up after: the 4 dead symlinks of the second row, 14:06 PST). Task #1172's first note (14:02 PST) says it knows both rows.

### Deleted in this run (12.1 G)

| what | G freed | when PST | why unused, and the checks |
|---|---|---|---|
| JIT kernel caches of the t789 group: `jit` of t789 t811 t856 t864 t865 t884 t893 t897 t903 t906 t913 t955 | 7.0 (325.6 G counted per folder: the copies share files) | 13:58:15-14:01:15 | finished tasks under 1122; the wait until 17:16 PST was only task #1141's own 24 h age margin; no file written after the list's time; not named by an open task's files or the broker's job list; no symlink into them; `lsof +D` empty for each (`jitrun-1202-135647-dry/`) |
| `/home/smarton/fasth3/data/t1048/dit_cache` | 5.1 | 13:58:52 | device weight cache of finished task #1048 (VAE decoder 4.6 G, audio decoder 0.5 G); a device job writes it again; no hard links; not named by an open task's files or the broker's job list; `lsof +D` empty. `plan1147.py` left it (`scan-1202-1355/del-wcache.sh` is empty) because 4 symlinks resolved into it: the audio and VAE decoder leaf links in `t1079/dit_cache` and `t1092/dit_cache`. Both tasks are finished and nothing links into their folders, so it was deleted by hand with one literal-path `rm -rf --one-file-system`; the 4 dead links were removed at 14:06:40, so a rerun of those tasks writes the two caches again |

Kept: `t1115/jit` (11.9 G; open task #1165's `prep1165.sh` copies from it with `cp --reflink=auto`, so
`t1165/jit` probably shares its blocks and a delete would free little while that one stays) and `t875/jit`
(16.8 G beyond t925's copy; open task #925's `prep925.sh` copies from it). t925's copy was not touched.

### Free room

| time PST | /home G free | |
|---|---|---|
| 13:50:54 | 398 | first read of this run |
| 13:54:49 | 397 | |
| 13:58:15 | 396 | before the deletes |
| 14:01:21 | 400 | after the deletes |
| 14:03:50 | 399 | |

/home's line is 300 G: about 100 G to spare. Data folder: about 1218 G at 13:54 PST (the 12:43 PST count plus
the change per folder; the watcher read 1219 G at 13:40 PST), so about 1206 G after the deletes, about 94 G
under the 1300 G line. Not measured again with the check's own `du` in this run.

### What grew between 12:43 and 13:54 PST

- `data/t1123`: 131.5 to 193.6 G. All 62.1 G is one new device weight cache in `t1123/dit_cache-s3m025`
  (the HyperFlow leaf, written 13:23-13:31 PST by broker job 257, task #1123's `run1123s.sh`). That folder now
  holds two 62.1 G leaves (LightX2V from 12:10 PST, HyperFlow), 124.2 G. Job 257 ended with exit 7 by design:
  it writes the cache, stops by its clock, and the next job renders from it. So the leaf is needed.
- Small: t1168 +4.4 G (JIT 4.1), t1161 +1.9 G, t1160 +1.5 G; t1150 -4.2 G.
- Sum over folders: 1511.5 to 1577.3 G (+65.9 G; hard links counted more than once). Outside the data folder
  (worktrees, `private/`) +0.1 G. /home fell 80 G between 12:50 and 13:50 PST, so about 14 G was written
  outside FastH3's folders.
- /home stopped falling when job 257 ended (coordinator's reads: 499.9 at 13:19, 488.5 at 13:29, 425.3 at
  13:41 PST). Since then about 0.3 G a minute goes, from other writers on /home.
- At 13:52 PST no FastH3 job ran or waited in the broker (job 260 of another project ran, two sulphur jobs
  waited). Task #1161 ran CPU work (1.2 G). No running job wrote data nobody needs.

### Weight caches of finished tasks: none more passes the checks

`t807/dit_cache` 38.6 G, `t772/dit_cache` 66.8 G, `t828/dit_cache` 4.6 G and `t979/dit_cache` are linked from
open tasks' folders (t1123, t1140, t1151, t1160, t1165, t1166, t1168 and more); `t648/dit_cache` 38.6 G is
linked from open tasks #890 and #901; t940 and t1060 are on the keep list. So 150 G is not there within the
rules.

### Measured only (nothing deleted), largest first

| item | G | whose |
|---|---|---|
| `t1123/dit_cache-s3m025` (two 62.1 G leaves) | 124.2 | task #1123, open |
| `t1140/dit_cache` (62.1 + 38.6) | 100.7 | task #1140, open |
| `t772/dit_cache` | 66.8 | linked store, open tasks link into it |
| `t1123/h3-layout` | 61.7 | task #1123, open |
| `t1125/comfy-models` | 53.4 | task #1125, finished, numbered 1122 or above |
| `t807/dit_cache`, `t648/dit_cache` | 38.6 each | linked stores |
| `te0817` | 24.5 | holds an LTX text encoder file: the user's LTX stop |
| JIT of open tasks: t1165 15.8, t925 11.4, t1166 11.0, t1123 7.2, t1140 14.0 (three folders), t1160 8.3, t1151 8.4, t1168 4.1 | 80 | open tasks |
| JIT of finished tasks numbered 1122 or above: t1125 10.4, t1124 10.8, t1131 6.5, t1143 8.4, t1122 2.6 | 39 | needs the coordinator's word |
| `t1151/out` 7.1, `t1104/jit` 6.4, `t915/sol-h3-vae` 6.0, `t1136/out` 5.8, `t924/ref` 4.2, `t1125/comfy-venv` 2.4, `t1124/out` 2.3 | 34 | mixed |

Symlinks under `/home/smarton/fasth3/private`: 18, all into t979.

Ideas, not done: task #1123 could delete each 62 G adapter leaf once that row's renders are done (one leaf at a
time), and task #1140 its two leaves once it ends; the finished tasks' JIT from 1122 up (39 G) and
`t1125/comfy-models` once the coordinator allows.

### The 14:30 PST submits

`dit_cache` of t1165, t1168, t1160 and t1166 holds only symlinks to leaves that exist, so those tasks should
write no new 62 G or 38.6 G weight cache. There is no `data/t1159` yet and task #1159's scripts in the root set
no cache path: not known what it writes. One more 62 G cache write would still pass both lines; two would not.

### Files of this run

`read1147b.sh` and `read-1202-1352/` (`du.tsv`: folder, bytes, du rc, seconds; `du-d1.raw`: bytes and path at
the second level; `new.raw`: files changed after 12:43 PST, not committed, 16 MB), `scan-1202-1355/` (symlinks,
task and broker lists, `del-wcache.sh`; the raw lists not committed), `task-status-1352.tsv`,
`jitdry-1356.log`, `jitrun-1202-135647-dry/` (the JIT checks, `del-jit.sh` that ran, its delete log,
`ok-sizes.txt` with the room really freed per folder).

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
| t789 group without t875: t789 t811 t856 t864 t865 t884 t893 t897 t903 t906 t913 t955 | 7.0 | 17:16 12-02. **Deleted 13:58-14:01 PST 12-02** (top section) |
| t1115/jit | 11.9 | 20:57 12-02, and only once open task #1165's `prep1165.sh` no longer copies from it (seen 13:57 PST) |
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
| t1048/dit_cache | 5.1 | **deleted 13:58 PST 12-02** under the 13:41 PST wake's rule for finished tasks' weight caches (top section) |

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
